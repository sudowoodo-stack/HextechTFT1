"""End-to-end automated verification + UI visual snapshot generator for Hextech TFT."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hextech.agent import (
    PLANNING_ONLY_ACTIONS,
    ActionInvariantValidator,
    ActionType,
    AgentAction,
    ClosedLoopExecutor,
    SetOfMarksGrounder,
    TacticalFSMPlanner,
)
from hextech.config import BotConfig, ensure_dirs
from hextech.data.game_constants import (
    CRAFT_RECIPES,
    ITEM_TO_RECIPE,
    calc_roll_odds,
    normalize_champ_key,
    normalize_item_key,
    win_chance_logistic,
)
from hextech.data.metatft_sync import MetaTFTDatabase, cell_id_to_row_col
from hextech.data.riot_client import RiotClientBridge, check_uipi_elevation_mismatch
from hextech.engine.game_state import TFTGameStateTracker
from hextech.engine.llm_advisor import extract_first_json, validate_round_plan
from hextech.engine.planners import (
    ArtifactAdvisor,
    AugmentAdvisor,
    AugmentDirectives,
    DynamicCompSelector,
    ItemCraftPlanner,
    LevelingPlanner,
    RollPlanner,
    Scout7Analyzer,
    breaks_interest,
    build_counter_positioning,
    is_board_stabilized,
    plan_carousel_orbit,
)
from hextech.vision.auto_roi import TFTAutoROI
from hextech.vision.live_pool import LobbyPlayer, TFTLivePoolTracker
from hextech.vision.ocr import TFTOcrEngine
from hextech.vision.scanners import BoardVisionScanner, ItemBenchScanner, ShopTemplateScanner


def test_normalizers_and_math() -> None:
    assert normalize_champ_key("DA_19_Ahri") == "ahri"
    assert normalize_champ_key("DA_Seraphine19_Indie") == "seraphine"
    assert normalize_champ_key("DA_KSante19") == "ksante"
    assert normalize_champ_key("4_Leona.png") == "leona"
    assert normalize_item_key("DA_GuinsoosRageblade") == "guinsoosrageblade"
    assert normalize_item_key("DA_Component_GiantsBelt") == "giantsbelt"
    assert normalize_item_key("TFT_Item_InfinityEdge") == "infinityedge"

    assert cell_id_to_row_col("cell_1") == (3, 0)
    assert cell_id_to_row_col("cell_7") == (3, 6)
    assert cell_id_to_row_col("cell_22") == (0, 0)
    assert cell_id_to_row_col("cell_28") == (0, 6)

    assert calc_roll_odds(level=3, target_cost=4, remaining_copies=10) == 0.0
    assert calc_roll_odds(level=8, target_cost=4, remaining_copies=10, total_same_cost_pool=120) > 5.0
    assert 65.0 < win_chance_logistic(125.0, 100.0) < 85.0
    print("[PASS] normalizers, positioning cells, roll odds, win chance")


def test_auto_roi_and_ocr() -> None:
    roi = TFTAutoROI()
    g1080 = roi.compute_rois(0, 0, 1920, 1080)
    assert len(g1080["shop_slots"]) == 5
    assert len(g1080["board_hexes"]) == 28
    assert len(g1080["bench_slots"]) == 9
    assert len(g1080["item_slots"]) == 10
    assert len(g1080["augment_cards"]) == 3
    assert abs(g1080["hud_scale"] - 1.0) < 1e-4

    # Verify 16:10 (1440x900) & 1920x1200 UE 5.7 Vertical-Curve hud_scale & shop fit inside client rect
    g900 = roi.compute_rois(240, 150, 1440, 900)
    assert abs(g900["hud_scale"] - (900.0 / 1080.0)) < 1e-4
    assert g900["shop_rect"][0] >= 240 and g900["shop_rect"][0] + g900["shop_rect"][2] <= 240 + 1440
    assert g900["shop_rect"][1] + g900["shop_rect"][3] <= 150 + 900
    g1200 = roi.compute_rois(0, 0, 1920, 1200)
    assert abs(g1200["hud_scale"] - (1200.0 / 1080.0)) < 1e-4
    assert len(g1200["item_slots"]) == 10
    # Verify 1x10 vertical left item column (all slots share same x, increasing y)
    assert len({s[0] for s in g1200["item_slots"]}) == 1
    assert all(g1200["item_slots"][i + 1][1] > g1200["item_slots"][i][1] for i in range(9))

    # Verify synthetic gold OCR + coin-anchor + ddddocr availability
    ocr = TFTOcrEngine()
    assert len(ocr.digit_templates) == 10
    assert ocr.has_ddddocr, "Expected ddddocr to be available in venv"
    canvas = Image.new("RGB", (160, 44), (14, 22, 36))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("segoeuib.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    # Draw golden coin circle + white "64" to its right
    draw.ellipse((28, 12, 46, 30), fill=(245, 200, 40))
    draw.text((54, 6), "64", fill=(255, 255, 255), font=font)
    bgr = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    gold_val = ocr.read_gold_with_coin_anchor(bgr)
    assert gold_val == 64, f"Expected gold 64, got {gold_val}"
    assert ocr._normalize_level_suffix("S") == 5
    assert ocr._normalize_level_suffix("l0") == 10
    assert ocr._normalize_level_suffix("B") == 8
    print(f"[PASS] Auto-ROI (1080p + 1440x900 16:10) & Gold Coin-Anchor OCR -> {gold_val} (ddddocr=ON)")


def test_riot_bridge_and_hybrid_shop(db: MetaTFTDatabase) -> None:
    riot = RiotClientBridge()
    rid, client = riot.get_player_identity()
    season = riot.detect_standalone_season()
    disp = riot.read_game_display_settings()
    uipi_m, _ = check_uipi_elevation_mismatch()
    print(f"[INFO] Live Riot Bridge -> id='{rid}' client='{client}' set={season} display={disp.get('resolution')} ({disp.get('mode_label')}) uipi_mismatch={uipi_m}")

    # Test Hybrid 3-Signal Shop Scanner (Cost Border HSV + Nameplate OCR via ddddocr + Mid-round Buy Diff)
    ocr = TFTOcrEngine()
    scanner = ShopTemplateScanner(ocr=ocr)
    scanner.set_champion_metadata(db.champions)
    scanner.load_templates()

    # Build a synthetic 5-slot TFT PC horizontal shop strip (1000x148)
    strip = Image.new("RGB", (1000, 148), (12, 18, 28))
    draw = ImageDraw.Draw(strip)
    try:
        font = ImageFont.truetype("segoeuib.ttf", 19)
    except Exception:
        font = ImageFont.load_default()

    # Slots: 0=Ahri (4g purple), 1=Draven (3g blue), 2=Kennen (1g gray), 3=EMPTY, 4=Leona (4g purple)
    slot_specs = [
        (0, "Ahri", (132, 46, 178)),
        (1, "Draven", (24, 118, 196)),
        (2, "Kennen", (58, 66, 78)),
        (4, "Leona", (132, 46, 178)),
    ]
    for idx, label, bg_rgb in slot_specs:
        x0 = idx * 200
        # Non-empty textured portrait top + colored bottom nameplate bar + crisp white name
        draw.rectangle((x0 + 4, 4, x0 + 196, 110), fill=(40 + idx * 15, 65, 95))
        draw.rectangle((x0 + 30, 20, x0 + 160, 95), fill=(190, 120, 90))
        draw.rectangle((x0 + 4, 112, x0 + 196, 144), fill=bg_rgb)
        draw.text((x0 + 14, 117), label, fill=(255, 255, 255), font=font)

    shop_bgr = cv2.cvtColor(np.asarray(strip), cv2.COLOR_RGB2BGR)
    hits = scanner.scan_shop(shop_bgr, target_keys=None, threshold=0.92, use_nameplate_ocr=True)
    detected = [h[0] if h else None for h in hits]
    assert detected[0] == "ahri", f"Slot 0 expected ahri, got {detected}"
    assert detected[1] == "draven", f"Slot 1 expected draven, got {detected}"
    assert detected[2] == "kennen", f"Slot 2 expected kennen, got {detected}"
    assert detected[3] is None, f"Slot 3 expected None (empty), got {detected}"
    assert detected[4] == "leona", f"Slot 4 expected leona, got {detected}"

    # Verify cost border classifier directly
    assert scanner.classify_slot_cost_border(shop_bgr[:, 0:200]) == 4
    assert scanner.classify_slot_cost_border(shop_bgr[:, 200:400]) == 3
    assert scanner.classify_slot_cost_border(shop_bgr[:, 400:600]) == 1

    # Verify instant manual purchase detector vs full roll
    buys = scanner.detect_midround_shop_purchase(
        ["ahri", "draven", "kennen", None, "leona"],
        ["ahri", None, "kennen", None, "leona"],
    )
    assert buys == ["draven"]
    roll_not_buy = scanner.detect_midround_shop_purchase(
        ["ahri", "draven", "kennen", "vi", "leona"],
        ["jax", "lillia", "nasus", None, "seraphine"],
    )
    assert roll_not_buy == []
    from hextech.engine.bot_runner import BotRunner
    from hextech.engine.controller import TFTActionController

    # Verify Safe Co-Pilot Mode hard-locks ALL Win32 mouse/keyboard primitives
    safe_cfg = BotConfig(safe_copilot_mode=True)
    safe_ctrl = TFTActionController(TFTAutoROI(), safe_mode=True)
    assert safe_ctrl.can_act(require_foreground=False) is False
    assert safe_ctrl.move_to(500, 500) is False
    assert safe_ctrl.left_click(500, 500) is False
    assert safe_ctrl.right_click(500, 500) is False
    assert safe_ctrl.drag_ue5((500, 500), (600, 500)) is False
    assert safe_ctrl.press_key("d") is False
    assert safe_ctrl.buy_shop_slot(0, [[500, 900, 180, 140]]) is False
    assert safe_ctrl.mirror_board_units([(0, 0)], {(0, 0): (500, 500), (0, 6): (900, 500)}) == 0

    safe_runner = BotRunner(safe_cfg, db)
    safe_runner.set_targets(["ahri", "draven"])
    safe_runner.toggle_auto()
    safe_runner.toggle_xa()
    safe_runner.toggle_roll()
    safe_runner.toggle_orb_pickup()
    assert safe_runner.auto_running is False
    assert safe_runner.xa_running is False
    assert safe_runner.auto_roll is False
    assert safe_runner.orb_pickup_enabled is False
    prev_flip = safe_runner.mirror_flipped
    safe_runner.trigger_mirror_board()
    assert safe_runner.mirror_flipped != prev_flip  # flips HUD ghost only!
    print("[PASS] Safe Co-Pilot Mode hard lock verified (0 Win32 input calls possible)")
    print(f"[PASS] Hybrid 3-Signal Shop Scanner (Cost Border + ddddocr Nameplate + Buy Diff) -> {detected}")


def test_game_state_and_llm_guard() -> None:
    st = TFTGameStateTracker()
    st.update_hud(stage="3-2", hp=78, gold=54, level=6)
    st.record_buy("ahri")
    st.record_buy("ahri")
    st.record_buy("ahri")
    # 3x 1-star must auto-merge into 1x 2-star
    ahris = [u for u in st.bench.values() if u.key == "ahri"]
    assert len(ahris) == 1 and ahris[0].star == 2

    prompt = st.build_vietnamese_round_prompt()
    assert "Vòng 3-2" in prompt and "Vàng 54" in prompt

    raw_llm = '<think>need level</think>```json\n{"action":"level","carry":"ahri","sell":["fake_unit"],"in":["ahri"],"out":[],"mirror_side":true,"note":"ok"}\n```'
    parsed = extract_first_json(raw_llm)
    assert parsed is not None
    clean = validate_round_plan(parsed, st.to_dict())
    assert clean["action"] == "level"
    assert clean["carry"] == "ahri"
    assert clean["sell"] == []  # hallucinated unit stripped!
    assert clean["in"] == ["ahri"]
    print("[PASS] TFTGameStateTracker star merge + Qwen3 anti-hallucination guard")


def test_live_metatft_and_planners() -> MetaTFTDatabase:
    db = MetaTFTDatabase(season="19", lang="vi")
    ok, msg = db.load_or_sync(force_online=False)
    assert ok, f"MetaTFT load failed: {msg}"
    assert len(db.champions) >= 60, f"Too few champs: {len(db.champions)}"
    assert len(db.comps) >= 20, f"Too few comps: {len(db.comps)}"
    assert len(db.augments) >= 100, f"Too few augments: {len(db.augments)}"

    # Team Planner code round-trip
    sample_comp = db.comps[0]
    code = db.encode_team_code(sample_comp.champs[:6])
    decoded = db.decode_team_code(code)
    assert len(decoded) >= 4, f"Code decode failed: {code} -> {decoded}"

    # Fetch live positioning & early options for first comp
    pos, early = db.fetch_comp_details(sample_comp)
    assert len(pos) > 0, "Expected MetaTFT positioning data"
    layout = build_counter_positioning(sample_comp, db, mirror_side=True, enemy_side="left")
    assert len(layout) >= 4

    # Planners
    aug_adv = AugmentAdvisor(db)
    aug_res = aug_adv.score_choices(["Vay Tạm Ứng", "Thăng Hoa", "Kim Long Lấp Lánh"], sample_comp, "2-1")
    assert len(aug_res["choices"]) == 3

    directives = AugmentDirectives.from_augments(["Quỹ Phòng Hộ", "Thông Thoáng", "Tân Binh"])
    assert directives.interest_cap == 100 and directives.bench_mode == "clear" and directives.bonus_team_size == 1

    should_xp, _ = LevelingPlanner.should_buy_xp("4-2", level=7, gold=44, hp=70, play_style="Fast 8")
    assert should_xp is True
    should_roll, _ = RollPlanner.should_roll("4-2", level=8, gold=36, hp=40, play_style="Fast 8")
    assert should_roll is True

    icp = ItemCraftPlanner(db)
    craft = icp.get_item_craft_advice(
        [{"slot": 0, "key": "bfsword"}, {"slot": 1, "key": "sparringgloves"}, {"slot": 2, "key": "recurvebow"}, {"slot": 3, "key": "needlesslylargerod"}],
        sample_comp,
        owned_board_champs=sample_comp.champs[:3],
    )
    assert len(craft) >= 1
    carousel_top = icp.rank_carousel_priorities(sample_comp, ["bfsword"])
    assert len(carousel_top) == 4

    arts = ArtifactAdvisor(db).recommend(sample_comp.champs)
    assert len(arts) >= 3

    # Live pool & scout simulation + real TFT Standalone UE 5.7 statsBlock.players schema check
    pool = TFTLivePoolTracker(db)
    pool._parse_eog_stats(
        {
            "gameId": 1675181647,
            "statsBlock": {
                "gameLengthSeconds": 314,
                "players": [
                    {
                        "PUUID": "c1a9be8b-20cc-5e1b-901d-aa1cf7c14f71",
                        "isInteractable": True,
                        "health": 95,
                        "riotIdGameName": "Sudozz",
                        "riotIdTagLine": "991",
                        "augments": ["TFT19_Augment_HedgeFund"],
                        "boardPieces": [
                            {"championName": "DA_Varus19", "starLevel": 1, "itemNames": []},
                            {"championName": "DA_Annie19", "starLevel": 2, "itemNames": ["DA_SpearOfShojin"]},
                        ],
                    },
                    {
                        "PUUID": "00000000-0000-0000-0000-000000000000",
                        "isInteractable": False,
                        "health": 100,
                        "riotIdGameName": "Enemy1",
                        "riotIdTagLine": "VN2",
                        "augments": [],
                        "boardPieces": [
                            {"championName": "DA_Varus19", "starLevel": 2, "itemNames": ["DA_InfinityEdge"]},
                        ],
                    },
                ],
            },
        },
        target_champs=["varus", "annie"],
    )
    assert len(pool.players) == 2
    assert any(p.is_me and p.name == "Sudozz" and p.hp == 95 for p in pool.players)
    assert pool.live_own_board_copies["annie"] == 3
    assert pool.live_enemy_copies["varus"] == 3
    assert pool.local_augments == ["TFT19_Augment_HedgeFund"]

    pool.players = [
        LobbyPlayer(name="Me", hp=82, level=8, alive=True, is_me=True, power=145.0, units=[{"key": c, "tier": 2, "items": []} for c in sample_comp.champs[:5]]),
        LobbyPlayer(name="Enemy1", hp=74, level=8, alive=True, is_me=False, power=120.0, win_chance=68.0, next_opp_prob=33, units=[{"key": c, "tier": 2, "items": []} for c in sample_comp.champs[:3]]),
    ]
    scout = Scout7Analyzer(db).analyze_from_live_pool(pool.players, sample_comp, "left")
    assert scout["contested_count"] == 1
    top3 = DynamicCompSelector(db).suggest_top_s_tier(["bfsword", "recurvebow"], sample_comp.champs[:2])
    assert len(top3) >= 1

    phase, wp = plan_carousel_orbit((960, 780), (960, 320), (960, 540), [(960, 540)], scale=1.0)
    assert phase == "orbit"
    print(f"[PASS] Live MetaTFT ({len(db.champions)} champs, {len(db.comps)} comps, {len(db.augments)} augs) + All Planners")
    return db


def test_computer_use_agent_26_ops(db: MetaTFTDatabase) -> None:
    """Verify all 26 symbolic TFT Computer-Use actions, Invariants, SoM Grounder, FSM Planner & Closed-Loop Executor."""
    from hextech.engine.controller import TFTActionController

    assert len(list(ActionType)) == 26, f"Expected 26 symbolic ActionTypes, got {len(list(ActionType))}"

    roi = TFTAutoROI()
    win = roi.compute_rois(0, 0, 1440, 900)
    win.update({"found": True, "left": 0, "top": 0, "width": 1440, "height": 900})
    assert "shop_lock_pt" in win and "xp_btn_pt" in win and "roll_btn_pt" in win
    assert len(win["armory_slots"]) == 5

    # 1) Set-of-Marks Grounder & Annotated SoM Frame
    grounder = SetOfMarksGrounder()
    elems = grounder.build_elements(win)
    assert len(elems) >= 60, f"Expected >=60 SoM anchors, got {len(elems)}"
    bg = np.full((900, 1440, 3), (24, 18, 12), dtype=np.uint8)
    som_img, som_shown = grounder.annotate_som_image(bg, win, categories={"shop", "bench", "board", "item", "button"})
    assert som_img.shape == bg.shape and len(som_shown) >= 50
    snap_dir = Path(r"C:\Users\IW\.gemini\antigravity\brain\bec7c950-23d8-41df-8aad-20745ae09466\scratch\ui_verify")
    snap_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(snap_dir / "clone_som_annotated.png"), som_img)

    # 2) ActionInvariantValidator hard rules
    base_state = {
        "gold": 40,
        "level": 6,
        "board": {"0,3": {"key": "leona", "star": 2, "items": ["warmogsarmor", "bramblevest"]}},
        "bench": {
            "0": {"key": "ahri", "star": 3, "items": []},
            "1": {"key": "draven", "star": 1, "items": ["infinityedge"]},
            "2": {"key": "kennen", "star": 1, "items": []},
        },
        "item_bench": [{"slot": i, "key": "bfsword"} for i in range(10)],
    }
    # Combat locks board actions
    for blocked_t in (ActionType.DEPLOY_BENCH_TO_BOARD, ActionType.SWAP_BOARD_UNITS, ActionType.USE_MAGNETIC_REMOVER, ActionType.OPEN_ANVIL):
        ok, _ = ActionInvariantValidator.validate(AgentAction(blocked_t, {"bench_idx": 2, "row": 1, "col": 2}), "combat", base_state, 6)
        assert not ok, f"{blocked_t} must be blocked in combat"
    # Combat allows passive BUY_XP / SCOUT_NEXT_BOARD
    assert ActionInvariantValidator.validate(AgentAction(ActionType.BUY_XP), "combat", base_state, 6)[0] is True
    assert ActionInvariantValidator.validate(AgentAction(ActionType.SCOUT_NEXT_BOARD), "combat", base_state, 6)[0] is True
    # Carousel allows only CAROUSEL_MOVE / SOM_CLICK
    assert ActionInvariantValidator.validate(AgentAction(ActionType.BUY_SHOP, {"slot": 0}), "carousel", base_state, 6)[0] is False
    assert ActionInvariantValidator.validate(AgentAction(ActionType.CAROUSEL_MOVE), "carousel", base_state, 6)[0] is True
    # 3★ & itemized sell protection
    assert ActionInvariantValidator.validate(AgentAction(ActionType.SELL_BENCH, {"bench_idx": 0}), "planning", base_state, 6)[0] is False
    assert ActionInvariantValidator.validate(AgentAction(ActionType.SELL_BENCH, {"bench_idx": 1}), "planning", base_state, 6)[0] is False
    assert ActionInvariantValidator.validate(AgentAction(ActionType.SELL_BENCH, {"bench_idx": 2}), "planning", base_state, 6)[0] is True
    # Magnetic Remover 10-slot overflow guard (10 items + 2 held - 1 = 11 > 10 -> blocked!)
    assert ActionInvariantValidator.validate(
        AgentAction(ActionType.USE_MAGNETIC_REMOVER, {"zone": "board", "loc": (0, 3)}), "planning", base_state, 6
    )[0] is False
    # Duplicator tier legality (Small <=2g, Lesser <=3g, Large <=5g)
    assert ActionInvariantValidator.validate(
        AgentAction(ActionType.USE_DUPLICATOR, {"duplicator_key": "smallchampionduplicator", "unit_cost": 3}), "planning", base_state, 6
    )[0] is False
    assert ActionInvariantValidator.validate(
        AgentAction(ActionType.USE_DUPLICATOR, {"duplicator_key": "lesserchampionduplicator", "unit_cost": 4}), "planning", base_state, 6
    )[0] is False
    assert ActionInvariantValidator.validate(
        AgentAction(ActionType.USE_DUPLICATOR, {"duplicator_key": "championduplicator", "unit_cost": 5}), "planning", base_state, 6
    )[0] is True
    # Board capacity guard (1 unit on board, max_board=1 -> empty hex blocked, occupied hex swap allowed)
    assert ActionInvariantValidator.validate(
        AgentAction(ActionType.DEPLOY_BENCH_TO_BOARD, {"bench_idx": 2, "row": 1, "col": 1}), "planning", base_state, 1
    )[0] is False
    assert ActionInvariantValidator.validate(
        AgentAction(ActionType.DEPLOY_BENCH_TO_BOARD, {"bench_idx": 2, "row": 0, "col": 3}), "planning", base_state, 1
    )[0] is True

    # 3) TacticalFSMPlanner across Planning, Combat, Carousel, Augment, Armory, and Lock-Shop scenarios
    sample_comp = db.comps[0]
    planner = TacticalFSMPlanner(db, ItemCraftPlanner(db), AugmentAdvisor(db), grounder)
    st = TFTGameStateTracker()
    st.update_hud(stage="3-2", hp=82, gold=38, level=6, in_combat=False)
    c0 = sample_comp.champs[0]
    c1 = sample_comp.champs[1] if len(sample_comp.champs) > 1 else c0
    st.set_board_unit(0, 3, c0, star=1)
    st.set_bench_unit(0, c1, star=1)
    st.set_bench_unit(1, c0, star=1)
    st.update_hud(
        shop=[c0, None, None, None, None],
        item_bench=[
            {"slot": 0, "key": "itemanvil"},
            {"slot": 1, "key": "bfsword"},
            {"slot": 2, "key": "sparringgloves"},
            {"slot": 3, "key": "championduplicator"},
        ],
    )
    plan_p = planner.plan(
        st,
        win,
        target_comp=sample_comp,
        loot_orbs_xy=[(720, 520)],
        uninspected_hexes=[(1, 2)],
    )
    types_p = {a.action_type for a in plan_p}
    assert ActionType.PICKUP_ORB in types_p
    assert ActionType.OPEN_ANVIL in types_p
    assert ActionType.BUY_SHOP in types_p
    assert ActionType.DEPLOY_BENCH_TO_BOARD in types_p
    assert any(a.src_xy and a.dst_xy for a in plan_p), "Expected grounded drag arrow coords"

    # Low-gold high-cost target -> LOCK_SHOP
    st_low = TFTGameStateTracker()
    st_low.update_hud(stage="3-5", hp=70, gold=1, level=7, shop=[c0, None, None, None, None])
    high_champ = next((k for k, ch in db.champions.items() if ch.cost >= 4), c0)
    st_low.update_hud(shop=[high_champ, None, None, None, None])
    plan_lock = planner.plan(st_low, win, target_champs=[high_champ])
    assert any(a.action_type == ActionType.LOCK_SHOP for a in plan_lock), f"Expected LOCK_SHOP, got {[a.action_type for a in plan_lock]}"

    # Combat scenario -> ZERO planning-only actions
    st.update_hud(in_combat=True)
    plan_c = planner.plan(st, win, target_comp=sample_comp, phase="combat")
    assert all(a.action_type not in PLANNING_ONLY_ACTIONS for a in plan_c)

    # Carousel scenario
    plan_car = planner.plan(st, win, target_comp=sample_comp, phase="carousel")
    assert len(plan_car) == 1 and plan_car[0].action_type == ActionType.CAROUSEL_MOVE

    # Augment + Armory modal scenario
    plan_mod = planner.plan(
        st,
        win,
        target_comp=sample_comp,
        phase="planning",
        augment_choices=["Vay Tạm Ứng", "Thăng Hoa", "Kim Long Lấp Lánh"],
        armory_items=[{"index": 0, "key": "bfsword"}, {"index": 1, "key": "recurvebow"}, {"index": 2, "key": "chainvest"}],
    )
    mod_types = {a.action_type for a in plan_mod}
    assert ActionType.PICK_AUGMENT in mod_types and ActionType.PICK_ARMORY in mod_types

    # 4) ClosedLoopExecutor: Safe Dry-Run (0 clicks) + Anti-Loop Watchdog (3 failures -> 5s cooldown)
    safe_ctrl = TFTActionController(roi, safe_mode=True)
    exec_safe = ClosedLoopExecutor(safe_ctrl, grounder, st, enable_vision_verify=False, shadow_only=True)
    buy_act = AgentAction(ActionType.BUY_SHOP, {"slot": 0, "champ_key": c0}, label=f"Mua {c0}")
    res_dry = exec_safe.step(buy_act, win, phase="planning")
    assert res_dry.status == "dry_run" and res_dry.verified is True

    # Anti-Loop Watchdog test
    sig = buy_act.signature
    assert exec_safe.record_failure(sig) is False
    assert exec_safe.record_failure(sig) is False
    assert exec_safe.record_failure(sig) is True
    assert exec_safe.is_in_cooldown(sig) is True
    res_cd = exec_safe.step(buy_act, win, phase="planning")
    assert res_cd.status == "cooldown"

    # 5) Live Board/Bench reconciliation (mid-match launch) + stationary cursor non-false-positive check
    st_live = TFTGameStateTracker()
    st_live.sync_live_board_and_bench(
        occupied_hexes=[(0, 2), (0, 4), (3, 0)],
        eog_units=[
            {"key": "annie", "tier": 2, "items": ["warmogsarmor"]},
            {"key": "garen", "tier": 1, "items": []},
            {"key": "ahri", "tier": 2, "items": ["hextechgunblade", "jeweledgauntlet"]},
        ],
        occupied_bench_slots=[0, 2, 5],
        champ_roles={k: ch.role for k, ch in db.champions.items()},
    )
    assert len(st_live.board) == 3 and len(st_live.bench) == 3
    assert any(u.key == "ahri" and u.star == 2 for u in st_live.board.values())

    # Stationary mouse polling must NOT report user busy on 2nd poll
    ctrl_idle = TFTActionController(roi, safe_mode=False, user_idle_grace_s=0.35)
    ctrl_idle.poll_user_mouse_activity()
    assert ctrl_idle.poll_user_mouse_activity() is False

    # 6) Full-Match Multi-Stage Anti-Regression & Stress Simulation (Stage 1-2 -> 5-1)
    # Verify: physical item slots, camera return, swap anti-pingpong, full-bench 9/9 merge,
    # stale capture_ts guard, monotonic level guard, orb blacklist & priority, UE5 TFT.log phases!
    st_sim = TFTGameStateTracker()
    st_sim.update_hud(stage="2-1", level=4, gold=20)
    # Monotonic level guard must ignore 1-frame drop 4 -> 1
    st_sim.update_hud(level=1)
    assert st_sim.level == 4
    # Stale passive capture_ts must NOT overwrite fresher action mutation
    st_sim.update_hud(gold=30)
    st_sim.update_hud(gold=99, capture_ts=1.0)
    assert st_sim.gold == 30

    # Full 9/9 bench legal 3-copy merge test
    for bi in range(9):
        st_sim.set_bench_unit(bi, "ahri" if bi < 2 else "kennen", star=1)
    st_sim.record_buy("ahri")
    assert any(u.key == "ahri" and u.star == 2 for u in st_sim.bench.values()), "9/9 bench 3-copy merge failed!"

    # Sparse physical item slots (slot 0 = remover, slot 3 = bfsword, slot 5 = sparringgloves)
    st_items = TFTGameStateTracker()
    st_items.update_hud(stage="3-2", level=6, gold=10)
    carry_k = sample_comp.champs[0]
    st_items.set_board_unit(3, 0, carry_k, star=2, items=[])
    st_items.update_hud(item_bench=[
        {"slot": 0, "key": "magneticremover", "is_component": False},
        {"slot": 3, "key": "bfsword", "is_component": True},
        {"slot": 5, "key": "sparringgloves", "is_component": True},
    ])
    p_items = planner.plan(st_items, win, target_comp=sample_comp, phase="planning")
    craft_acts = [a for a in p_items if a.action_type == ActionType.CRAFT_BIS_PAIR]
    if craft_acts:
        assert {craft_acts[0].params["slot_a"], craft_acts[0].params["slot_b"]} == {3, 5}, f"Expected physical slots 3 & 5, got {craft_acts[0].params}"

    # Camera-away MUST immediately force RETURN_HOME_BOARD (priority=99)
    p_cam = planner.plan(st_items, win, target_comp=sample_comp, phase="planning", camera_away=True)
    assert len(p_cam) == 1 and p_cam[0].action_type == ActionType.RETURN_HOME_BOARD

    # Duplicate board champion MUST NOT cause SWAP_BOARD_UNITS ping-pong
    st_dup = TFTGameStateTracker()
    st_dup.update_hud(stage="3-2", level=6, gold=10)
    layout = build_counter_positioning(sample_comp, db)
    first_rc, first_ck = next(iter(layout.items()))
    other_rc = (0, 6) if first_rc != (0, 6) else (0, 0)
    st_dup.set_board_unit(first_rc[0], first_rc[1], first_ck, star=2)
    st_dup.set_board_unit(other_rc[0], other_rc[1], first_ck, star=1)
    p_dup = planner.plan(st_dup, win, target_comp=sample_comp, phase="planning")
    assert not any(
        a.action_type == ActionType.SWAP_BOARD_UNITS
        and (a.params["dst_row"], a.params["dst_col"]) == first_rc
        for a in p_dup
    ), "Duplicate lower-star unit should never swap onto higher-star copy at desired hex!"

    # Orb blacklist + priority < BUY_SHOP
    st_orb = TFTGameStateTracker()
    st_orb.update_hud(stage="2-1", level=4, gold=20, shop=[carry_k, None, None, None, None])
    p_orb = planner.plan(
        st_orb,
        win,
        target_comp=sample_comp,
        phase="planning",
        loot_orbs_xy=[(322, 646), (800, 520)],
        orb_blacklist=[(322, 646)],
    )
    assert p_orb[0].action_type == ActionType.BUY_SHOP, f"BUY_SHOP must outrank PICKUP_ORB, got {p_orb[0].action_type}"
    orb_acts = [a for a in p_orb if a.action_type == ActionType.PICKUP_ORB]
    assert len(orb_acts) == 1 and orb_acts[0].params["xy"] == (800, 520)

    # Full-match mocked execution replay across 6 stages (0 deadlocks, 0 combat drags!)
    class _MockController(TFTActionController):
        def __init__(self, r):
            super().__init__(r, safe_mode=False)
            self.calls = []
        def is_user_busy(self): return False
        def can_act(self, require_foreground=True, check_idle=False): return True
        def buy_shop_slot(self, s, slots, restore_cursor=False): self.calls.append(("buy", s)); return True
        def press_roll(self, btn_xy=None): self.calls.append(("roll",)); return True
        def press_roll_or_click(self, roll_btn_xy=None): self.calls.append(("roll",)); return True
        def press_buy_xp(self, btn_xy=None): self.calls.append(("xp",)); return True
        def press_buy_xp_or_click(self, xp_btn_xy=None): self.calls.append(("xp",)); return True
        def toggle_shop_lock(self, xy): self.calls.append(("lock",)); return True
        def sell_at_point(self, xy): self.calls.append(("sell",)); return True
        def deploy_bench_to_board(self, a, b): self.calls.append(("deploy",)); return True
        def bench_from_board(self, a, b): self.calls.append(("bench",)); return True
        def swap_board_units(self, a, b): self.calls.append(("swap",)); return True
        def equip_item_to_unit(self, a, b): self.calls.append(("equip",)); return True
        def craft_item_pair_on_unit(self, sa, sb, centers, u): self.calls.append(("craft", sa, sb)); return True
        def open_anvil_slot(self, a, b): self.calls.append(("anvil",)); return True
        def pick_augment(self, xy): self.calls.append(("aug",)); return True
        def reroll_augment(self, xy): self.calls.append(("aug_reroll",)); return True
        def carousel_move_to(self, xy): self.calls.append(("carousel",)); return True
        def pickup_orb(self, xy): self.calls.append(("orb",)); return True
        def scout_next_board(self): self.calls.append(("scout",)); return True
        def return_home_board(self): self.calls.append(("home",)); return True

    st_full = TFTGameStateTracker()
    mock_ctrl = _MockController(roi)
    exec_full = ClosedLoopExecutor(mock_ctrl, grounder, st_full, enable_vision_verify=False, shadow_only=False)
    stages_sim = [
        ("1-2", 2, 10, "planning", [sample_comp.champs[0], sample_comp.champs[1], None, None, None]),
        ("2-1", 4, 24, "planning", [sample_comp.champs[0], sample_comp.champs[2], None, None, None]),
        ("2-4", 4, 30, "carousel", [None] * 5),
        ("3-2", 6, 44, "combat", [sample_comp.champs[0], None, None, None, None]),
        ("4-2", 8, 56, "planning", [None, None, None, None, None]),
        ("5-1", 8, 42, "planning", [sample_comp.champs[0], None, None, None, None]),
    ]
    for stg, lvl, gld, ph, shp in stages_sim:
        st_full.update_hud(stage=stg, level=lvl, gold=gld, in_combat=(ph == "combat"), shop=shp)
        for _tick in range(4):
            acts = planner.plan(
                st_full,
                win,
                target_comp=sample_comp,
                phase=ph,
                camera_away=exec_full.camera_away,
                shop_locked=exec_full.shop_locked,
                rerolled_aug_slots=exec_full.rerolled_aug_slots,
                last_scout_ts=exec_full.last_scout_ts,
                swap_cooldown_pairs=exec_full.get_swap_cooldown_pairs(),
            )
            chosen = next((a for a in acts if not exec_full.is_in_cooldown(a.signature)), None)
            if chosen is None:
                break
            if ph == "combat":
                assert chosen.action_type not in PLANNING_ONLY_ACTIONS, f"Combat leaked {chosen.action_type}"
            res = exec_full.step(chosen, win, phase=ph, require_foreground=False)
            assert res.status in ("executed", "cooldown", "blocked_invariant")
    assert len(mock_ctrl.calls) >= 6, f"Expected active multi-stage execution, got {mock_ctrl.calls}"
    assert ("buy", 0) in mock_ctrl.calls and ("deploy",) in mock_ctrl.calls and ("carousel",) in mock_ctrl.calls
    exec_full.reset()
    assert exec_full.camera_away is False and exec_full.max_board_override is None

    print(f"[PASS] Computer-Use 26-Op Agent + Full-Match Stress Replay ({len(mock_ctrl.calls)} verified ops, 0 deadlocks)")


def test_round1_round2_regressions(db: MetaTFTDatabase) -> None:
    """Verify all Round 1 & Round 2 P0/P1/P2 fixes: CRAFT_RECIPES, DND cold-start & F3 guard, Armory, Carousel, OCR spikes, BUY_XP diff."""
    import time as _time
    from hextech.engine.bot_runner import BotRunner
    from hextech.engine.controller import TFTActionController

    # 1) All 39 CRAFT_RECIPES keys strictly sorted & reachable
    assert len(CRAFT_RECIPES) == 39, f"Expected 39 recipes, got {len(CRAFT_RECIPES)}"
    assert all(k == tuple(sorted(k)) for k in CRAFT_RECIPES), "Unsorted tuple key found in CRAFT_RECIPES!"
    assert CRAFT_RECIPES[tuple(sorted(("recurvebow", "needlesslylargerod")))][0] == "guinsoosrageblade"
    assert CRAFT_RECIPES[tuple(sorted(("recurvebow", "giantsbelt")))][0] == "nashorstooth"
    assert CRAFT_RECIPES[tuple(sorted(("tearofthegoddess", "chainvest")))][0] == "protectorsvow"
    assert all(k == tuple(sorted(k)) for k in ITEM_TO_RECIPE.values())

    # 2) Cold-start arming safety + DND F3 global-stop isolation
    cfg_cold = BotConfig(safe_copilot_mode=False, dnd_mode=True, agent_autoplay_enabled=True)
    runner = BotRunner(cfg_cold, db)
    assert runner.auto_running is False and runner.agent_autoplay_enabled is False and runner.agent_executor.shadow_only is True
    assert runner.dnd_mode is True and runner.controller.dnd_mode is True

    # Simulate Alt-Tab outside TFT with auto_running=True, xa_running=False -> guarded F3 MUST NOT enable Xả Vàng!
    runner.roi.is_tft_or_app_foreground = lambda app_pid=None: False  # type: ignore[method-assign]
    runner.auto_running = True
    runner.xa_running = False
    guarded_xa = runner._guarded_hotkey(runner.toggle_xa, global_stop_when=lambda: runner.xa_running)
    guarded_xa()
    _time.sleep(0.06)
    assert runner.xa_running is False, "DND leak: F3 outside TFT must NEVER turn Xả Vàng ON!"
    # When xa_running=True, emergency global stop MUST still turn it OFF!
    runner.xa_running = True
    guarded_xa()
    _time.sleep(0.08)
    assert runner.xa_running is False, "Emergency global F3 stop should turn active Xả Vàng OFF!"

    # 3) _emit_armory_tags signature & HUD signal payload (no TypeError on item_bench dicts!)
    emitted_armory: list = []
    runner.armory_hud_signal.connect(lambda tags: emitted_armory.append(tags))
    runner.state.update_hud(item_bench=[{"slot": 0, "key": "bfsword", "is_component": True}])
    sample_comp = db.comps[0]
    runner._emit_armory_tags(
        [
            {"slot_idx": 0, "index": 0, "key": "sparringgloves", "name": "Găng", "rect": [400, 480, 160, 200], "click_pt": (480, 580)},
            {"slot_idx": 1, "index": 1, "key": "chainvest", "name": "Giáp", "rect": [600, 480, 160, 200], "click_pt": (680, 580)},
        ],
        sample_comp,
    )
    assert len(emitted_armory) == 1 and len(emitted_armory[0]) == 2

    # 4) _scan_carousel_context Stage 2 (components), Stage 5 (completed items), and barrier probe without infinite deadlock
    win = runner.roi.compute_rois(0, 0, 1920, 1200)
    win.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1200})
    fake_frame = np.zeros((1200, 1920, 3), dtype=np.uint8)
    cx, cy = win["cx"], win["top"] + int(505 * win["scale"])
    # Stage 2 components
    runner.state.update_hud(stage="2-4")
    runner.item_scanner.scan_carousel_ring = lambda bgr, w, stage_num=2: {  # type: ignore[method-assign]
        "center_xy": (cx, cy),
        "tactician_xy": (cx + 420, cy),  # outside ring r_norm > 1.35
        "items": [
            {"key": "bfsword" if stage_num <= 4 else "infinityedge", "xy": (cx + 150, cy - 80), "score": 0.91},
            {"key": "chainvest" if stage_num <= 4 else "warmogsarmor", "xy": (cx - 150, cy + 80), "score": 0.88},
        ],
    }
    ctx2 = runner._scan_carousel_context(fake_frame, win, sample_comp)
    assert ctx2 is not None and ctx2["target_name"] in ("bfsword", "chainvest")
    # Simulate click sent while barrier still up -> next tick enters backoff & resets _carousel_prev_tac so probe after cooldown works!
    runner._carousel_clicked_since_tac = True
    ctx_backoff = runner._scan_carousel_context(fake_frame, win, sample_comp)
    assert ctx_backoff is None and runner._carousel_prev_tac is None and runner._carousel_clicked_since_tac is False
    runner._carousel_barrier_until = 0.0
    ctx_probe = runner._scan_carousel_context(fake_frame, win, sample_comp)
    assert ctx_probe is not None, "Carousel barrier backoff deadlocked instead of probing again!"
    # Stage 5 completed items
    runner.state.update_hud(stage="5-4")
    ctx5 = runner._scan_carousel_context(fake_frame, win, sample_comp)
    assert ctx5 is not None and ctx5["target_name"] in ("infinityedge", "warmogsarmor")

    # 5) BoardVisionScanner.count_items_under_bar 4-arg signature + UE 5.7 dark sell banner
    cnt_items = BoardVisionScanner.count_items_under_bar(np.zeros((160, 160, 3), dtype=np.uint8), 80, 40, 1.0)
    assert isinstance(cnt_items, int) and cnt_items >= 0
    dark_banner = np.full((150, 960, 3), (24, 22, 16), dtype=np.uint8)
    dark_banner[66:84, 420:540] = (230, 230, 230)
    assert ShopTemplateScanner.is_sell_banner(dark_banner) is True

    # 6) TFTGameStateTracker stage_tuple, 2-frame passive OCR spike guard, clear_unit_items + return_items_to_bench
    st_g = TFTGameStateTracker()
    st_g.update_hud(stage="2-1", level=4, cur_xp=0, max_xp=10, gold=20)
    assert st_g.stage_tuple() == (2, 1)
    st_g.update_hud(stage="2-7", level=9, capture_ts=500.0)
    assert st_g.stage == "2-1" and st_g.level == 4, "Single-frame passive OCR spike must be rejected!"
    st_g.update_hud(stage="2-7", level=9, capture_ts=501.0)
    assert st_g.stage == "2-7" and st_g.level == 9, "Two consecutive identical readings should latch!"
    st_g.set_board_unit(0, 3, "garen", star=1, items=["infinityedge", "bfsword"])
    removed_it = st_g.clear_unit_items("board", [0, 3])
    assert removed_it == ["infinityedge", "bfsword"]
    st_g.return_items_to_bench(removed_it)
    assert {it["key"] for it in st_g.item_bench} >= {"infinityedge", "bfsword"}

    # 7) ClosedLoopExecutor._roi_digit_changed single-digit sensitivity + USE_REFORGER 10-slot overflow guard
    box_a = np.full((40, 120, 3), 20, dtype=np.uint8)
    box_b = box_a.copy()
    box_b[12:24, 58:62] = 240  # ~48 bright pixels (~1.0% of ROI) simulating 54 -> 50 single-digit update
    assert ClosedLoopExecutor._roi_digit_changed(box_a, box_b) is True
    assert ClosedLoopExecutor._roi_digit_changed(box_a, box_a.copy()) is False
    ref_state = {
        "gold": 20,
        "level": 6,
        "board": {"0,3": {"key": "leona", "star": 2, "items": ["warmogsarmor", "bramblevest"]}},
        "bench": {},
        "item_bench": [{"slot": i, "key": "bfsword"} for i in range(9)],
    }
    assert ActionInvariantValidator.validate(
        AgentAction(ActionType.USE_REFORGER, {"zone": "board", "loc": (0, 3)}), "planning", ref_state, 6
    )[0] is False

    # 8) Economy breaks_interest, is_board_stabilized & DynamicCompSelector.find_auto_pivot
    assert breaks_interest(31, 2, 50) is True and breaks_interest(32, 2, 50) is False
    assert breaks_interest(55, 4, 50) is False
    assert is_board_stabilized({"level": 8, "hp": 72, "board": {"0,0": {"key": sample_comp.champs[0], "star": 2}}, "bench": {}}, sample_comp, db, 60.0) is False
    fake_lobby = [
        LobbyPlayer(name="Me", hp=90, level=5, alive=True, is_me=True, units=[]),
        LobbyPlayer(name="E1", hp=85, level=5, alive=True, is_me=False, units=[{"key": c, "tier": 2, "items": []} for c in sample_comp.champs[:4]]),
        LobbyPlayer(name="E2", hp=82, level=5, alive=True, is_me=False, units=[{"key": c, "tier": 1, "items": []} for c in sample_comp.champs[:4]]),
    ]
    piv = DynamicCompSelector(db).find_auto_pivot(sample_comp, fake_lobby, {"board": {}, "bench": {}, "item_bench": [], "augments": []}, "2-6", pivots_used=0)
    assert piv is None or piv[0].title != sample_comp.title

    # 9) Live-Match Round 3 Regressions: Thief's Gloves rule, stale-EoG item protection, Stage X-4 Carousel, 3-tick empty board guard, remover cooldown & timer guard
    # Thief's Gloves MUST be blocked on an itemized unit (0-item rule!)
    tg_state = {
        "gold": 20,
        "level": 6,
        "board": {
            "0,2": {"key": "kennen", "star": 2, "items": ["sunfirecape"]},
            "0,4": {"key": "jax", "star": 2, "items": []},
        },
        "bench": {},
        "item_bench": [{"slot": 0, "key": "thiefsgloves"}],
    }
    assert ActionInvariantValidator.validate(
        AgentAction(ActionType.EQUIP_ITEM, {"slot_idx": 0, "item_key": "thiefsgloves", "zone": "board", "loc": (0, 2)}),
        "planning", tg_state, 6
    )[0] is False
    assert ActionInvariantValidator.validate(
        AgentAction(ActionType.EQUIP_ITEM, {"slot_idx": 0, "item_key": "thiefsgloves", "zone": "board", "loc": (0, 4)}),
        "planning", tg_state, 6
    )[0] is True

    # Thief's Gloves temp bonus items filtered from equipped_counts & return_items_to_bench + stale-EoG item protection!
    st_tg = TFTGameStateTracker()
    st_tg.update_hud(stage="4-1", level=6, gold=50, in_combat=False)
    st_tg.set_board_unit(0, 2, "taric", star=2, items=["thiefsgloves", "needlesslylargerod", "titansresolve"])
    assert st_tg.equipped_counts == {"thiefsgloves": 1}, f"TG bonus items leaked into equipped_counts: {st_tg.equipped_counts}"
    eog_snap = [{"key": "taric", "tier": 2, "items": ["thiefsgloves", "needlesslylargerod", "titansresolve"]}]
    st_tg.sync_live_board_and_bench([(0, 2)], eog_snap, [], eog_version=972.0)
    stripped = st_tg.clear_unit_items("board", (0, 2))
    st_tg.return_items_to_bench(stripped)
    assert [it["key"] for it in st_tg.item_bench] == ["thiefsgloves"], f"TG bonus items leaked onto bench: {st_tg.item_bench}"
    # Same-round stale EoG (eog_version=972.0) MUST NOT restore removed items back onto Taric!
    st_tg.sync_live_board_and_bench([(0, 2)], eog_snap, [], eog_version=972.0)
    assert st_tg.board[(0, 2)].items == [], "Stale same-round EoG restored removed items onto Taric!"
    # New round EoG (eog_version=1030.0) refreshes cleanly
    st_tg.sync_live_board_and_bench([(0, 2)], eog_snap, [], eog_version=1030.0)
    assert len(st_tg.board[(0, 2)].items) == 3

    # Empty-board 3-tick post-combat return guard (2 empty ticks must NOT wipe 2+ board units!)
    st_tg.set_board_unit(0, 4, "jax", star=2)
    st_tg.reconcile_vision_board([])
    st_tg.reconcile_vision_board([])
    assert len(st_tg.board) == 2, "2 empty vision ticks prematurely wiped board during post-combat return!"
    st_tg.reconcile_vision_board([])
    assert len(st_tg.board) == 0

    # Stage 3-4 / 2-4 / 1-1 Carousel phase detection even when TFT.log says planning
    runner.state.reset()
    runner.live_pool.phase = "planning"
    runner.state.update_hud(stage="3-4", in_combat=False)
    assert runner._compute_active_phase() == "carousel", "Stage 3-4 must be detected as carousel!"
    runner.state.update_hud(stage="3-5", in_combat=False)
    assert runner._compute_active_phase() == "planning"
    assert ShopTemplateScanner.is_shop_hud_visible(np.full((70, 190, 3), (40, 140, 60), dtype=np.uint8), None) is False

    # Round timer <= 3s skips low-priority ROLL_SHOP
    st_tm = TFTGameStateTracker()
    st_tm.update_hud(stage="4-2", level=8, gold=56, hp=75, shop=[None] * 5)
    p_low_t = runner.fsm_planner.plan(st_tm, win, target_comp=sample_comp, phase="planning", round_timer_s=2)
    assert not any(a.action_type == ActionType.ROLL_SHOP for a in p_low_t), "Should not roll with <=3s left on planning timer!"

    # 10) Slow-Roll 3★ Bench Protection & Unknown-Sell Hard Ban + Bench Identity Remap + Item-Drag Verify
    unk_state = {"gold": 47, "level": 6, "board": {}, "bench": {"0": {"key": "unknown", "star": 1, "items": []}}, "item_bench": []}
    assert ActionInvariantValidator.validate(
        AgentAction(ActionType.SELL_BENCH, {"bench_idx": 0, "champ_key": "unknown"}), "planning", unk_state, 6
    )[0] is False, "ActionInvariantValidator must NEVER allow selling 'unknown' bench units!"

    sr_comp = next((c for c in db.comps if "lvl 6" in c.play_style.lower() and c.stars), sample_comp)
    st_sr = TFTGameStateTracker()
    st_sr.update_hud(stage="4-1", level=6, gold=47, hp=85, in_combat=False)
    for bi in range(6):
        st_sr.set_board_unit(0, bi, sr_comp.champs[bi % len(sr_comp.champs)], star=1)
    # Fill 8/9 bench slots with 3★ star_targets + target_champs + unknown units at 47g (3g shy of 50g!)
    for bi in range(8):
        ck_b = "unknown" if bi < 4 else (sr_comp.stars[0] if bi < 6 else sr_comp.champs[bi % len(sr_comp.champs)])
        st_sr.set_bench_unit(bi, ck_b, star=1)
    p_sr = runner.fsm_planner.plan(st_sr, win, target_comp=sr_comp, phase="planning", gold_known=True)
    assert not any(a.action_type == ActionType.SELL_BENCH for a in p_sr), (
        f"Slow-Roll 3★ comp at 8/9 bench & 47g MUST NOT sell targets/unknowns! Got {[a.label for a in p_sr]}"
    )

    # Bench slot identity remap (Jax at slot 7 shifts to slot 6 -> keeps 'jax', NOT 'unknown'!)
    st_rm = TFTGameStateTracker()
    st_rm.set_bench_unit(7, "jax", star=2)
    st_rm.sync_live_board_and_bench([], [], [6])
    st_rm.sync_live_board_and_bench([], [], [6])
    assert 6 in st_rm.bench and st_rm.bench[6].key == "jax" and st_rm.bench[6].star == 2, f"Bench remap failed: {st_rm.bench}"

    # EQUIP_ITEM post-action vision verify fails when item bench slot pixels are unchanged (stops infinite item drags!)
    st_eq = TFTGameStateTracker()
    st_eq.set_board_unit(0, 3, "jax", star=2, items=[])
    st_eq.update_hud(item_bench=[{"slot": 0, "key": "infinityedge", "is_component": False}])
    static_slot = np.full((50, 50, 3), 120, dtype=np.uint8)
    class _NoOpEquipCtrl(TFTActionController):
        def __init__(self, r): super().__init__(r, safe_mode=False)
        def is_user_busy(self): return False
        def can_act(self, require_foreground=True, check_idle=False): return True
        def equip_item_to_unit(self, a, b): return True
    exec_eq = ClosedLoopExecutor(_NoOpEquipCtrl(runner.roi), SetOfMarksGrounder(), st_eq, grab_fn=lambda _r: static_slot.copy(), shadow_only=False)
    eq_act = AgentAction(ActionType.EQUIP_ITEM, {"slot_idx": 0, "zone": "board", "loc": (0, 3), "item_key": "infinityedge"}, label="Lắp IE")
    res_eq = exec_eq.step(eq_act, win, phase="planning", require_foreground=False)
    assert res_eq.status == "failed_verify", f"Expected failed_verify when item didn't leave slot, got {res_eq}"
    assert len(st_eq.item_bench) == 1 and st_eq.board[(0, 3)].items == []

    # 11) Real-Time UE 5.7 TFT.log Event Stream + BotRunner / State / Streak Economy Integration
    import tempfile
    import time
    from hextech.data.event_stream import TFTLogEventStream

    es = TFTLogEventStream(start_at_end=False)
    sample_log = [
        "[2026.12.17-10.00.00:100][  1]LogTFT: Entering LobbyState[ETFTLobbyState::InGame]",
        "[2026.12.17-10.00.05:200][  2]LogTFT: TFTAudioEventSubsystem: Event[MS_VO_Kobuko19_Encounter]",
        "[2026.12.17-10.00.10:300][  3]LogTFT: UTFMusicPlayerSubsystem::SwitchToMusic - Switched to music [MS_Music_Set19_Carousel]",
        "[2026.12.17-10.00.28:400][  4]LogTFT: UTFMusicPlayerSubsystem::Stop music [MS_Music_Set19_Carousel]",
        # 3 initial PvE rounds (do not count toward PvP streak)
        "[2026.12.17-10.01.00:000][  5]LogTFT: ETFTPhaseType::PlanningDeparture",
        "[2026.12.17-10.01.20:000][  6]LogTFT: Audio.Event.VO.Army.Round.UnitCombatVictory Actor[TFTCharacter_1 {DA_Nasus19}]",
        "[2026.12.17-10.01.25:000][  7]LogTFT: ETFTPhaseType::CombatDeparture",
        "[2026.12.17-10.02.00:000][  8]LogTFT: ETFTPhaseType::PlanningDeparture",
        "[2026.12.17-10.02.25:000][  9]LogTFT: ETFTPhaseType::CombatDeparture",
        "[2026.12.17-10.03.00:000][ 10]LogTFT: ETFTPhaseType::PlanningDeparture",
        "[2026.12.17-10.03.25:000][ 11]LogTFT: ETFTPhaseType::CombatDeparture",
        # Round 4 (2-1 PvP) -> Loss! (streak = -1)
        "[2026.12.17-10.04.00:000][ 12]LogTFT: ETFTPhaseType::PlanningDeparture",
        "[2026.12.17-10.04.25:000][ 13]LogTFT: ETFTPhaseType::CombatDeparture",
        # Round 5 (2-2 PvP) -> Win! (streak = +1)
        "[2026.12.17-10.05.00:000][ 14]LogTFT: ETFTPhaseType::PlanningDeparture",
        "[2026.12.17-10.05.20:000][ 15]LogTFT: Audio.Event.VO.Army.Round.UnitCombatVictory Actor[TFTCharacter_2 {DA_Nasus19}]",
        "[2026.12.17-10.05.25:000][ 16]LogTFT: ETFTPhaseType::CombatDeparture",
        # Local purchase (normal + InterruptChannel-blocked), 2★ & 3★ star-up, cursor drag, unlock, AFK
        "[2026.12.17-10.05.30:000][ 17]LogTFT: Audio.Event.VO.Unit.Purchase Actor[TFTCharacter_10 {DA_Jax19}]",
        "[2026.12.17-10.05.31:000][ 18]LogTFT: InterruptChannel[AC_VO_Action_Shop] Audio.Event.VO.Unit.Purchase Actor[TFTCharacter_11 {DA_Nasus19}]",
        "[2026.12.17-10.05.32:000][ 19]LogTFT: Audio.Event.VO.Unit.StarUp.2Star Actor[TFTCharacter_11 {DA_Nasus19}]",
        "[2026.12.17-10.05.33:000][ 20]LogTFT: Audio.Event.VO.Unit.StarUp.3Star Actor[TFTCharacter_11 {DA_Nasus19}]",
        "[2026.12.17-10.05.34:000][ 21]LogTFT: TFTCursorSubsystem: Cursor style changed Style[ETFTCursorStyle::Drag]",
        "[2026.12.17-10.05.35:000][ 22]LogTFT: TFTCursorSubsystem: Cursor style changed Style[ETFTCursorStyle::Default]",
        "[2026.12.17-10.05.36:000][ 23]LogTFT: AC_VO_Unlock19 Event[A_VO_Ashe19_Unlock_Cue]",
        "[2026.12.17-10.05.37:000][ 24]LogTFT: TFTPlayerAFKSubsystem: Updated player AFK - PlayerState[P1] PlayerName[EnemyBot] bNewIsAFK[1]",
    ]
    evs = es.feed_lines(sample_log)
    kinds = [e.kind for e in evs]
    assert "match_start" in kinds and "encounter" in kinds
    assert es.opening_encounter == "kobuko"
    assert es.win_streak == 1
    assert es.purchased_counts.get("jax") == 1 and es.purchased_counts.get("nasus") == 1
    assert "nasus" in es.starred_3_champs
    assert "ashe" in es.unlocked_champs
    assert "EnemyBot" in es.afk_players
    assert es.cursor_dragging is False

    # Incremental file-tailing + mid-match bootstrap + log truncation recovery + BotRunner._process_log_events()
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_log = Path(tmpd) / "TFT.log"
        tmp_log.write_text("\n".join(sample_log[:4]) + "\n", encoding="utf-8")
        # Mid-match bootstrap attaches at end & seeds opening_encounter without replaying old events
        es_boot = TFTLogEventStream(log_path=tmp_log, start_at_end=True)
        assert es_boot.poll() == []
        assert es_boot.opening_encounter == "kobuko" and es_boot.phase == "planning"

        # Wire live runner to temp log and append manual buy, deduplicated bot buy, and 3★ star-up
        runner.event_stream = es_boot
        runner._event_stream_bootstrapped = False
        runner.set_targets(["nasus", "jax"], sample_comp)
        runner.state.reset()
        runner.state.set_board_unit(0, 3, "nasus", star=2)
        runner._recent_bot_buys["jax"] = time.time()  # bot just bought jax -> must deduplicate!

        with tmp_log.open("a", encoding="utf-8") as f:
            f.write("[2026.12.17-10.06.00:000][ 30]LogTFT: Audio.Event.VO.Unit.Purchase Actor[TFTCharacter_20 {DA_Jax19}]\n")
            f.write("[2026.12.17-10.06.01:000][ 31]LogTFT: Audio.Event.VO.Unit.Purchase Actor[TFTCharacter_21 {DA_Varus19}]\n")
            f.write("[2026.12.17-10.06.02:000][ 32]LogTFT: Audio.Event.VO.Unit.StarUp.3Star Actor[TFTCharacter_11 {DA_Nasus19}]\n")
            f.write("[2026.12.17-10.06.03:000][ 33]LogTFT: UTFMusicPlayerSubsystem::SwitchToMusic - Switched to music [MS_Music_Set19_Carousel]\n")
        runner._process_log_events()
        assert runner.state.opening_encounter == "kobuko", "Bootstrap must copy opening_encounter to GameState!"
        assert any(u.key == "varus" for u in runner.state.bench.values()), "Human manual buy must sync to bench!"
        assert not any(u.key == "jax" for u in runner.state.bench.values()), "Recent bot buy must be deduplicated!"
        assert runner.state.board[(0, 3)].star == 3, "StarUp.3Star must upgrade board unit to 3★!"
        assert "nasus" not in runner.target_champs, "StarUp.3Star must auto-remove champion from target_champs!"
        assert runner._compute_active_phase() == "carousel", "Carousel music event must immediately activate carousel phase!"

        # Match end must emit strictly ONCE even when WB_Victory_C + Exiting InGame + EOG Summary all fire
        with tmp_log.open("a", encoding="utf-8") as f:
            f.write("[2026.12.17-10.35.30:000][ 40]LogUIActionRouter: Applying input config for leaf-most node [WB_Victory_C_1]\n")
            f.write("[2026.12.17-10.35.43:000][ 41]TFT: Exiting LobbyState[ETFTLobbyState::InGame]\n")
            f.write("[2026.12.17-10.35.43:001][ 42]TFT: Entering LobbyState[ETFTLobbyState::EndOfGameSummary]\n")
        end_evs = es_boot.poll()
        assert len(end_evs) == 1 and end_evs[0].kind == "match_end" and end_evs[0].data.get("victory") is True

        # Truncation / client restart recovery
        tmp_log.write_text("[2026.12.17-11.00.00:000][  1]LogTFT: Entering LobbyState[ETFTLobbyState::InGame]\n", encoding="utf-8")
        rot_evs = es_boot.poll()
        assert len(rot_evs) == 1 and rot_evs[0].kind == "match_start" and es_boot.opening_encounter == ""

    # Streak-aware LevelingPlanner (Win-Streak >= 3 tempo push on 3-1 vs Loss-Streak <= -3 skip 2-3 pre-level)
    assert LevelingPlanner.should_buy_xp("3-1", level=5, gold=24, hp=88, play_style="Fast 8", streak=3)[0] is True
    assert LevelingPlanner.should_buy_xp("2-3", level=4, gold=14, hp=82, play_style="Fast 8", cur_xp=6, max_xp=10, streak=0)[0] is True
    assert LevelingPlanner.should_buy_xp("2-3", level=4, gold=14, hp=82, play_style="Fast 8", cur_xp=6, max_xp=10, streak=-3)[0] is False

    # 12) Set 19 Challenger Augment Advisor End-to-End & Integration Regression Suite
    from hextech.engine.planners import AugmentContext
    from hextech.ui.dialogs import AugmentAdvisorDialog
    from hextech.ui.hud_overlays import AugmentOverlay

    # 12a) Exact rarity, resolved descriptions (0 <TFTCurveTable> tags), 7 Set 19 Hero Augments, meta tiers
    assert len(db.augments) >= 350
    assert sum(1 for a in db.augments if "<TFTCurveTable" in (a.desc or "")) == 0, "CurveTable XML leaked into AugmentInfo.desc!"
    hero_augs = [a for a in db.augments if getattr(a, "is_hero", False)]
    assert len(hero_augs) == 7, f"Expected 7 Set 19 Hero Augments, got {len(hero_augs)}"
    assert sum(1 for a in db.augments if getattr(a, "meta_tier", "")) >= 340, "Expected live MetaTFT meta_tier coverage!"

    # 12b) meta_rank_pct direction sanity (top-of-tier A must score > bottom-of-tier A, never inverted!)
    a_tier = [a for a in db.augments if a.meta_tier == "A" and not a.traits and not a.is_hero and a.tier == "Gold"]
    if len(a_tier) >= 2:
        a_top = max(a_tier, key=lambda x: x.meta_rank_pct)
        a_bot = min(a_tier, key=lambda x: x.meta_rank_pct)
        if (a_top.meta_rank_pct - a_bot.meta_rank_pct) >= 0.4 and a_top.archetypes == a_bot.archetypes:
            s_top = runner.augment_advisor.score_single(a_top, None, AugmentContext(stage="2-1"), [], AugmentDirectives())["score"]
            s_bot = runner.augment_advisor.score_single(a_bot, None, AugmentContext(stage="2-1"), [], AugmentDirectives())["score"]
            assert s_top > s_bot, f"meta_rank_pct inverted! top={s_top} vs bot={s_bot}"

    # 12c) Tab 2 category filter ('emblem' -> 'trait', 'Mọi vòng' -> all stages) returns real results, NEVER 0!
    emblem_rows = runner.augment_advisor.rank_all_augments(sample_comp, AugmentContext(stage="2-1"), stage_filter="Mọi vòng", category_filter="emblem")
    assert len(emblem_rows) >= 20, f"Expected >=20 Emblem/Trait augments, got {len(emblem_rows)}"

    # 12d) Set 19 AugmentDirectives accuracy (HedgeFund=100, InvestStratII=70, CapitalGains=50, Invested+=80, UpwardMobility=3g, lore exclusion)
    d_hf = AugmentDirectives.from_augments(["DA_HedgeFund"], db=db)
    assert d_hf.interest_cap == 100
    d_cg = AugmentDirectives.from_augments(["DA_CapitalGainsI"], db=db)
    assert d_cg.interest_cap == 50
    d_inv2 = AugmentDirectives.from_augments(["DA_InvestmentStrategy"], db=db)
    assert d_inv2.interest_cap == 70
    d_inv1 = AugmentDirectives.from_augments(["DA_InvestmentStrategyI"], db=db)
    assert d_inv1.interest_cap == 50
    d_invp = AugmentDirectives.from_augments(["DA_InvestedPlus"], db=db)
    assert d_invp.free_roll_gold_cap == 80
    d_up = AugmentDirectives.from_augments(["DA_UpwardMobility"], db=db)
    assert d_up.xp_cost == 3
    d_lore = AugmentDirectives.from_augments(["DA_GildedSteel", "DA_BirthdayReunion"], db=db)
    assert d_lore.bonus_team_size == 0, "Esports lore text must NEVER grant +1 team size!"

    # 12e) GameState canonical deduplication (VI name + DA_* API ID collapse into 1 augment)
    st_aug = TFTGameStateTracker()
    st_aug.add_augment("Vay Tạm Ứng", canonical_key="DA_AdvancedLoan")
    st_aug.add_augment("DA_AdvancedLoan", canonical_key="DA_AdvancedLoan")
    assert len(st_aug.augments_picked) == 1, f"Duplicate picked augment leaked: {st_aug.augments_picked}"

    # 12f) UE 5.7 EventStream augment_open / reroll secondary load / augment_close lifecycle
    es_aug = TFTLogEventStream(start_at_end=False)
    aug_evs = es_aug.feed_lines([
        "[2026.12.17-10.00.00:000][  1]TFT: Entering LobbyState[ETFTLobbyState::InGame]",
        "[2026.12.17-10.01.00:000][ 10]TFT: TFTLoadingSubsystem_1: Load completed RequestId[6] Profile[ETFTLoadingBundle::Match] Mode[ETFTLoadingMode::Asset] Background[1] Assets[3] Tasks[0] DurationSeconds[0.02]",
        # Reroll asset load while modal open must NOT re-emit augment_open or overwrite primary RequestId[6]!
        "[2026.12.17-10.01.05:000][ 11]TFT: TFTLoadingSubsystem_1: Load completed RequestId[9] Profile[ETFTLoadingBundle::Match] Mode[ETFTLoadingMode::Asset] Background[1] Assets[1] Tasks[0] DurationSeconds[0.01]",
        "[2026.12.17-10.01.06:000][ 12]TFT: TFTLoadingSubsystem_1: Unload RequestId[9]",
        "[2026.12.17-10.01.10:000][ 13]TFT: TFTLoadingSubsystem_1: Unload RequestId[6]",
    ])
    assert [e.kind for e in aug_evs] == ["match_start", "augment_open", "augment_close"], f"Unexpected augment lifecycle events: {aug_evs}"
    assert es_aug.augment_modal_open is False

    # 12g) AugmentOverlay bottom pill 0px overlap with reroll_rect + Alt-Tab HUD restore
    sim_w1080 = runner.roi.compute_rois(0, 0, 1920, 1080)
    c0_geom = sim_w1080["augment_cards"][0]
    assert c0_geom["reroll_pt"][1] < sim_w1080["gold_rect"][1], "reroll_pt must be strictly above Gold/Shop bar!"
    assert c0_geom["reroll_rect"][1] + c0_geom["reroll_rect"][3] + 6 < sim_w1080["gold_rect"][1]

    print("[PASS] Round 1, Round 2, Live-Match Round 3, Slow-Roll/Item-Verify, UE5 Event Stream & Challenger Augment Advisor Suite (all assertions passed)")


def render_ui_snapshots(db: MetaTFTDatabase) -> None:
    """Render MainWindow, FloatingOverlay, MetaCompPickerDialog, and TacticalBoardDialog to PNGs."""
    # Prefetch icons so champion portraits render crisply!
    dl = db.prefetch_icons(max_workers=12)
    print(f"[INFO] Prefetched {dl} new CDN icons")

    from PySide6.QtWidgets import QApplication
    from hextech.engine.bot_runner import BotRunner
    from hextech.theme import LIQUID_GLASS_QSS
    from hextech.ui.board_panel import TacticalBoardDialog
    from hextech.ui.dialogs import MetaCompPickerDialog
    from hextech.ui.floating_overlay import FloatingLiquidOverlay
    from hextech.ui.hud_overlays import HUDManager
    from hextech.ui.main_window import HextechMainWindow

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(LIQUID_GLASS_QSS)
    cfg = BotConfig.load()
    runner = BotRunner(cfg, db)
    win = HextechMainWindow(cfg, db, runner)
    hud = HUDManager(cfg, runner)
    overlay = FloatingLiquidOverlay(cfg, db, runner, win.open_board_panel, win.open_artifact_advisor, win.open_quick_settings)
    win.attach_overlays(overlay, hud)

    # Populate UI synchronously with live Set 19 data & pick first meta comp
    win._on_sync_done(True, f"MetaTFT Mùa 19: {len(db.champions)} tướng, {len(db.comps)} đội hình.")
    win._on_riot_status({"riot_id": "Little Goblin #1103", "client": "TFT Standalone", "phase": "Lobby", "status_text": "🟢 Sảnh chờ (TFT Standalone)"})
    win.apply_comp(db.comps[0])
    app.processEvents()

    snap_dir = Path(r"C:\Users\IW\.gemini\antigravity\brain\bec7c950-23d8-41df-8aad-20745ae09466\scratch\ui_verify")
    snap_dir.mkdir(parents=True, exist_ok=True)

    win.show()
    app.processEvents()
    win.grab().save(str(snap_dir / "clone_main_window.png"))

    overlay.pinned = True
    overlay.expanded = True
    overlay.show()
    app.processEvents()
    overlay.grab().save(str(snap_dir / "clone_floating_overlay.png"))

    picker = MetaCompPickerDialog(db, win.all_teams, win.active_comp)
    picker.show()
    app.processEvents()
    picker.grab().save(str(snap_dir / "clone_comp_picker.png"))
    picker.close()

    board = TacticalBoardDialog(lambda: [(0, 2), (0, 4), (3, 0), (3, 6)], lambda: None)
    board.canvas.set_occupied([(0, 2), (0, 4), (3, 0), (3, 6)])
    board.canvas.set_ghost_map(
        {rc: (db.champions[ck].name if ck in db.champions else ck) for rc, ck in build_counter_positioning(db.comps[0], db).items()}
    )
    board.show()
    app.processEvents()
    board.grab().save(str(snap_dir / "clone_board_panel.png"))
    board.close()

    # Render Shadow Dry-Run HUD preview over synthetic 1440x900 TFT arena
    from hextech.agent.shadow_hud import ShadowAgentHUD

    sim_win = runner.roi.compute_rois(0, 0, 1440, 900)
    sim_win.update({"found": True, "left": 0, "top": 0, "width": 1440, "height": 900})
    sim_state = TFTGameStateTracker()
    sample_comp = db.comps[0]
    c0 = sample_comp.champs[0]
    c1 = sample_comp.champs[1] if len(sample_comp.champs) > 1 else c0
    sim_state.update_hud(stage="3-2", hp=84, gold=42, level=6, shop=[c0, None, c1, None, None])
    sim_state.set_board_unit(0, 3, c0, star=2)
    sim_state.set_bench_unit(2, c1, star=1)
    sim_state.update_hud(item_bench=[{"slot": 0, "key": "bfsword"}, {"slot": 1, "key": "sparringgloves"}])
    sim_actions = runner.fsm_planner.plan(sim_state, sim_win, target_comp=sample_comp, phase="planning")

    shadow_hud = ShadowAgentHUD()
    shadow_hud.set_plan(sim_win, sim_actions, phase="planning", safe_mode=True, force_show=True)
    app.processEvents()
    # Composite Shadow HUD over a dark TFT-like arena backdrop so arrows/rings pop clearly in screenshot!
    from PySide6.QtGui import QColor, QPainter, QPixmap

    backdrop = QPixmap(1440, 900)
    backdrop.fill(QColor("#0A1322"))
    painter = QPainter(backdrop)
    painter.drawPixmap(0, 0, shadow_hud.grab())
    painter.end()
    backdrop.save(str(snap_dir / "clone_shadow_hud.png"))
    shadow_hud.close()

    # Render Rich AugmentOverlay over synthetic 1440x900 3-card modal + AugmentAdvisorDialog Tab 1 & Tab 2
    from hextech.engine.planners import AugmentContext
    from hextech.ui.dialogs import AugmentAdvisorDialog
    from hextech.ui.hud_overlays import AugmentOverlay

    aug_sample_names = [a.name for a in db.augments if a.tier == "Gold" and "2-1" in (a.rounds or [])][:3]
    if len(aug_sample_names) < 3:
        aug_sample_names = ["Vay Tạm Ứng", "Thăng Hoa", "Khu Giao Dịch"]
    aug_ctx_snap = AugmentContext(stage="2-1", hp=88, gold=16, level=4)
    aug_scored = runner.augment_advisor.score_choices(
        aug_sample_names, sample_comp, stage="2-1", ctx=aug_ctx_snap, comp_selector=runner.comp_selector
    )
    aug_cards_sim = sim_win["augment_cards"]
    for idx_c, ch_s in enumerate(aug_scored.get("choices") or []):
        if idx_c < len(aug_cards_sim):
            ch_s["card_rect"] = list(aug_cards_sim[idx_c]["card_rect"])
            ch_s["title_rect"] = list(aug_cards_sim[idx_c]["title_rect"])
            ch_s["reroll_rect"] = list(aug_cards_sim[idx_c]["reroll_rect"])
            ch_s["reroll_pt"] = tuple(aug_cards_sim[idx_c]["reroll_pt"])

    aug_ov = AugmentOverlay()
    aug_ov.show_advice(sim_win, aug_scored, force_show=True)
    app.processEvents()
    aug_bg = QPixmap(1440, 900)
    aug_bg.fill(QColor("#09111F"))
    p_aug = QPainter(aug_bg)
    # Paint dark placeholder card + reroll outlines so alignment & 0px overlap are clearly visible!
    for cg in aug_cards_sim:
        cr = cg["card_rect"]
        rr = cg["reroll_rect"]
        p_aug.fillRect(cr[0], cr[1], cr[2], cr[3], QColor(20, 32, 54))
        p_aug.fillRect(rr[0], rr[1], rr[2], rr[3], QColor(22, 95, 118))
    p_aug.drawPixmap(0, 0, aug_ov.grab())
    p_aug.end()
    aug_bg.save(str(snap_dir / "clone_augment_overlay.png"))
    aug_ov.close()

    aug_dlg = AugmentAdvisorDialog(
        db=db, advisor=runner.augment_advisor, runner=runner, active_comp=sample_comp, season=cfg.season, stay_on_top=False
    )
    aug_dlg.update_live_payload(aug_scored)
    aug_dlg.show()
    app.processEvents()
    aug_dlg.grab().save(str(snap_dir / "clone_augment_dialog_tab1.png"))
    aug_dlg.tabs.setCurrentIndex(1)
    app.processEvents()
    aug_dlg.grab().save(str(snap_dir / "clone_augment_dialog_tab2.png"))
    aug_dlg.close()

    overlay.close()
    hud.close_all()
    win.close()
    print(f"[PASS] Rendered 8 UI + Shadow + Augment verification screenshots to {snap_dir}")


if __name__ == "__main__":
    ensure_dirs()
    test_normalizers_and_math()
    test_auto_roi_and_ocr()
    test_game_state_and_llm_guard()
    database = test_live_metatft_and_planners()
    test_riot_bridge_and_hybrid_shop(database)
    test_computer_use_agent_26_ops(database)
    test_round1_round2_regressions(database)
    render_ui_snapshots(database)
    print("\nALL TESTS PASSED SUCCESSFULLY!")
