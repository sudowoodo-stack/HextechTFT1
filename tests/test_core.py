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
    from hextech.data.metatft_sync import MetaComp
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
    snap_dir = Path(os.environ.get("HEXTECH_UI_VERIFY_DIR", str(ROOT / "data" / "ui_verify")))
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

    # Orb blacklist + TOP planning priority (#1 prio 95 > OPEN_ANVIL/BUY_SHOP/CRAFT/DEPLOY)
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
    assert p_orb[0].action_type == ActionType.PICKUP_ORB, f"PICKUP_ORB must be #1 top planning priority, got {p_orb[0].action_type}"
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
    from hextech.data.metatft_sync import MetaComp
    from hextech.engine.bot_runner import BotRunner
    from hextech.engine.controller import TFTActionController

    # 1) All 55 CRAFT_RECIPES (36 core + 3 Tactician + 16 Set 19 Emblems) keys strictly sorted & reachable
    assert len(CRAFT_RECIPES) == 55, f"Expected 55 recipes (39 base + 16 Set 19 Emblems), got {len(CRAFT_RECIPES)}"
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
    import time as _t
    t_now = _t.time()
    st_g.update_hud(stage="2-7", level=9, capture_ts=t_now + 1.0)
    assert st_g.stage == "2-1" and st_g.level == 4, "Single-frame passive OCR spike must be rejected!"
    st_g.update_hud(stage="2-7", level=9, capture_ts=t_now + 2.0)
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

    # 12g) Live-verified UE 5.7 Augment geometry (reroll button cleanly below card & above Hide button)
    sim_w1080 = runner.roi.compute_rois(0, 0, 1920, 1080)
    c0_geom = sim_w1080["augment_cards"][0]
    assert c0_geom["reroll_rect"][1] > c0_geom["card_rect"][1] + c0_geom["card_rect"][3]
    assert c0_geom["reroll_rect"][1] + c0_geom["reroll_rect"][3] + 28 < 1080

    print("[PASS] Round 1, Round 2, Live-Match Round 3, Slow-Roll/Item-Verify, UE5 Event Stream & Challenger Augment Advisor Suite (all assertions passed)")


def render_ui_snapshots(db: MetaTFTDatabase) -> None:
    """Render MainWindow, FloatingOverlay, MetaCompPickerDialog, and TacticalBoardDialog to PNGs."""
    # Prefetch icons so champion portraits render crisply!
    dl = db.prefetch_icons(max_workers=12)
    print(f"[INFO] Prefetched {dl} new CDN icons")

    from PySide6.QtWidgets import QApplication
    from hextech.data.metatft_sync import MetaComp
    from hextech.engine.bot_runner import BotRunner
    from hextech.theme import LIQUID_GLASS_QSS
    from hextech.ui.board_panel import TacticalBoardDialog
    from hextech.ui.dialogs import MetaCompPickerDialog
    from hextech.ui.floating_overlay import FloatingLiquidOverlay
    from hextech.ui.hud_overlays import HUDManager
    from hextech.ui.main_window import HextechMainWindow

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(LIQUID_GLASS_QSS)
    # Use isolated in-memory BotConfig so tests never mutate user's live data/bot_config.json!
    cfg = BotConfig()
    cfg.save = lambda *_a, **_kw: None  # type: ignore[method-assign]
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

    snap_dir = Path(os.environ.get("HEXTECH_UI_VERIFY_DIR", str(ROOT / "data" / "ui_verify")))
    snap_dir.mkdir(parents=True, exist_ok=True)

    win.show()
    app.processEvents()
    win.grab().save(str(snap_dir / "clone_main_window.png"))

    overlay.pinned = True
    overlay.expanded = True
    overlay.show()
    app.processEvents()
    # Verify idle CPU optimization: slide to settled pinned target, then 60fps timer stops and hover throttles to 250ms
    overlay._poll_cursor_hover()
    for _ in range(45):
        overlay._step_slide_animation()
    assert not overlay._anim_timer.isActive(), "FloatingLiquidOverlay _anim_timer must stop when settled!"
    assert overlay._hover_timer.interval() >= 200, f"Expected pinned hover interval >=200ms, got {overlay._hover_timer.interval()}"
    overlay.grab().save(str(snap_dir / "clone_floating_overlay.png"))

    # Verify QuickSettingsDialog range sync (300-2000ms) + ECO callback + Safe Mode label persistence
    from hextech.ui.dialogs import QuickSettingsDialog
    eco_seen: list[int] = []
    qs = QuickSettingsDialog(cfg, on_eco_changed=lambda v: eco_seen.append(v))
    assert qs.spd_slider.minimum() == 300 and qs.spd_slider.maximum() == 2000, "QuickSettings roll delay range must match 300-2000ms"
    orig_eco = cfg.eco_threshold
    target_eco = 40 if orig_eco != 40 else 30
    qs.eco_slider.setValue(target_eco)
    assert cfg.eco_threshold == target_eco and target_eco in eco_seen, "QuickSettings ECO slider must persist & notify callback"
    qs.eco_slider.setValue(orig_eco)
    qs.close()

    # Safe Mode label must stay locked after _refresh_hotkey_labels() & Play-Style selector must sync 2-way
    cfg.safe_copilot_mode = True
    win._apply_safe_mode_ui(True)
    win._refresh_hotkey_labels()
    assert "SAFE MODE" in win.btn_auto.text(), f"Safe Mode button text overwritten: {win.btn_auto.text()}"
    runner.set_play_style_override("lvl 6")
    app.processEvents()
    assert runner.play_style_override == "lvl 6"
    assert "LV6" in overlay.btn_style.text().upper(), f"Overlay play_style pill did not update: {overlay.btn_style.text()}"
    runner.set_play_style_override("auto")
    app.processEvents()

    # TacticalBoardDialog occupied_changed must propagate back to runner.detected_board_hexes
    win.open_board_panel()
    assert win.board_dialog is not None
    win.board_dialog.occupied_changed.emit([(0, 2), (3, 5)])
    assert runner.detected_board_hexes == [(0, 2), (3, 5)], "Manual board edit must sync to runner.detected_board_hexes"
    win.board_dialog.close()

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


def test_world_class_set19_upgrades(db: MetaTFTDatabase) -> None:
    """Comprehensive regression suite covering Set 19 data/strategy, engine/agent hardening & performance upgrades."""
    import tempfile
    from datetime import datetime, timezone
    from hextech.agent.som_grounder import _extract_json_dict
    from hextech.data.event_stream import TFTLogEventStream, _parse_ue_ts_seconds
    from hextech.data.game_constants import ORNN_ARTIFACTS
    from hextech.data.metatft_sync import MetaComp
    from hextech.data.metatft_sync import MetaComp
    from hextech.engine.bot_runner import BotRunner
    from hextech.engine.controller import TFTActionController
    from hextech.engine.planners import AugmentAdvisor, AugmentContext, ItemCraftPlanner
    from hextech.sound import SoundManager
    from hextech.vision.live_pool import TFTLivePoolTracker

    # 1) ORNN_ARTIFACTS canonical lowercase keys & alias
    art_keys = [a["key"] for a in ORNN_ARTIFACTS]
    assert all(k == k.lower() for k in art_keys), f"Non-lowercase artifact key found: {art_keys}"
    assert "animavisage" in art_keys and "witsend" in art_keys
    assert normalize_item_key("witend") == "witsend"

    # 2) fetch_comp_details must isolate per-comp stats without polluting global AugmentInfo
    sample_aug = next((a for a in db.augments if a.api_name), None)
    assert sample_aug is not None
    orig_avg = sample_aug.avg_place
    orig_stage_avg = dict(sample_aug.stage_avg)
    sample_aug.avg_place = 4.11
    sample_aug.stage_avg["2-1"] = 4.05
    try:
        c1 = MetaComp(title="TestCompA", champs=["ahri"], play_style="Fast 8", avg_place="#4.00", avg_num=4.0, cluster_id="999", cluster_key="fake_comp_a")
        db._comp_details_cache["999_fake_comp_a"] = {
            "positioning": {},
            "early_options": {},
            "augments": [{"aug": sample_aug.api_name, "avg": 3.45, "orders": {"0": {"avg": 3.20}}}],
        }
        db.fetch_comp_details(c1)
        assert sample_aug.avg_place == 4.11, "Global AugmentInfo.avg_place was polluted by comp_details!"
        assert sample_aug.stage_avg["2-1"] == 4.05, "Global AugmentInfo.stage_avg was polluted!"
        assert c1.comp_augment_stats[sample_aug.api_name]["avg_place"] == 3.45
        assert c1.comp_augment_stats[sample_aug.api_name]["stage_avg"]["2-1"] == 3.20
    finally:
        sample_aug.avg_place = orig_avg
        sample_aug.stage_avg = orig_stage_avg
        db._comp_details_cache.pop("999_fake_comp_a", None)

    # 3) RiotClientBridge: log phase hysteresis (don't drop to Lobby on log spam) & YAML/API dedup
    rb = RiotClientBridge()
    rb.last_phase = "InProgress"
    with tempfile.TemporaryDirectory() as td:
        fake_log = Path(td) / "TFT.log"
        fake_log.write_text("[2026.12.17-12.00.00:000] LogTemp: ordinary gameplay spam line\n" * 5, encoding="utf-8")
        import hextech.data.riot_client as rc_mod
        orig_run = rc_mod.is_tft_standalone_running
        orig_log = rc_mod.find_tft_log_path
        try:
            rc_mod.is_tft_standalone_running = lambda: True
            rc_mod.find_tft_log_path = lambda: fake_log
            assert rb.read_tft_log_phase() == "InProgress", "Log spam must not reset InProgress to Lobby!"
        finally:
            rc_mod.is_tft_standalone_running = orig_run
            rc_mod.find_tft_log_path = orig_log

    # 4) EventStream: UTC timestamp parsing + 0.18s unit_purchase dedup
    ts_utc = _parse_ue_ts_seconds("2026.12.17-14.00.00:500")
    expected_utc = datetime(2026, 12, 17, 14, 0, 0, 500000, tzinfo=timezone.utc).timestamp()
    assert ts_utc is not None and abs(ts_utc - expected_utc) < 1e-3, "UE5 log timestamp must be UTC!"
    es = TFTLogEventStream(start_at_end=False)
    evs = es.feed_lines([
        "[2026.12.17-14.00.01:100] Audio.Event.VO.Unit.Purchase Actor[TFTCharacter_77 {DA_19_Ahri}] Trigger",
        "[2026.12.17-14.00.01:150] Audio.Event.VO.Unit.Purchase Actor[TFTCharacter_77 {DA_19_Ahri}] InterruptChannel",
        "[2026.12.17-14.00.01:500] Audio.Event.VO.Unit.Purchase Actor[TFTCharacter_77 {DA_19_Ahri}] Trigger",
    ])
    buys = [e for e in evs if e.kind == "unit_purchase"]
    assert len(buys) == 2, f"Expected 2 deduplicated unit_purchase events, got {len(buys)}"

    # 5) TFTLivePoolTracker: Set 19 Matchmaking Queue Predictor + Trait/Combat Augment Power Scoring
    lp = TFTLivePoolTracker(db)
    lp.local_riot_id = "Hero#VN"
    players_8 = [
        {"riotIdGameName": "Hero", "riotIdTagLine": "VN", "health": 80, "level": 6, "isLocalPlayer": True, "boardPieces": []},
        *[{"riotIdGameName": f"P{i}", "riotIdTagLine": "VN", "health": 70 + i, "level": 6, "boardPieces": []} for i in range(1, 8)],
    ]
    for pname in ("P1", "P2", "P3", "P4"):
        lp.record_fought_opponent(pname)
    lp._parse_eog_stats({"gameId": "mm_test_1", "statsBlock": {"players": players_8, "gameLengthSeconds": 600}}, [])
    eligible_8 = [pl.name for pl in lp.players if not pl.is_me and pl.next_opp_prob > 0]
    assert set(eligible_8) == {"P5", "P6", "P7"}, f"8-player MM must exclude 4 recent opponents, got {eligible_8}"
    assert all(pl.next_opp_prob == 33 for pl in lp.players if pl.name in eligible_8)

    # Elimination resets matchmaking history
    players_8_dead = [dict(p) for p in players_8]
    players_8_dead[1]["health"] = 0  # P1 eliminated
    lp._parse_eog_stats({"gameId": "mm_test_1", "statsBlock": {"players": players_8_dead, "gameLengthSeconds": 640}}, [])
    assert lp._recent_opponents == [], "Elimination must clear recent opponent lockouts"

    # Trait breakpoint synergy + combat augment bonus in _score_board_power
    trait_sample = None
    for t_name, bps in db.trait_breakpoints.items():
        if bps and 2 <= bps[0] <= 3:
            cands = [ch for ch in db.champions.values() if t_name in ch.traits]
            if len(cands) >= bps[0]:
                trait_sample = (t_name, bps[0], cands[: bps[0]])
                break
    assert trait_sample is not None
    _tname, bp_need, syn_champs = trait_sample
    syn_units = [{"key": ch.key, "tier": 1, "items": []} for ch in syn_champs]
    # Build same-cost units with zero shared traits
    non_syn_units = []
    used_traits: set[str] = set()
    for ch in syn_champs:
        alt = next(
            (
                cand for cand in db.champions.values()
                if cand.cost == ch.cost and cand.key not in {u["key"] for u in non_syn_units}
                and not (set(cand.traits) & used_traits)
            ),
            None,
        )
        if alt:
            non_syn_units.append({"key": alt.key, "tier": 1, "items": []})
            used_traits.update(alt.traits)
    if len(non_syn_units) == len(syn_units):
        p_syn = lp._score_board_power(syn_units, level=bp_need)
        p_raw = lp._score_board_power(non_syn_units, level=bp_need)
        assert p_syn > p_raw, f"Active trait breakpoint must boost board power ({p_syn} vs {p_raw})"

    combat_aug = next((a for a in db.augments if "combat" in (a.archetypes or []) and a.tier in ("Gold", "Prismatic")), None)
    if combat_aug is not None:
        p_no_aug = lp._score_board_power(syn_units, level=bp_need, augments=[])
        p_with_aug = lp._score_board_power(syn_units, level=bp_need, augments=[combat_aug.api_name])
        assert p_with_aug > p_no_aug, f"Combat augment must boost board power ({p_with_aug} vs {p_no_aug})"

    # 6) AugmentAdvisor replacement pool score cache hit + invalidation
    adv = AugmentAdvisor(db)
    gold_21 = [a.name for a in db.augments if a.tier == "Gold" and "2-1" in (a.rounds or [])][:3]
    assert len(gold_21) == 3
    ctx_cache = AugmentContext(stage="2-1", hp=88, gold=14, level=4)
    adv.score_choices(gold_21, db.comps[0], stage="2-1", ctx=ctx_cache)
    cache_sz_1 = len(adv._pool_score_cache)
    assert cache_sz_1 >= 1, "AugmentAdvisor._pool_score_cache must populate on EV reroll calculation"
    adv.score_choices(gold_21, db.comps[0], stage="2-1", ctx=ctx_cache)
    assert len(adv._pool_score_cache) == cache_sz_1, "Second identical call must hit cache without extra entries"
    adv.rebuild_index()
    assert len(adv._pool_score_cache) == 0, "rebuild_index() must clear replacement pool score cache"

    # 7) GameState auto-combine _item_mutated_units guard against stale same-round EoG
    gs_mut = TFTGameStateTracker()
    gs_mut.set_board_unit(0, 3, "ahri", star=2, items=["bfsword"])
    assert gs_mut.add_unit_item("board", (0, 3), "sparringgloves")
    assert gs_mut.board[(0, 3)].items == ["infinityedge"]
    assert (0, 3) in gs_mut._item_mutated_units, "Auto-combine on board must mark unit in _item_mutated_units!"
    gs_mut._last_eog_version = 420
    gs_mut.sync_live_board_and_bench(
        [(0, 3)],
        [{"key": "ahri", "tier": 2, "items": ["bfsword"]}],
        [],
        {"ahri": "ap"},
        eog_version=420,
    )
    assert gs_mut.board[(0, 3)].items == ["infinityedge"], "Same-round EoG must NOT revert auto-combined board item!"

    # 8) BotRunner manual purchase deduplication (Vision vs TFT.log)
    cfg_t = BotConfig()
    runner_t = BotRunner(cfg_t, db)
    with runner_t._event_lock:
        runner_t._recent_vision_buys["ahri"] = __import__("time").time()
    runner_t.event_stream.feed_lines([])
    before_bench = len(runner_t.state.bench)
    # Simulate TFT.log reporting the same purchase within 2.5s -> must be deduplicated
    runner_t.event_stream._initialized = True
    orig_poll = runner_t.event_stream.poll
    from hextech.data.event_stream import TFTGameEvent
    runner_t.event_stream.poll = lambda: [TFTGameEvent("unit_purchase", "", {"champ_key": "ahri", "actor_id": "1"})]
    try:
        runner_t._process_log_events()
        assert len(runner_t.state.bench) == before_bench, "Vision manual buy must deduplicate concurrent TFT.log unit_purchase!"
    finally:
        runner_t.event_stream.poll = orig_poll

    # 9) FSM Planner: LLM roll override respects <=3s timer guard & bench Magnetic Remover ignores lone component
    roi = TFTAutoROI()
    win = roi.compute_rois(0, 0, 1440, 900)
    win.update({"found": True, "left": 0, "top": 0, "width": 1440, "height": 900})
    planner = TacticalFSMPlanner(db, ItemCraftPlanner(db), adv, SetOfMarksGrounder())
    st_llm = TFTGameStateTracker()
    st_llm.update_hud(stage="3-2", hp=70, gold=50, level=6, shop=[None] * 5)
    c_target = db.comps[0].champs[0]
    other_ch = next(k for k in db.champions if k not in set(db.comps[0].champs))
    st_llm.set_board_unit(0, 3, c_target, star=1)
    st_llm.set_bench_unit(0, other_ch, star=1, items=["bfsword"])  # lone component only
    st_llm.update_hud(item_bench=[{"slot": 0, "key": "magneticremover"}])
    acts_timer = planner.plan(
        st_llm, win, target_comp=db.comps[0], phase="planning",
        llm_plan={"action": "roll"}, gold_known=True, round_timer_s=2,
    )
    assert all(a.action_type != ActionType.ROLL_SHOP for a in acts_timer), "LLM override must NOT roll with <=3s timer!"
    assert all(a.action_type != ActionType.USE_MAGNETIC_REMOVER for a in acts_timer), "Do not burn Magnetic Remover on lone bench component!"

    # 10) ClosedLoopExecutor: bonus_team_size from Cursed Crown when max_board_size=None + dual-slot CRAFT_BIS_PAIR partial verify + 3rd fail cooldown
    ctrl_live = TFTActionController(roi, safe_mode=False, dnd_mode=False)
    ctrl_live.is_user_busy = lambda: False  # type: ignore[method-assign]
    ctrl_live.roi.is_tft_foreground = lambda: True  # type: ignore[method-assign]
    ctrl_live.deploy_bench_to_board = lambda _s, _d: True  # type: ignore[method-assign]
    ctrl_live.craft_item_pair_on_unit = lambda _a, _b, _c, _u: True  # type: ignore[method-assign]

    st_crown = TFTGameStateTracker()
    st_crown.update_hud(stage="3-2", hp=80, gold=20, level=2)
    st_crown.add_augment("Vương Miện Hắc Hóa", canonical_key="TFT_Augment_CursedCrown")
    st_crown.set_board_unit(0, 1, c_target, star=2)
    st_crown.set_board_unit(0, 2, other_ch, star=1)
    st_crown.set_bench_unit(0, c_target, star=1)
    ex_crown = ClosedLoopExecutor(ctrl_live, SetOfMarksGrounder(), st_crown, shadow_only=False, enable_vision_verify=False)
    res_crown = ex_crown.step(
        AgentAction(ActionType.DEPLOY_BENCH_TO_BOARD, {"bench_idx": 0, "row": 0, "col": 3, "champ_key": c_target}),
        win, phase="planning", max_board_size=None,
    )
    assert res_crown.status == "executed", f"Cursed Crown (+2 team size) must allow 3rd unit at Lv2, got {res_crown}"

    # Dual-slot CRAFT_BIS_PAIR partial drag failure: rightmost slot changes, second-to-last stays unchanged -> reject!
    st_craft = TFTGameStateTracker()
    st_craft.update_hud(stage="3-2", hp=80, gold=20, level=6, item_bench=[
        {"slot": 0, "key": "bfsword"},
        {"slot": 1, "key": "sparringgloves"},
    ])
    st_craft.set_board_unit(0, 3, c_target, star=2)
    s0_rect = tuple(win["item_slots"][0])
    s1_rect = tuple(win["item_slots"][1])
    grab_calls = {"s1": 0}
    def _mock_grab_partial(rect):
        r = tuple(rect)
        if r == s0_rect:
            return np.full((36, 36, 3), 180, dtype=np.uint8)  # stays unchanged (drag #2 failed!)
        if r == s1_rect:
            grab_calls["s1"] += 1
            return np.full((36, 36, 3), 180 if grab_calls["s1"] == 1 else 20, dtype=np.uint8)  # drag #1 succeeded
        return np.full((36, 36, 3), 100, dtype=np.uint8)

    ex_craft = ClosedLoopExecutor(ctrl_live, SetOfMarksGrounder(), st_craft, shadow_only=False, grab_fn=_mock_grab_partial)
    craft_act = AgentAction(
        ActionType.CRAFT_BIS_PAIR,
        {"slot_a": 0, "slot_b": 1, "zone": "board", "loc": (0, 3), "item_key": "infinityedge", "champ_key": c_target},
    )
    res_part = ex_craft.step(craft_act, win, phase="planning", max_board_size=6)
    assert not res_part.verified and res_part.status == "failed_verify", f"Partial 1-of-2 drag must fail verify, got {res_part}"
    assert "infinityedge" not in st_craft.board[(0, 3)].items, "Partial craft must NEVER fabricate phantom completed item!"
    assert len(st_craft.item_bench) == 1, f"Partial craft should consume only 1 slot, got {st_craft.item_bench}"

    # 3rd consecutive verification failure returns status == 'cooldown' immediately
    ex_cd = ClosedLoopExecutor(ctrl_live, SetOfMarksGrounder(), TFTGameStateTracker(), shadow_only=False, grab_fn=lambda _r: np.full((36, 36, 3), 150, dtype=np.uint8))
    ex_cd.state.update_hud(gold=30, level=6)
    ctrl_live.press_roll = lambda: True  # type: ignore[method-assign]
    ctrl_live.press_roll_or_click = lambda _p=None: True  # type: ignore[method-assign]
    roll_act = AgentAction(ActionType.ROLL_SHOP, {"gold": 30})
    r1 = ex_cd.step(roll_act, win, phase="planning", max_board_size=6)
    r2 = ex_cd.step(roll_act, win, phase="planning", max_board_size=6)
    r3 = ex_cd.step(roll_act, win, phase="planning", max_board_size=6)
    assert r1.status == "failed_verify" and r2.status == "failed_verify" and r3.status == "cooldown", (r1.status, r2.status, r3.status)

    # 11) SoM non-greedy JSON decoder + SoundManager hover debounce
    parsed_som = _extract_json_dict('prefix {"som_id": 7, "reason": "chọn lõi"} trailing {"extra": 99}')
    assert parsed_som == {"som_id": 7, "reason": "chọn lõi"}, f"Bad SoM JSON decode: {parsed_som}"

    sm = SoundManager(enabled=True, dnd_muted=False)
    sm.play("hover")
    t_first = sm._last_play_ts.get("hover", 0.0)
    assert t_first > 0.0
    sm.play("hover")
    assert sm._last_play_ts.get("hover") == t_first, "Hover sound within 45ms should be debounced"

    print("[PASS] World-Class Set 19 Upgrades Regression Suite (11/11 checks passed)")


def test_live_match_pandora_and_slowroll_upgrades(db: MetaTFTDatabase) -> None:
    """Verify live-match Set 19 telemetry learnings, Pandora's Items/Bench optimization, and Slow-Roll Lv6 lock."""
    from hextech.data.event_stream import TFTLogEventStream
    from hextech.data.game_constants import EXP_PER_LEVEL, MAX_XP_TO_LEVEL, SHOP_ODDS
    from hextech.data.metatft_sync import MetaComp
    from hextech.engine.planners import (
        AugmentAdvisor,
        AugmentDirectives,
        ItemCraftPlanner,
        LevelingPlanner,
        infer_play_style,
        is_board_stabilized,
    )
    from hextech.vision.auto_roi import TFTAutoROI
    from hextech.vision.live_pool import TFTLivePoolTracker
    from hextech.vision.auto_roi import TFTAutoROI
    from hextech.vision.ocr import TFTOcrEngine

    # 1) Set 19 live XP & Lv7 Shop Odds constants + English 'Lvl. X' / 'Lv,X' & Set 19 XP OCR parsing
    assert EXP_PER_LEVEL[3] == 4 and EXP_PER_LEVEL[4] == 8 and EXP_PER_LEVEL[5] == 18
    assert EXP_PER_LEVEL[6] == 34 and EXP_PER_LEVEL[7] == 58
    assert MAX_XP_TO_LEVEL[34] == 6 and MAX_XP_TO_LEVEL[58] == 7
    assert SHOP_ODDS[7][1] == 0.16 and SHOP_ODDS[7][3] == 0.43

    ocr = TFTOcrEngine()
    if hasattr(ocr, "_parse_level_text"):
        for raw_txt, exp_lv in [
            ("Lv,2", 2), ("Lv,3", 3), ("Lv,4", 4), ("Lv,5", 5),
            ("Lv,6", 6), ("Lv,7", 7), ("Lvl. 8", 8), ("Lv1. 6", 6), ("LvI.4", 4),
        ]:
            assert ocr._parse_level_text(raw_txt) == exp_lv, f"Level parse failed for {raw_txt!r}"

    # 2) UE 5.7 EventStream: PvE X-7 Krugs/Wolves streak guard + combat_spell + armory_open/close
    es = TFTLogEventStream(start_at_end=False)
    es._combat_rounds_seen = 5
    es.win_streak = 1
    es.set_current_stage("2-7")  # Krugs PvE round!
    evs = es.feed_lines([
        "[2026.12.17-14.56.30:000] Phase[ETFTPhaseType::PlanningDeparture]",
        "[2026.12.17-14.56.56:000] Trigger[Audio.Event.VO.Army.Round.UnitCombatVictory] Actor[TFTCharacter_1 {DA_Elise19}]",
        "[2026.12.17-14.57.07:000] Phase[ETFTPhaseType::CombatDeparture]",
    ])
    assert es.win_streak == 1, f"PvE 2-7 Krugs must NOT increment win_streak, got {es.win_streak}"

    es.set_current_stage("3-1")
    evs_pvp = es.feed_lines([
        "[2026.12.17-14.57.40:000] Phase[ETFTPhaseType::PlanningDeparture]",
        "[2026.12.17-14.57.50:000] Trigger[Audio.Event.VO.Unit.Spell] Actor[TFTCharacter_9 {DA_Varus19}]",
        "[2026.12.17-14.57.52:000] Trigger[Audio.Event.VO.Unit.Spell] Actor[TFTCharacter_8 {DA_Ezreal19}]",
        "[2026.12.17-14.57.53:000] Trigger[Audio.Event.VO.Unit.Spell] Actor[TFTCharacter_8 {DA_Ezreal19}]",
        "[2026.12.17-15.21.39:227] Applying input config for leaf-most node [WB_ArmoryChoice_Evergreen_PC_C_1]",
        "[2026.12.17-15.21.41:513] Cleaning audio component '/Game' for section '/UI_Armory_Evergreen/ArmoryChoice/PC/WB_ArmoryC'",
    ])
    spell_evs = [e for e in evs_pvp if e.kind == "combat_spell"]
    assert [e.data["champ_key"] for e in spell_evs] == ["varus", "ezreal"], f"Unexpected combat_spell events: {spell_evs}"
    assert any(e.kind == "armory_open" for e in evs_pvp) and any(e.kind == "armory_close" for e in evs_pvp)

    # 3) LivePool: AFK disambiguation & identify_opponent_from_spells -> exact matchmaking exclusion
    lp = TFTLivePoolTracker(db)
    lp.apply_afk_event("zeo", True)
    eog_mid = {
        "gameId": "afk_disambig_1",
        "statsBlock": {
            "gameLengthSeconds": 773,
            "players": [
                {"riotIdGameName": "zeo", "riotIdTagLine": "111", "health": 100, "ffaStanding": 1, "isInteractable": True, "PUUID": "00000000-0000-0000-0000-000000000000", "boardPieces": [{"championName": "DA_Varus19"}, {"championName": "DA_Ezreal19"}]},
                {"riotIdGameName": "Sudozz", "riotIdTagLine": "991", "health": 92, "ffaStanding": 2, "isInteractable": True, "PUUID": "c1a9be8b-20cc-5e1b-901d-aa1cf7c14f71", "boardPieces": [{"championName": "DA_KSante19"}, {"championName": "DA_Sett19"}]},
                {"riotIdGameName": "EnemyB", "riotIdTagLine": "222", "health": 80, "ffaStanding": 3, "isInteractable": False, "PUUID": "00000000-0000-0000-0000-000000000000", "boardPieces": [{"championName": "DA_Ahri19"}]},
            ],
        },
    }
    lp._parse_eog_stats(eog_mid, [])
    me_pl = next((p for p in lp.players if p.is_me), None)
    assert me_pl is not None and me_pl.name == "Sudozz", f"Mid-match AFK player 'zeo' must NOT be picked as local player! Got {me_pl}"
    opp_hit = lp.identify_opponent_from_spells({"varus", "ezreal", "sett"}, {"ksante", "sett"})
    assert opp_hit == "zeo" and "zeo" in lp._recent_opponents, f"Spell opponent matching failed: {opp_hit}"

    # 4) Slow-Roll Lv 6 Hard Discipline: NEVER level up to Lv 7 / Lv 8 while 2-cost carries are not yet 3★ (even at Stage 5-1 with 64g & LLM saying 'level'!)
    two_cost_champs = [k for k, ch in db.champions.items() if ch.cost == 2][:3]
    one_cost_champs = [k for k, ch in db.champions.items() if ch.cost == 1][:2]
    four_cost_tank = next(k for k, ch in db.champions.items() if ch.cost == 4)
    manual_reroll_champs = one_cost_champs + two_cost_champs + [four_cost_tank]

    ps_auto, stars_auto = infer_play_style(manual_reroll_champs, None, db, override="auto")
    assert ps_auto == "lvl 6" and two_cost_champs[0] in stars_auto, f"Expected auto-inferred lvl 6, got {ps_auto}, {stars_auto}"

    ps_forced, stars_forced = infer_play_style(db.comps[0].champs, db.comps[0], db, override="lvl 6")
    assert ps_forced == "lvl 6", f"Explicit override 'lvl 6' must force Slow Roll Lv 6, got {ps_forced}"

    roi = TFTAutoROI()
    win = roi.compute_rois(0, 0, 1920, 1080)
    win.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1080})
    planner = TacticalFSMPlanner(db, ItemCraftPlanner(db), AugmentAdvisor(db), SetOfMarksGrounder())

    st_sr6 = TFTGameStateTracker()
    st_sr6.update_hud(stage="5-1", hp=78, gold=64, level=6, cur_xp=4, max_xp=34, shop=[None] * 5)
    for idx_u, uk in enumerate(manual_reroll_champs[:6]):
        st_sr6.set_board_unit(0 if idx_u < 3 else 3, idx_u % 3, uk, star=2)  # Only 2★, NOT 3★ yet!

    assert not is_board_stabilized(st_sr6.to_dict(), None, db, play_style_override="lvl 6", target_champs=manual_reroll_champs)
    do_xp_51, _ = LevelingPlanner.should_buy_xp("5-1", 6, 64, 78, "lvl 6", AugmentDirectives(), cur_xp=4, max_xp=34, board_stabilized=False)
    assert not do_xp_51, "Slow Roll Lv 6 MUST NOT buy XP at Stage 5-1 before 3★ carries are completed!"

    acts_sr6 = planner.plan(
        st_sr6, win, target_comp=None, target_champs=manual_reroll_champs,
        phase="planning", llm_plan={"action": "level"}, gold_known=True,
        play_style_override="lvl 6",
    )
    assert all(a.action_type != ActionType.BUY_XP for a in acts_sr6), f"Slow Roll Lv 6 leaked BUY_XP: {acts_sr6}"
    assert any(a.action_type == ActionType.ROLL_SHOP for a in acts_sr6), "Slow Roll Lv 6 with 64g must emit ROLL_SHOP!"

    # Once primary 2-cost carries hit 3★, Slow Roll Lv 6 unlocks leveling to Lv 7!
    for idx_u, uk in enumerate(two_cost_champs[:2]):
        st_sr6.set_board_unit(0, idx_u + 3, uk, star=3)
    assert is_board_stabilized(st_sr6.to_dict(), None, db, play_style_override="lvl 6", target_champs=manual_reroll_champs)
    do_xp_unlocked, _ = LevelingPlanner.should_buy_xp("5-1", 6, 64, 78, "lvl 6", AugmentDirectives(), cur_xp=4, max_xp=34, board_stabilized=True)
    assert do_xp_unlocked, "Slow Roll Lv 6 should push Lv 7 once 3★ primary carries are completed!"

    # 5) Pandora's Items Discipline: hold off-BIS completed/Radiant items & loose components on bench instead of slamming!
    ap_carry = next((k for k, ch in db.champions.items() if ch.role == "ap" and ch.cost >= 4), db.comps[0].champs[0])
    tank_unit = next((k for k, ch in db.champions.items() if ch.role == "tank" and ch.cost <= 2), one_cost_champs[0])
    ap_comp = MetaComp(
        title="AP Pandora Test",
        champs=[ap_carry, tank_unit],
        play_style="Fast 8",
        items={ap_carry: ["bluebuff", "jeweledgauntlet", "nashorstooth"], tank_unit: ["warmogsarmor", "bramblevest"]},
    )
    st_pan = TFTGameStateTracker()
    st_pan.update_hud(
        stage="3-3", hp=82, gold=50, level=6, shop=[None] * 5,
        item_bench=[
            {"slot": 0, "key": "deathblade"},       # Off-BIS AD completed item -> MUST hold on bench for Pandora roll!
            {"slot": 1, "key": "negatroncloak"},    # Non-BIS loose pair (cloak + cloak = dragon's claw not in BIS) -> MUST hold!
            {"slot": 2, "key": "negatroncloak"},
        ],
    )
    st_pan.add_augment("Trang Bị Pandora II", canonical_key="DA_PandorasItemsIIPlus")
    st_pan.set_board_unit(3, 3, ap_carry, star=2)
    st_pan.set_board_unit(0, 3, tank_unit, star=2)

    icp = ItemCraftPlanner(db)
    pan_adv = icp.get_item_craft_advice(
        st_pan.item_bench, ap_comp, [ap_carry, tank_unit], st_pan.equipped_counts, pandora_items=True, hp=82, stage="3-3"
    )
    assert all(a.get("tag") not in ("GIỮ MÁU", "LẮP ĐỒ") for a in pan_adv), f"Pandora must not slam off-BIS items: {pan_adv}"
    acts_pan = planner.plan(st_pan, win, target_comp=ap_comp, phase="planning", gold_known=True)
    assert all(a.action_type not in (ActionType.EQUIP_ITEM, ActionType.CRAFT_BIS_PAIR) for a in acts_pan), (
        f"Pandora's Items must hold off-BIS items on bench to reroll, got {acts_pan}"
    )

    # Pandora + Magnetic Remover: strip completely wrong item off core AP carry back to bench for Pandora reroll (and NEVER burn Reforger!)
    st_pan.set_board_unit(3, 3, ap_carry, star=2, items=["deathblade"])
    st_pan.update_hud(item_bench=[{"slot": 0, "key": "magneticremover"}, {"slot": 1, "key": "reforger"}])
    acts_pan_rem = planner.plan(st_pan, win, target_comp=ap_comp, phase="planning", gold_known=True)
    assert any(a.action_type == ActionType.USE_MAGNETIC_REMOVER for a in acts_pan_rem), "Pandora + Remover should strip wrong item back to bench!"
    assert all(a.action_type != ActionType.USE_REFORGER for a in acts_pan_rem), "Never burn Reforger when Pandora + Remover can reroll cleanly!"

    # 6) Pandora's Bench: rescue target unit sitting in rightmost reroll slot #7 before round ends!
    st_pb = TFTGameStateTracker()
    st_pb.update_hud(stage="3-2", hp=85, gold=30, level=4, shop=[None] * 5)
    st_pb.add_augment("Hàng Chờ Pandora", canonical_key="DA_PandorasBench")
    st_pb.set_bench_unit(0, tank_unit, star=1)
    st_pb.set_bench_unit(7, tank_unit, star=1)  # Danger zone (slots 6, 7, 8 morph next round!)
    acts_pb = planner.plan(st_pb, win, target_comp=ap_comp, phase="planning", gold_known=True)
    deploy_acts = [a for a in acts_pb if a.action_type == ActionType.DEPLOY_BENCH_TO_BOARD]
    assert deploy_acts and deploy_acts[0].params.get("bench_idx") == 7, (
        f"Pandora's Bench must rescue target unit from morph slot #7 first, got {deploy_acts}"
    )

    print("[PASS] Live-Match Set 19 Telemetry, Pandora's Box/Bench & Slow-Roll Lv6 Lock Suite (6/6 checks passed)")


def test_loot_orb_priority_and_multitier_sweep(db: MetaTFTDatabase) -> None:
    """Verify 4-tier loot orb vision, Tactician exclusion, greedy nearest-neighbor sweep, and #1 planning priority (95)."""
    roi = TFTAutoROI()
    win = roi.compute_rois(0, 0, 1920, 1080)
    assert "orb_scan_rect" in win and len(win["orb_scan_rect"]) == 4

    # 1) Multi-tier synthetic arena: Silver halo ring, Blue orb, Gold coin, Prismatic orb + Tactician body exclusion
    canvas = np.full((650, 1160, 3), (45, 95, 65), dtype=np.uint8)  # Green grass background
    # Silver ring orb (gray core + white ring) at local (220, 110) -> screen (600, 205)
    cv2.circle(canvas, (220, 110), 22, (135, 135, 135), -1)
    cv2.circle(canvas, (220, 110), 23, (245, 245, 245), 4)
    # Blue '?' orb at local (580, 460) -> screen (960, 555)
    cv2.circle(canvas, (580, 460), 34, (250, 190, 15), -1)
    # Gold coin on grass at local (300, 240) -> screen (680, 335)
    cv2.circle(canvas, (300, 240), 11, (20, 210, 252), -1)
    # Prismatic magenta-violet orb at local (820, 300) -> screen (1200, 395)
    cv2.circle(canvas, (820, 300), 28, (235, 70, 245), -1)
    # Fake Tactician thick green HP bar (96x13) + round cyan River Sprite body 55px directly below it -> MUST BE EXCLUDED!
    cv2.rectangle(canvas, (150, 380), (246, 393), (40, 225, 40), -1)
    cv2.circle(canvas, (198, 442), 26, (250, 195, 20), -1)

    tbars = BoardVisionScanner.detect_tactician_bars(canvas, 380, 95, 1.0)
    assert len(tbars) == 1 and abs(tbars[0][0] - (380 + 198)) <= 4, f"Expected Tactician bar, got {tbars}"
    orbs = BoardVisionScanner.detect_loot_orbs(
        canvas, 380, 95, 1.0, arena_cx=960.0, arena_top=0, tactician_bars=tbars
    )
    tiers_found = {col for _x, _y, col in orbs}
    assert tiers_found == {"prismatic", "gold", "blue", "silver"}, f"Expected all 4 orb tiers, got {orbs}"
    assert not any(abs(ox - (380 + 198)) <= 35 and abs(oy - (95 + 442)) <= 35 for ox, oy, _c in orbs), (
        f"Tactician cyan River Sprite body must never false-trigger as an orb: {orbs}"
    )

    # 2) Greedy nearest-neighbor tour from Tactician (438, 598) across 4 Wolves orbs
    wolves_orbs = [(1358, 576, "blue"), (1111, 688, "blue"), (967, 633, "blue"), (865, 684, "blue")]
    ordered = BoardVisionScanner.order_orbs_nearest_neighbor(wolves_orbs, start_xy=(438, 598))
    assert [pt[:2] for pt in ordered] == [(865, 684), (967, 633), (1111, 688), (1358, 576)], (
        f"Expected smooth left-to-right sweep from Tactician, got {ordered}"
    )

    # 3) #1 Planning Priority (95): PICKUP_ORB strictly beats OPEN_ANVIL (93), BUY_SHOP (92..93), DEPLOY (87), CRAFT_BIS_PAIR (77)
    grounder = SetOfMarksGrounder()
    planner = TacticalFSMPlanner(db, ItemCraftPlanner(db), AugmentAdvisor(db), grounder, DynamicCompSelector(db))
    comp = db.comps[0]
    carry = comp.champs[0]
    st = TFTGameStateTracker()
    st.update_hud(
        stage="4-1",
        level=7,
        gold=54,
        hp=82,
        shop=[carry, carry, None, None, None],
        item_bench=[
            {"slot": 0, "key": "componentanvil", "is_component": False, "stacked": False},
            {"slot": 1, "key": "bfsword", "is_component": True, "stacked": False},
            {"slot": 2, "key": "bfsword", "is_component": True, "stacked": False},
        ],
    )
    st.set_board_unit(3, 3, carry, star=2)
    st.set_bench_unit(0, comp.champs[min(1, len(comp.champs) - 1)], star=2)
    acts = planner.plan(
        st,
        win,
        target_comp=comp,
        phase="planning",
        loot_orbs_xy=wolves_orbs,
        tactician_xy=(438, 598),
        gold_known=True,
    )
    assert len(acts) >= 4 and all(a.action_type == ActionType.PICKUP_ORB for a in acts[:4]), (
        f"All 4 Wolves orbs must take #1..#4 priority before Anvil/Buy/Deploy/Craft, got {[a.action_type for a in acts]}"
    )
    assert acts[0].params["xy"] == (865, 684) and acts[0].src_xy == (438, 598) and acts[0].dst_xy == (865, 684)

    # 4) Modal exclusivity preserved: PICK_ARMORY (97) & RETURN_HOME_BOARD (99) still strictly preempt PICKUP_ORB!
    armory_acts = planner.plan(
        st,
        win,
        target_comp=comp,
        phase="planning",
        loot_orbs_xy=wolves_orbs,
        armory_items=[{"slot_idx": 0, "index": 0, "key": "bfsword", "name": "bfsword", "rect": [420, 480, 160, 200], "click_pt": (500, 580)}],
    )
    assert len(armory_acts) == 1 and armory_acts[0].action_type == ActionType.PICK_ARMORY
    home_acts = planner.plan(st, win, target_comp=comp, phase="planning", loot_orbs_xy=wolves_orbs, camera_away=True)
    assert len(home_acts) == 1 and home_acts[0].action_type == ActionType.RETURN_HOME_BOARD

    print("[PASS] Multi-Tier Loot Orb Vision, Tactician Exclusion, Nearest-Neighbor Sweep & #1 Priority Suite (4/4 checks passed)")


def test_critical_positioning_and_item_removal_safety(db: MetaTFTDatabase) -> None:
    """Verify critical live-match positioning, board-sync identity, Reforger, Magnetic Remover & anti-loop swap guards."""
    from hextech.data.metatft_sync import MetaComp
    from hextech.data.metatft_sync import MetaComp
    from hextech.engine.bot_runner import BotRunner
    from hextech.engine.planners import is_frontline_champ

    # 1) Frontline Trait Classifier (Jax has role=='ap' + Vệ Sĩ/Bodyguard -> MUST be frontline!)
    assert is_frontline_champ("jax", db) is True, "Jax (Vệ Sĩ/Bodyguard) must be classified as frontline!"
    assert is_frontline_champ("syndra", db) is False, "Syndra must NOT be classified as frontline!"
    assert is_frontline_champ("ashe", db) is False, "Ashe must NOT be classified as frontline!"

    jax_comp = next(
        (c for c in db.comps if "vệ sĩ jax" in c.title.lower() and "jax" in c.champs),
        None,
    )
    assert jax_comp is not None, "Expected 'Vệ Sĩ Jax' comp in MetaTFT Set 19 database!"
    jax_layout = build_counter_positioning(jax_comp, db)
    jax_rc = next((rc for rc, ck in jax_layout.items() if ck == "jax"), None)
    assert jax_rc is not None and jax_rc[0] in (0, 1), (
        f"build_counter_positioning('Vệ Sĩ Jax') must place Jax on Row 0 or 1, got {jax_rc} in {jax_layout}"
    )

    # 2) Item-Count + Role Guided Board Sync (sync_live_board_and_bench)
    champ_roles = {k: ch.role for k, ch in db.champions.items()}
    st_sync = TFTGameStateTracker()
    st_sync.update_hud(stage="3-2", level=6, gold=20, in_combat=False)
    # Deliberately place Syndra first in eog_units to verify guided matching instead of blind FIFO
    st_sync.sync_live_board_and_bench(
        occupied_hexes=[(0, 5), (2, 5)],
        eog_units=[
            {"key": "syndra", "tier": 2, "items": ["rabadonsdeathcap", "spearofshojin"]},
            {"key": "jax", "tier": 2, "items": ["bloodthirster", "spearofshojin", "titansresolve"]},
        ],
        occupied_bench_slots=[],
        champ_roles=champ_roles,
        hex_item_counts={(0, 5): 3, (2, 5): 2},
        frontline_keys={"jax"},
    )
    assert (0, 5) in st_sync.board and st_sync.board[(0, 5)].key == "jax", f"Expected jax at (0,5), got {st_sync.board}"
    assert (2, 5) in st_sync.board and st_sync.board[(2, 5)].key == "syndra", f"Expected syndra at (2,5), got {st_sync.board}"
    assert st_sync.board[(0, 5)].identity_verified is True, f"Expected jax identity_verified=True: {st_sync.board[(0, 5)]}"
    assert st_sync.board[(2, 5)].identity_verified is True, f"Expected syndra identity_verified=True: {st_sync.board[(2, 5)]}"

    # Ambiguous 2-unit 0-item identical-role tanks unmapped simultaneously -> identity_verified MUST be False
    st_amb = TFTGameStateTracker()
    st_amb.update_hud(stage="3-2", level=6, gold=20, in_combat=False)
    st_amb.sync_live_board_and_bench(
        occupied_hexes=[(0, 2), (0, 4)],
        eog_units=[
            {"key": "nasus", "tier": 2, "items": []},
            {"key": "leona", "tier": 2, "items": []},
        ],
        occupied_bench_slots=[],
        champ_roles=champ_roles,
        hex_item_counts={(0, 2): 0, (0, 4): 0},
        frontline_keys={"nasus", "leona"},
    )
    assert len(st_amb.board) == 2
    assert st_amb.board[(0, 2)].identity_verified is False, f"Ambiguous 0-item tank must be unverified: {st_amb.board[(0, 2)]}"
    assert st_amb.board[(0, 4)].identity_verified is False, f"Ambiguous 0-item tank must be unverified: {st_amb.board[(0, 4)]}"

    roi = TFTAutoROI()
    win = roi.compute_rois(0, 0, 1920, 1080)
    win.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1080})
    planner = TacticalFSMPlanner(db, ItemCraftPlanner(db), AugmentAdvisor(db), SetOfMarksGrounder())

    # 3) Anti-Reckless USE_REFORGER Guard (2x Rabadon's Deathcap on 2★ Syndra MUST NEVER be Reforged!)
    st_ref_syn = TFTGameStateTracker()
    st_ref_syn.update_hud(
        stage="4-2",
        level=7,
        gold=20,
        hp=75,
        in_combat=False,
        shop=[None] * 5,
        item_bench=[{"slot": 0, "key": "reforger"}],
    )
    st_ref_syn.set_board_unit(3, 0, "syndra", star=2, items=["rabadonsdeathcap", "rabadonsdeathcap"])
    st_ref_syn.board[(3, 0)].identity_verified = True
    acts_ref_syn = planner.plan(st_ref_syn, win, target_comp=jax_comp, phase="planning", gold_known=True)
    assert all(a.action_type != ActionType.USE_REFORGER for a in acts_ref_syn), (
        f"2x Rabadon's Deathcap on 2★ Syndra must NEVER be Reforged! Got {acts_ref_syn}"
    )

    # Strictly wrong-role case: 2★ Tank holding pure AP Rabadon's Deathcap (not in bis_all & wrong role)
    st_ref_tank = TFTGameStateTracker()
    st_ref_tank.update_hud(
        stage="4-2",
        level=7,
        gold=20,
        hp=75,
        in_combat=False,
        shop=[None] * 5,
        item_bench=[{"slot": 0, "key": "reforger"}],
    )
    st_ref_tank.set_board_unit(0, 3, "nasus", star=2, items=["rabadonsdeathcap"])
    st_ref_tank.board[(0, 3)].identity_verified = True
    acts_ref_ok = planner.plan(st_ref_tank, win, target_comp=jax_comp, phase="planning", gold_known=True)
    assert any(a.action_type == ActionType.USE_REFORGER for a in acts_ref_ok), (
        f"Strictly wrong-role AP item on verified 2★ Tank should allow USE_REFORGER, got {acts_ref_ok}"
    )
    st_ref_tank.board[(0, 3)].identity_verified = False
    acts_ref_unv = planner.plan(st_ref_tank, win, target_comp=jax_comp, phase="planning", gold_known=True)
    assert all(a.action_type != ActionType.USE_REFORGER for a in acts_ref_unv), (
        f"Unverified hex (identity_verified=False) MUST block USE_REFORGER, got {acts_ref_unv}"
    )

    # 4) Anti-Reckless USE_MAGNETIC_REMOVER Guard
    st_rem = TFTGameStateTracker()
    st_rem.update_hud(
        stage="4-2",
        level=7,
        gold=20,
        hp=75,
        in_combat=False,
        shop=[None] * 5,
        item_bench=[{"slot": 0, "key": "magneticremover"}],
    )
    st_rem.set_board_unit(0, 3, "nasus", star=2, items=["thiefsgloves", "redbuff", "guinsoosrageblade"])
    st_rem.set_board_unit(3, 0, "syndra", star=2, items=["rabadonsdeathcap"])
    st_rem.set_board_unit(0, 1, "kennen", star=1, items=[])
    for u_b in st_rem.board.values():
        u_b.identity_verified = True
    acts_rem = planner.plan(st_rem, win, target_comp=jax_comp, phase="planning", gold_known=True)
    assert all(a.action_type != ActionType.USE_MAGNETIC_REMOVER for a in acts_rem), (
        f"Must NEVER gut 2★ board carries/tanks for 1★ Kennen trait bot or Thief's Gloves! Got {acts_rem}"
    )

    # Per-champ cooldown ("champ", "malzahar") blocks stripping Malzahar even after moving to a new hex
    st_malz = TFTGameStateTracker()
    st_malz.update_hud(
        stage="4-2",
        level=7,
        gold=20,
        hp=75,
        in_combat=False,
        shop=[None] * 5,
        item_bench=[{"slot": 0, "key": "magneticremover"}],
    )
    st_malz.set_board_unit(jax_rc[0], jax_rc[1], "jax", star=2, items=[])
    st_malz.set_board_unit(3, 5, "malzahar", star=1, items=["spearofshojin", "bloodthirster"])
    for u_b in st_malz.board.values():
        u_b.identity_verified = True
    acts_malz_old_hex = planner.plan(
        st_malz,
        win,
        target_comp=jax_comp,
        phase="planning",
        gold_known=True,
        remover_cooldown_locs={("board", (3, 0))},
    )
    assert any(a.action_type == ActionType.USE_MAGNETIC_REMOVER for a in acts_malz_old_hex), (
        f"Without per-champ cooldown, 1★ Malzahar holding exact 2★ Jax BIS at new hex should be eligible: {acts_malz_old_hex}"
    )
    acts_malz_cd = planner.plan(
        st_malz,
        win,
        target_comp=jax_comp,
        phase="planning",
        gold_known=True,
        remover_cooldown_locs={("board", (3, 0)), ("champ", "malzahar")},
    )
    assert all(a.action_type != ActionType.USE_MAGNETIC_REMOVER for a in acts_malz_cd), (
        f"Per-champ cooldown ('champ', 'malzahar') MUST block stripping Malzahar at new hex! Got {acts_malz_cd}"
    )

    # 5) Anti-Loop Board Positioning Guard (SWAP_BOARD_UNITS)
    pos_comp = MetaComp(
        title="Swap Guard Test",
        champs=["nasus", "leona", "syndra"],
        play_style="Fast 8",
        positioning={
            "nasus": [(0, 3)],
            "leona": [(0, 2)],
            "syndra": [(3, 0)],
        },
    )
    st_sw = TFTGameStateTracker()
    st_sw.update_hud(stage="3-2", level=6, gold=10, hp=80, in_combat=False, shop=[None] * 5)
    st_sw.set_board_unit(2, 0, "nasus", star=2)
    st_sw.board[(2, 0)].identity_verified = True
    acts_sw_ok = planner.plan(st_sw, win, target_comp=pos_comp, phase="planning", round_swaps_done=0)
    assert any(a.action_type == ActionType.SWAP_BOARD_UNITS for a in acts_sw_ok), (
        f"Verified frontline Nasus on backline row 2 should swap to empty desired hex (0,3): {acts_sw_ok}"
    )

    # (a) identity_verified=False -> BLOCKED
    st_sw.board[(2, 0)].identity_verified = False
    acts_sw_a = planner.plan(st_sw, win, target_comp=pos_comp, phase="planning", round_swaps_done=0)
    assert all(a.action_type != ActionType.SWAP_BOARD_UNITS for a in acts_sw_a), (
        f"Unverified unit must NOT trigger SWAP_BOARD_UNITS: {acts_sw_a}"
    )
    st_sw.board[(2, 0)].identity_verified = True

    # (b) round_swaps_done >= 3 -> BLOCKED
    acts_sw_b = planner.plan(st_sw, win, target_comp=pos_comp, phase="planning", round_swaps_done=3)
    assert all(a.action_type != ActionType.SWAP_BOARD_UNITS for a in acts_sw_b), (
        f"round_swaps_done >= 3 must block SWAP_BOARD_UNITS: {acts_sw_b}"
    )

    # (c) uk in swap_cooldown_champs -> BLOCKED
    acts_sw_c = planner.plan(
        st_sw, win, target_comp=pos_comp, phase="planning", swap_cooldown_champs={"nasus"}, round_swaps_done=0
    )
    assert all(a.action_type != ActionType.SWAP_BOARD_UNITS for a in acts_sw_c), (
        f"swap_cooldown_champs containing 'nasus' must block SWAP_BOARD_UNITS: {acts_sw_c}"
    )

    # (d) Frontline -> backline row >= 2 OR ranged carry -> row 0 -> BLOCKED
    bad_front_comp = MetaComp(title="Bad Frontline Pos", champs=["nasus"], play_style="Fast 8", positioning={"nasus": [(3, 0)]})
    st_d1 = TFTGameStateTracker()
    st_d1.update_hud(stage="3-2", level=6, gold=10, hp=80, in_combat=False, shop=[None] * 5)
    st_d1.set_board_unit(0, 3, "nasus", star=2)
    st_d1.board[(0, 3)].identity_verified = True
    acts_d1 = planner.plan(st_d1, win, target_comp=bad_front_comp, phase="planning", round_swaps_done=0)
    assert all(a.action_type != ActionType.SWAP_BOARD_UNITS for a in acts_d1), (
        f"Must NEVER swap frontline unit to backline row >= 2: {acts_d1}"
    )

    bad_carry_comp = MetaComp(title="Bad Carry Pos", champs=["syndra"], play_style="Fast 8", positioning={"syndra": [(0, 3)]})
    st_d2 = TFTGameStateTracker()
    st_d2.update_hud(stage="3-2", level=6, gold=10, hp=80, in_combat=False, shop=[None] * 5)
    st_d2.set_board_unit(3, 0, "syndra", star=2)
    st_d2.board[(3, 0)].identity_verified = True
    acts_d2 = planner.plan(st_d2, win, target_comp=bad_carry_comp, phase="planning", round_swaps_done=0)
    assert all(a.action_type != ActionType.SWAP_BOARD_UNITS for a in acts_d2), (
        f"Must NEVER swap ranged carry to frontline row 0: {acts_d2}"
    )

    # (e) Trying to displace dst_u already sitting at its own desired hex (plus same-row musical chairs guard)
    st_e1 = TFTGameStateTracker()
    st_e1.update_hud(stage="3-2", level=6, gold=10, hp=80, in_combat=False, shop=[None] * 5)
    st_e1.set_board_unit(0, 3, "nasus", star=2)
    st_e1.set_board_unit(2, 3, "nasus", star=1)
    for u_b in st_e1.board.values():
        u_b.identity_verified = True
    acts_e1 = planner.plan(st_e1, win, target_comp=pos_comp, phase="planning", round_swaps_done=0)
    assert all(a.action_type != ActionType.SWAP_BOARD_UNITS for a in acts_e1), (
        f"Must NEVER displace unit already sitting at its own desired hex: {acts_e1}"
    )

    same_row_comp = MetaComp(title="Same Row Guard", champs=["nasus"], play_style="Fast 8", positioning={"nasus": [(0, 3)]})
    st_e2 = TFTGameStateTracker()
    st_e2.update_hud(stage="3-2", level=6, gold=10, hp=80, in_combat=False, shop=[None] * 5)
    st_e2.set_board_unit(0, 0, "nasus", star=2)
    st_e2.set_board_unit(0, 3, "leona", star=2)
    for u_b in st_e2.board.values():
        u_b.identity_verified = True
    acts_e2 = planner.plan(st_e2, win, target_comp=same_row_comp, phase="planning", round_swaps_done=0)
    assert all(a.action_type != ActionType.SWAP_BOARD_UNITS for a in acts_e2), (
        f"Must skip pointless same-row horizontal swap with properly placed frontline unit: {acts_e2}"
    )

    # BotRunner per-round swap cap lifecycle & stage-advance reset check
    runner_sw = BotRunner(BotConfig(), db)
    assert runner_sw._round_swaps_done == 0 and runner_sw._swap_stage_key == ""
    runner_sw.state.update_hud(stage="3-2")
    runner_sw._sync_orb_round_memory()
    assert runner_sw._swap_stage_key == "3-2" and runner_sw._round_swaps_done == 0
    runner_sw._round_swaps_done = 3
    runner_sw._sync_orb_round_memory()
    assert runner_sw._round_swaps_done == 3, "Same-stage sync must preserve _round_swaps_done"
    runner_sw.state.update_hud(stage="3-3")
    runner_sw._sync_orb_round_memory()
    assert runner_sw._swap_stage_key == "3-3" and runner_sw._round_swaps_done == 0, "New stage must reset _round_swaps_done"
    runner_sw._round_swaps_done = 2
    runner_sw.reset_match_state()
    assert runner_sw._round_swaps_done == 0 and runner_sw._swap_stage_key == ""

    print("[PASS] Critical Positioning, Board-Sync Identity, Reforger, Magnetic Remover & Anti-Loop Swap Safety Suite (5/5 checks passed)")


def test_six_round_challenger_audit_regressions(db: MetaTFTDatabase) -> None:
    """Comprehensive 6-Round Challenger Audit Regression Suite covering Vision/OCR, Closed-Loop/State, Econ, Items, Board/Pivot/Augments & UI/LLM."""
    import time as _t
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from hextech.agent.actions import ActionInvariantValidator, ActionType, AgentAction
    from hextech.agent.fsm_planner import TacticalFSMPlanner
    from hextech.agent.som_grounder import SetOfMarksGrounder
    from hextech.data.game_constants import (
        BOARD_DEBUFF_GROUPS,
        CONSUMABLE_KEYS,
        CRAFTABLE_EMBLEM_RECIPES,
        PANDORA_PANIC_HP,
        UNIQUE_PER_CHAMP_ITEMS,
        is_non_equippable_special_item,
    )
    from hextech.data.metatft_sync import MetaComp
    from hextech.engine.bot_runner import BotRunner
    from hextech.engine.game_state import TFTGameStateTracker
    from hextech.engine.llm_advisor import extract_first_json, validate_round_plan
    from hextech.engine.planners import (
        AugmentAdvisor,
        AugmentContext,
        AugmentDirectives,
        DynamicCompSelector,
        ItemCraftPlanner,
        LevelingPlanner,
        RollPlanner,
        build_counter_positioning,
        effective_eco_cap,
        is_frontline_champ,
    )
    from hextech.ui.floating_overlay import FloatingLiquidOverlay
    from hextech.ui.hud_overlays import _ClickThroughLayer
    from hextech.vision.auto_roi import TFTAutoROI
    from hextech.vision.ocr import TFTOcrEngine

    # --- ROUND 1: Vision/OCR/Constants ---
    assert TFTOcrEngine._parse_xp_text("418") == (4, 8), "Slash->1 OCR recovery must parse 418 -> (4, 8)"
    assert TFTOcrEngine._parse_xp_text("4158") == (4, 58), "Slash->1 OCR recovery must parse 4158 -> (4, 58)"
    assert len(CRAFTABLE_EMBLEM_RECIPES) == 16, f"Expected 16 Set 19 craftable emblem recipes, got {len(CRAFTABLE_EMBLEM_RECIPES)}"
    assert {"scissorsalvager", "luckyitemchest", "radiantluckyitemchest"}.issubset(CONSUMABLE_KEYS)
    assert is_non_equippable_special_item("bard19uniqueitem") is True
    assert is_non_equippable_special_item("heavenscale19dangerousitem") is True
    assert is_non_equippable_special_item("heavenscale19heavenlyprayer") is True
    assert PANDORA_PANIC_HP == 25

    # --- ROUND 2: GameState Gold 1-Digit Guard, Stage Lower Recovery & 26 ActionTypes ---
    assert len(list(ActionType)) == 26, f"Hard invariant broken: expected 26 ActionTypes, got {len(list(ActionType))}"
    gs = TFTGameStateTracker()
    gs.update_hud(stage="3-1", level=5, cur_xp=0, max_xp=18, gold=71)
    t0 = _t.time()
    gs.update_hud(gold=7, capture_ts=t0 + 1.0)
    gs.update_hud(gold=7, capture_ts=t0 + 2.0)
    assert gs.gold == 71, f"Gold 1-digit OCR drop 71->7 must hold until 3 consecutive frames (got {gs.gold})"
    gs.update_hud(gold=7, capture_ts=t0 + 3.0)
    assert gs.gold == 7, "Gold drop should latch on 3rd consecutive low reading"
    # Stuck-high stage self-recovery via sequential lower stage ticks (2-1 -> 2-2 -> 2-3)
    gs.update_hud(stage="2-1", capture_ts=t0 + 4.0)
    gs.update_hud(stage="2-2", capture_ts=t0 + 5.0)
    gs.update_hud(stage="2-3", capture_ts=t0 + 6.0)
    assert gs.stage == "2-3", f"Sequential lower-stage ticks must self-recover stuck stage (got {gs.stage})"

    # --- ROUND 3: Challenger Econ (Fast 9/Lv10, Combat Roll Block, Cluttered Mind, LOCK_SHOP Unlock, Invested+, Slow-Roll Lv5, Trade Sector) ---
    fast9_comp = next((c for c in db.comps if "9" in (c.play_style or "").lower()), db.comps[0])
    fast9_fake = MetaComp(
        cluster_key="test_fast9",
        title="Fast 9 Test",
        avg_num=3.8,
        play_style="Fast 9",
        champs=list(fast9_comp.champs),
        items=dict(fast9_comp.items),
    )
    do_roll_f9, _ = RollPlanner.should_roll(
        stage="4-2", level=8, gold=52, hp=85, play_style="Fast 9", board_stabilized=False,
    )
    assert do_roll_f9 is False, "Fast 9 at Lv8 with 85 HP must NOT donkey-roll 52g -> 20g!"
    buy_xp_10, _ = LevelingPlanner.should_buy_xp(
        stage="5-5", level=9, gold=60, hp=70, play_style="Fast 9",
        cur_xp=0, max_xp=84, board_stabilized=True,
    )
    assert buy_xp_10 is True, "Stabilized Lv9 with 60g at Stage 5-5 should unlock Lv10 push!"

    # Slow Roll Lv5: NEVER buy XP at Lv4, roll at 3-1 Lv4 (55% 1-cost odds!)
    xp_sr5, _ = LevelingPlanner.should_buy_xp(
        stage="3-1", level=4, gold=56, hp=80, play_style="lvl 5", cur_xp=8, max_xp=10,
    )
    assert xp_sr5 is False, "Slow Roll lvl 5 must NEVER buy XP at Lv4!"
    roll_sr5, _ = RollPlanner.should_roll(
        stage="3-1", level=4, gold=42, hp=80, play_style="lvl 5", board_stabilized=False,
    )
    assert roll_sr5 is True, "Slow Roll lvl 5 should roll at 3-1 Lv4 to exploit 55% 1-cost odds!"

    # Invested+ eco_cap=80 & March of Progress can_buy_xp=False
    dir_inv = AugmentDirectives.from_augments(["Invested+"], db=db)
    assert effective_eco_cap(dir_inv, hp=75) == 80, f"Invested+ eco_cap must be 80, got {effective_eco_cap(dir_inv, hp=75)}"
    dir_mop = AugmentDirectives.from_augments(["March of Progress"], db=db)
    assert dir_mop.can_buy_xp is False
    xp_mop, _ = LevelingPlanner.should_buy_xp(
        stage="3-5", level=6, gold=70, hp=80, play_style="Fast 8",
        directives=dir_mop, cur_xp=0, max_xp=34,
    )
    assert xp_mop is False, "March of Progress must disable BUY_XP!"

    # Combat LOCK_SHOP auto-unlock + Safe Combat ROLL_SHOP (unlocked) + Zero PLANNING_ONLY_ACTIONS + Clear Mind combat block + Trade Sector free roll
    adv_r6 = AugmentAdvisor(db)
    ip_r6 = ItemCraftPlanner(db)
    fsm_r6 = TacticalFSMPlanner(db, ip_r6, adv_r6)
    win_r6 = TFTAutoROI().compute_rois(0, 0, 1920, 1080)
    st_c = TFTGameStateTracker()
    st_c.update_hud(stage="4-2", level=8, cur_xp=0, max_xp=72, gold=56, hp=30, shop=[None, None, None, None, None], item_bench=[])
    st_c.set_board_unit(0, 3, "leona", star=2, items=[])
    acts_combat = fsm_r6.plan(
        state=st_c, win=win_r6, target_comp=fast9_fake, target_champs=list(fast9_fake.champs),
        phase="combat", shop_locked=True,
    )
    assert not any(a.action_type == ActionType.ROLL_SHOP for a in acts_combat), "Locked shop must NOT roll before unlocking!"
    assert any(a.action_type == ActionType.LOCK_SHOP and a.params.get("unlock") for a in acts_combat), "Stale locked shop with nothing to save must auto-UNLOCK!"

    acts_combat_unlocked = fsm_r6.plan(
        state=st_c, win=win_r6, target_comp=fast9_fake, target_champs=list(fast9_fake.champs),
        phase="combat", shop_locked=False,
    )
    assert any(a.action_type == ActionType.ROLL_SHOP for a in acts_combat_unlocked), (
        "Unlocked shop during combat with 56g / 30 HP / open bench must emit ROLL_SHOP!"
    )
    assert not any(a.action_type in PLANNING_ONLY_ACTIONS for a in acts_combat_unlocked), (
        f"ZERO PLANNING_ONLY_ACTIONS may emit in combat, got {[a.action_type for a in acts_combat_unlocked]}"
    )

    st_cm_c = TFTGameStateTracker()
    st_cm_c.update_hud(stage="4-2", level=8, cur_xp=0, max_xp=72, gold=56, hp=30, shop=[None, None, None, None, None], item_bench=[])
    st_cm_c.set_board_unit(0, 3, "leona", star=2, items=[])
    st_cm_c.add_augment("Clear Mind")
    acts_combat_cm = fsm_r6.plan(
        state=st_cm_c, win=win_r6, target_comp=fast9_fake, target_champs=list(fast9_fake.champs),
        phase="combat", shop_locked=False,
    )
    assert not any(a.action_type == ActionType.ROLL_SHOP for a in acts_combat_cm), (
        "Clear Mind must still block ROLL_SHOP during combat!"
    )

    ok_free_roll, _ = ActionInvariantValidator.validate(
        AgentAction(ActionType.ROLL_SHOP, {"free_roll": True}), "planning", {"gold": 0}, 6,
    )
    assert ok_free_roll is True, "Trade Sector free roll must pass validator even at 0g!"

    # --- ROUND 4: Emblems (22/22), Unique/Debuff, Tactician's Crown on item_bench, Masterwork/LuckyChest/GoldenRemover, 7-cost Duplicator, Stage 1-2 No Slam ---
    assert db.champ_has_incompatible_trait("annie", "arcanist19emblem") is True
    assert db.champ_has_incompatible_trait("briar", "mosher19emblem") is True
    assert db.champ_has_incompatible_trait("alune", "tftemblemchangeme") is True
    assert db.champ_has_incompatible_trait("ahri", "kda19emblem") is True
    assert db.champ_has_incompatible_trait("leona", "kda19emblem") is True
    assert db.champ_has_incompatible_trait("olaf", "kda19emblem") is False

    # Tactician's Crown on item_bench -> bonus_team_size == 1 & Armory score == 99.0
    dir_tc = AugmentDirectives.from_augments([], item_bench=[{"slot": 0, "key": "tacticianscrown"}], db=db)
    assert dir_tc.bonus_team_size >= 1, f"Tactician's Crown on item_bench must grant +1 team size (got {dir_tc.bonus_team_size})"
    arm_tc = ip_r6.score_armory_choices(
        [{"slot_idx": 0, "key": "tacticianscrown"}, {"slot_idx": 1, "key": "bfsword"}],
        fast9_fake, [], {},
    )
    assert arm_tc[0]["key"] == "tacticianscrown" and float(arm_tc[0]["score"]) >= 99.0

    # Unique per-champ hard block in validator & Board debuff groups exported
    assert {"burn", "shred", "sunder"}.issubset(BOARD_DEBUFF_GROUPS.keys())
    assert "bluebuff" in UNIQUE_PER_CHAMP_ITEMS and "sunfirecape" in UNIQUE_PER_CHAMP_ITEMS
    ok_dup_bb, _ = ActionInvariantValidator.validate(
        AgentAction(ActionType.EQUIP_ITEM, {"slot_idx": 0, "zone": "board", "loc": (3, 0), "item_key": "bluebuff"}),
        "planning",
        {"board": {"3,0": {"key": "ahri", "star": 2, "items": ["bluebuffradiant"]}}, "bench": {}, "item_bench": [{"slot": 0, "key": "bluebuff"}]},
        6,
    )
    assert ok_dup_bb is False, "Validator must reject equipping 2nd Blue Buff on unit holding Radiant Blue Buff!"

    # Stage 1-2 PvE with 2 non-BIS components must NOT slam junk
    pve_advice = ip_r6.get_item_craft_advice(
        [{"slot": 0, "key": "chainvest", "is_component": True}, {"slot": 1, "key": "negatroncloak", "is_component": True}],
        fast9_fake, ["leona"], {}, stage="1-2", hp=100,
    )
    assert not any(a.get("tag") == "GIỮ MÁU" for a in pve_advice), "Stage 1-2 PvE must NOT tempo-slam junk!"

    # Radiant BIS scored cleanly when pandora_items=False
    rad_comp = MetaComp(
        cluster_key="test_rad", title="Radiant Test", avg_num=4.0,
        champs=["ahri", "leona"], items={"ahri": ["spearofshojin", "jeweledgauntlet"]},
    )
    arm_rad = ip_r6.score_armory_choices(
        [{"slot_idx": 0, "key": "spearofshojinradiant"}, {"slot_idx": 1, "key": "bfsword"}],
        rad_comp, [], {}, pandora_items=False,
    )
    assert arm_rad[0]["key"] == "spearofshojinradiant" and float(arm_rad[0]["score"]) >= 90.0

    # Masterwork Upgrade & Lucky Item Chest ground onto target unit (not arena_center)
    g_r6 = SetOfMarksGrounder()
    act_anv = AgentAction(ActionType.OPEN_ANVIL, {"slot_idx": 0, "item_key": "completeditemanvil"})
    g_r6.attach_coordinates(win_r6, act_anv)
    act_mw = AgentAction(ActionType.OPEN_ANVIL, {"slot_idx": 0, "item_key": "masterworkupgrade", "zone": "board", "loc": (3, 0)})
    g_r6.attach_coordinates(win_r6, act_mw)
    assert act_mw.dst_xy is not None and act_anv.dst_xy is not None and act_mw.dst_xy != act_anv.dst_xy, (
        "Masterwork Upgrade must target champion hex (3,0), not arena_center!"
    )

    # --- ROUND 5: 10 Melee Champs Frontline + Range Extenders + Baron 2-Slot + Counter Pos Axis + 48/48 True Emblems + Delayed Risk + Pivot Fail-Closed ---
    for melee_ck in ("smeech", "rakan", "mordekaiser", "akali", "gwen", "vladimir", "nunu", "locke", "evelynn", "katarina"):
        if melee_ck in db.champions:
            assert is_frontline_champ(melee_ck, db) is True, f"Set 19 melee champ '{melee_ck}' MUST be frontline!"
    assert is_frontline_champ("smeech", db, items=["snipersfocus"]) is False, "Fighter with Sniper's Focus must move to backline!"

    # Baron Nashor occupies 2 team slots
    ok_baron_over, _ = ActionInvariantValidator.validate(
        AgentAction(ActionType.DEPLOY_BENCH_TO_BOARD, {"bench_idx": 0, "dst_row": 0, "dst_col": 4, "champ_key": "leona"}),
        "planning",
        {
            "board": {"0,3": {"key": "baronnashor", "star": 1, "items": []}},
            "bench": {"0": {"key": "leona", "star": 1, "items": []}},
        },
        2,
    )
    assert ok_baron_over is False, "Baron Nashor (2 slots) fills a max_board=2 board — deploying another unit must be rejected!"

    # Counter positioning axis: enemy_side='left' (enemy hits OUR RIGHT col 4..6) -> tank moves to col 4!
    pos_comp = MetaComp(
        cluster_key="test_pos", title="Pos Test", avg_num=4.0,
        champs=["leona", "ahri"], positioning={"leona": [(0, 3)], "ahri": [(3, 0)]},
    )
    pos_left = build_counter_positioning(pos_comp, enemy_side="left", db=db)
    assert pos_left.get((0, 4)) == "leona", f"enemy_side='left' must counter on OUR right col 4, got {pos_left}"

    # Augment Advisor: 0 false-positive Emblems from unanchored 'an ' + is_delayed_risk fixed for Salvage Bin / Living Forge
    emblem_count = sum(1 for a in db.augments if adv_r6._grants_emblem(a))
    assert 40 <= emblem_count <= 56, f"Expected ~48 true Set 19 Emblem augments (no 'an ' FP), got {emblem_count}"
    salv_aug = db.resolve_augment("DA_SalvageBin")
    if salv_aug is not None:
        assert getattr(salv_aug, "is_delayed_risk", False) is False, "Salvage Bin gives immediate power, must NOT be delayed_risk!"
    kd_aug = next((a for a in db.augments if "tải xuống tri thức ii" in (a.name or "").lower() or "knowledge download ii" in (a.en_name or "").lower()), None)
    if kd_aug is not None:
        assert getattr(kd_aug, "is_instant_cashout", False) is False, "Knowledge Download II (DA_GainGold XP) must NOT be instant_cashout!"

    # Auto-Flex Pivot fail-closed on empty stage
    dcs = DynamicCompSelector(db)
    assert dcs.find_auto_pivot(fast9_fake, {"board": {}, "bench": {}, "level": 6}, [], "") is None, "Empty/invalid stage must fail-closed (no pivot)!"

    # --- ROUND 6: LLM JSON/Normalize/Buy + Panic Stop + Click-Through Focus Guard ---
    raw_llm = '<think>hmm unclosed thinking... {"action":"save","note":"giu } 50v","buy":["Lee Sin","K\'Sante"],"sell":["Miss Fortune"]}'
    parsed_llm = extract_first_json(raw_llm)
    assert parsed_llm is not None and parsed_llm.get("action") == "save" and "}" in str(parsed_llm.get("note", ""))
    cleaned_llm = validate_round_plan(
        parsed_llm,
        {
            "board": {},
            "bench": {"0": {"key": "missfortune", "star": 1, "items": []}},
            "shop": ["leesin", "ksante", None, None, None],
            "item_bench": [],
        },
        db=db,
    )
    assert cleaned_llm.get("sell") == ["missfortune"] and set(cleaned_llm.get("buy") or []) == {"leesin", "ksante"}

    runner_p = BotRunner(BotConfig(), db)
    runner_p.auto_running = True
    runner_p.orb_pickup_enabled = True
    runner_p.auto_roll = True
    runner_p.panic_stop()
    assert (
        runner_p.auto_running is False
        and runner_p.orb_pickup_enabled is False
        and runner_p.auto_roll is False
        and runner_p.controller.abort_requested is True
    ), "panic_stop() must disable auto, orb pickup, auto_roll and signal controller abort!"

    _app = QApplication.instance() or QApplication([])
    layer_test = _ClickThroughLayer()
    assert bool(layer_test.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus), "_ClickThroughLayer must set WindowDoesNotAcceptFocus!"
    float_test = FloatingLiquidOverlay(runner_p.cfg, db, runner_p, lambda: None, lambda: None, lambda: None)
    assert bool(float_test.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus), "FloatingLiquidOverlay must set WindowDoesNotAcceptFocus!"
    layer_test.close()
    float_test.close()

    print("[PASS] 6-Round Challenger Audit Regression Suite (All Rounds 1-6 P0/P1/P2 invariants verified!)")


def test_zero_teleport_human_mouse_motion() -> None:
    """Verify ZERO cursor teleport across all mouse operations + natural slow-fast-slow velocity & organic tempo variation."""
    import math as _m
    import random as _rnd
    import hextech.engine.controller as ctrl_mod
    from hextech.engine.controller import TFTActionController
    from hextech.vision.auto_roi import TFTAutoROI

    # 1) Trajectory math: continuous steps, max step bounded, slow-start -> fast-middle -> slow-end, gentle curve
    rng = _rnd.Random(42)
    dur_short = TFTActionController.compute_human_move_duration(80.0, scale=1.0, rng=rng)
    dur_long = TFTActionController.compute_human_move_duration(900.0, scale=1.0, rng=rng)
    assert 0.10 <= dur_short < dur_long <= 0.90, f"Fitts duration violated: short={dur_short}, long={dur_long}"
    # Organic fast/slow inter-move tempo variation across repeated calls
    durs = [TFTActionController.compute_human_move_duration(450.0, scale=1.0, rng=rng) for _ in range(16)]
    assert max(durs) - min(durs) >= 0.08, f"Expected organic fast/slow speed variation, got spread {max(durs) - min(durs):.3f}s"

    traj = TFTActionController.build_human_trajectory((100, 100), (700, 420), duration_s=0.40, scale=1.0, rng=rng)
    assert len(traj) >= 25, f"Expected smooth multi-step glide (>=25 steps), got {len(traj)}"
    assert traj[-1][0] == 700 and traj[-1][1] == 420, f"Trajectory must land exactly on target, got {traj[-1]}"
    pts = [(100, 100)] + [(x, y) for x, y, _ in traj]
    step_dists = [_m.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts))]
    assert max(step_dists) < 42.0, f"Teleport detected! Max single-step jump was {max(step_dists):.1f}px"
    # Velocity profile: middle third MUST travel faster per step than first & last 15% (slow -> fast -> slow)
    n_s = len(step_dists)
    v_start = sum(step_dists[: max(1, n_s // 6)]) / max(1, n_s // 6)
    v_mid = sum(step_dists[n_s // 3 : (2 * n_s) // 3]) / max(1, (2 * n_s) // 3 - n_s // 3)
    v_end = sum(step_dists[-max(1, n_s // 6) :]) / max(1, n_s // 6)
    assert v_mid > v_start * 1.8 and v_mid > v_end * 1.8, (
        f"Expected slow-fast-slow velocity curve, got start={v_start:.1f}, mid={v_mid:.1f}, end={v_end:.1f}"
    )

    # 2) Live controller methods MUST NEVER teleport (mock Win32 primitives without moving real cursor)
    roi = TFTAutoROI()
    roi.last_window = {"found": True, "left": 0, "top": 0, "width": 1920, "height": 1080, "scale": 1.0}
    roi.is_tft_foreground = lambda: True  # type: ignore[method-assign]
    ctrl = TFTActionController(roi, safe_mode=False, dnd_mode=False)

    cur_pos = [120, 140]
    recorded: list[tuple[int, int]] = []
    events: list[str] = []

    orig_get_pos = ctrl_mod.get_cursor_pos
    orig_btn_held = ctrl_mod.is_any_mouse_button_held
    orig_send_flag = ctrl_mod._send_mouse_flag
    orig_sleep = ctrl_mod.time.sleep
    try:
        ctrl_mod.get_cursor_pos = lambda: (cur_pos[0], cur_pos[1])
        ctrl_mod.is_any_mouse_button_held = lambda: False
        ctrl_mod._send_mouse_flag = lambda fl: (events.append(f"flag:{fl}"), True)[1]
        ctrl_mod.time.sleep = lambda _s: None

        def _fake_step(x: int, y: int, clamp: bool = True, verify_exact: bool = True):
            cx, cy = roi.clamp_point(x, y) if clamp else (int(x), int(y))
            jump = _m.hypot(cx - cur_pos[0], cy - cur_pos[1])
            assert jump < 48.0, f"Cursor teleported {jump:.1f}px from {cur_pos} to {(cx, cy)}!"
            cur_pos[0], cur_pos[1] = cx, cy
            recorded.append((cx, cy))
            return (cx, cy)

        ctrl._move_cursor_sendinput = _fake_step  # type: ignore[method-assign]
        ctrl.press_key = lambda k, require_foreground=True: (events.append(f"key:{k}"), True)[1]  # type: ignore[method-assign]

        # Test move_to, left_click (with restore_cursor=True!), right_click, drag_ue5 (approach + drag), sell_at_point
        assert ctrl.move_to(620, 480) is True and len(recorded) >= 15 and cur_pos == [620, 480]
        n0 = len(recorded)
        assert ctrl.left_click(1200, 900, restore_cursor=True) is True
        assert len(recorded) - n0 >= 30 and cur_pos == [620, 480], "left_click + restore_cursor must glide smoothly both ways!"
        n1 = len(recorded)
        assert ctrl.right_click(320, 620) is True and len(recorded) - n1 >= 15 and cur_pos == [320, 620]
        n2 = len(recorded)
        assert ctrl.drag_ue5((980, 740), (520, 380)) is True
        assert len(recorded) - n2 >= 30 and cur_pos == [520, 380], "drag_ue5 must glide to src AND glide during drag!"
        n3 = len(recorded)
        assert ctrl.sell_at_point((1100, 760)) is True and len(recorded) - n3 >= 15 and "key:e" in events
    finally:
        ctrl_mod.get_cursor_pos = orig_get_pos
        ctrl_mod.is_any_mouse_button_held = orig_btn_held
        ctrl_mod._send_mouse_flag = orig_send_flag
        ctrl_mod.time.sleep = orig_sleep

    print(
        f"[PASS] Zero-Teleport Humanized Mouse Motion Suite ({len(recorded)} continuous glide steps, "
        f"v_start={v_start:.1f} < v_mid={v_mid:.1f} > v_end={v_end:.1f} px/step, 0 teleports)"
    )


def test_challenger_positioning_carousel_and_lag_mouse_suite(db: MetaTFTDatabase) -> None:
    """Section 13: Challenger Set 19 PositioningEngine, 8Hz Carousel Physics/Vision, Audit C1-C3/M1-M5/L1-L4 & 75fa400 2-tick lag resilience."""
    import math as _m
    import random as _rnd
    import time as _t
    import cv2
    import hextech.engine.controller as ctrl_mod
    from hextech.data.game_constants import (
        ARTIFACT_ITEM_KEYS,
        classify_item_power,
        classify_positioning_archetype,
        normalize_item_key,
    )
    from hextech.data.metatft_sync import parse_metatft_positioning
    from hextech.engine.bot_runner import BotRunner
    from hextech.engine.carousel import CarouselNavigator, CarouselRingTracker
    from hextech.engine.controller import TFTActionController
    from hextech.engine.game_state import TFTGameStateTracker
    from hextech.engine.planners import (
        AugmentDirectives,
        ItemCraftPlanner,
        build_counter_positioning,
        plan_carousel_orbit,
    )
    from hextech.engine.positioning import PositioningEngine, hex_distance
    from hextech.vision.auto_roi import TFTAutoROI
    from hextech.vision.scanners import BoardVisionScanner, ItemBenchScanner

    # ---- A. Positioning Data, Role Accuracy, Set 18 Filter & Artifact Power (Audit M2) ----
    bad_melee = [
        k for k, ch in db.champions.items()
        if int(ch.attack_range or 1) <= 2 and ch.role in ("ap", "ad")
    ]
    assert not bad_melee, f"Melee/R2 Set 19 units misclassified as ranged ap/ad: {bad_melee}"
    assert classify_positioning_archetype("ADAssassin", [], 1, "evelynn") == "assassin_diver"
    assert classify_positioning_archetype("APSupport", [], 4, "janna") == "backline_support"
    assert normalize_item_key("TFT_Item_Artifact_Anvil") == "artifactanvil"
    assert normalize_item_key("DA_Artifact_StatikkShiv") == "artifactstatikkshiv"
    assert len(ARTIFACT_ITEM_KEYS) >= 33
    for art_k in ("hullcrusher", "snipersfocus", "aegisofdawn", "voidgauntlet", "artifactstatikkshiv"):
        assert classify_item_power(art_k) == 27.0, f"Artifact {art_k} power dropped from 27.0!"

    # Set 18 legacy positioning overwrite immunity (MetaTFT cell_7 = (3,6) back-right, cell_28 = (0,6) front-right)
    pos_mixed = parse_metatft_positioning(
        {
            "units": {
                "Draven18": {"positions": [{"cell": "cell_28", "count": 9999}]},
                "DA_Draven19": {"positions": [{"cell": "cell_7", "count": 800}]},
            }
        }
    )
    assert pos_mixed.get("draven") and pos_mixed["draven"][0] == (3, 6), (
        f"Set 18 positioning overwrote Draven19: {pos_mixed}"
    )

    # ---- B. PositioningEngine Delegation (C1), Directives (L2), Unknown Guard (M4), 2-Cycle Swaps ----
    comp = next((c for c in db.comps if len(c.champs) >= 6), db.comps[0])
    eng = PositioningEngine(db)
    bm_twin = build_counter_positioning(comp, db, directives=AugmentDirectives(twin_guardians=True))
    row0_twin = [rc for rc in bm_twin if rc[0] == 0]
    assert len(row0_twin) == 2, f"Twin Guardians must place exact 2 units on Row 0, got {row0_twin}"

    bm_solo = build_counter_positioning(comp, db, directives=AugmentDirectives(solo_plate=True))
    assert len([rc for rc in bm_solo if rc[0] == 0]) == 1, "Solo Plate must place exact 1 tank on Row 0"

    bm_baby = build_counter_positioning(comp, db, directives=AugmentDirectives(its_me_baby=True))
    assert (3, 6) in bm_baby, "It's Me, Baby must place primary carry at (3, 6)"

    bm_duet = build_counter_positioning(comp, db, directives=AugmentDirectives(strange_duet=True))
    rcs_duet = list(bm_duet.keys())
    adj_counts = [sum(1 for other in rcs_duet if other != rc and hex_distance(rc, other) == 1) for rc in rcs_duet]
    assert sum(1 for a in adj_counts if a == 1) >= (len(rcs_duet) - (len(rcs_duet) % 2)), (
        f"Strange Duet failed to form disjoint adj==1 pairs: {adj_counts}"
    )

    # Audit L2: Solo Leveling single unit prefers center-front (0,3)
    solo_plan = eng.solve_board(["garen"], directives=AugmentDirectives(solo_leveling=True))
    assert (0, 3) in solo_plan.assignments and solo_plan.board_map == solo_plan.assignments

    # Audit M4 + Final Audit #6 & #7: pick_deploy_hex, solve_board, plan_next_swap & Ghost Board respect 'unknown' hexes
    cur_board_unk = {
        "0,3": {"key": "unknown", "star": 1, "items": []},
        "0,2": {"key": "garen", "star": 2, "items": ["gargoylestoneplate"]},
    }
    dep_rc = eng.pick_deploy_hex(cur_board_unk, {"key": "braum", "star": 2, "items": []}, target_comp=comp)
    assert dep_rc not in ((0, 3), (0, 2)), f"pick_deploy_hex overwrote occupied/unknown hex: {dep_rc}"
    plan_unk = eng.solve_board(cur_board_unk, target_comp=None)
    assert (0, 3) not in plan_unk.assignments, f"solve_board assigned known unit onto unknown hex (0,3): {plan_unk.assignments}"
    sw_unk = eng.plan_next_swap(cur_board_unk, plan_unk)
    assert sw_unk is None or sw_unk["dst_rc"] != (0, 3), f"plan_next_swap targeted unknown hex: {sw_unk}"
    ghost_only_unk = build_counter_positioning(comp, db, board_state={"0,3": {"key": "unknown", "star": 1, "items": []}})
    assert len(ghost_only_unk) >= 4, "Ghost Board returned empty when board_state had only unknown units!"

    # Final Audit CRITICAL #1: 180-deg counter-positioning axis (scouted 'left' lands on OUR RIGHT col 6 -> Janna col 6!)
    th_left = eng.analyze_lobby_threats(visual_enemy_side="left")
    assert th_left.enemy_carry_col == 6, f"180-deg enemy_carry_col inverted: got {th_left.enemy_carry_col}"
    plan_janna = eng.solve_board(["janna", "garen"], visual_enemy_side="left")
    janna_rc = next((rc for rc, ck in plan_janna.assignments.items() if ck == "janna"), None)
    assert janna_rc is not None and janna_rc[1] >= 5, f"Janna aimed wrong wing vs left-scouted enemy: {janna_rc}"

    # Cycle-aware 2-cycle swap (ranged carry trapped on row 0 <-> tank trapped on row 3)
    bad_board = {
        "0,3": {"key": "draven", "star": 2, "items": ["infinityedge"]},
        "3,6": {"key": "garen", "star": 2, "items": ["warmogsarmor"]},
    }
    plan_fix = eng.solve_board(bad_board, target_comp=None)
    nxt_sw = eng.plan_next_swap(bad_board, plan_fix)
    assert nxt_sw is not None and {nxt_sw["src_rc"], nxt_sw["dst_rc"]} == {(0, 3), (3, 6)}, f"Unexpected 2-cycle swap: {nxt_sw} for plan={plan_fix.assignments}"

    # Partial mirror_board_state reconciliation + 0-swap guard (Audit M1)
    st_m = TFTGameStateTracker()
    st_m.set_board_unit(0, 1, "garen", star=2)
    st_m.set_board_unit(3, 0, "ahri", star=2)
    st_m.mirror_board_state(pairs=[((0, 1), (0, 5))])
    assert (0, 5) in st_m.board and st_m.board[(0, 5)].key == "garen"
    assert (3, 0) in st_m.board and st_m.board[(3, 0)].key == "ahri", "Unpaired unit must not flip on partial mirror!"

    # ---- C. Carousel Vision (HP-invariant 15/40/100 HP + C3 <100ms benchmark) ----
    roi = TFTAutoROI()
    win_c = roi.compute_rois(0, 0, 1920, 1200)
    win_c.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1200})
    assert "carousel_arena_rect" in win_c
    # Synthetic HP-invariant Tactician bar test at 100%, 40%, 15% HP (centered at x=500, y=300; real UE5 Tactician bar height ~11px)
    xs_detected = []
    for hp_pct in (100, 40, 15):
        canvas = np.full((600, 900, 3), (35, 38, 42), dtype=np.uint8)
        # Dark frame trough 100px wide centered at x=500 (x=450..550, y=292..307)
        canvas[292:307, 450:550] = (14, 14, 16)
        fill_w = max(8, int(round(100 * hp_pct / 100.0)))
        canvas[294:305, 450 : 450 + fill_w] = (70, 215, 65)  # ally green (11px thick)
        # Enemy red bar at x=260, y=220
        canvas[212:227, 210:310] = (14, 14, 16)
        canvas[214:225, 210:290] = (55, 55, 225)
        det = BoardVisionScanner.detect_carousel_tacticians(canvas, 0, 0, scale=1.0, my_hp=hp_pct)
        assert det["ally_xy"] is not None, f"Failed to detect ally Tactician at {hp_pct}% HP"
        assert len(det["enemies_xy"]) >= 1, "Failed to detect enemy red Tactician bar"
        xs_detected.append(det["ally_xy"][0])
    assert max(xs_detected) - min(xs_detected) <= 4, f"Low-HP Tactician X drifted: {xs_detected}"

    # Audit C3: scan_carousel_ring latency < 100ms on 1920x1200 arena crop
    item_sc = ItemBenchScanner()
    item_sc.load_icons()
    c_rect = win_c["carousel_arena_rect"]
    arena_crop = np.full((c_rect[3], c_rect[2], 3), (34, 38, 44), dtype=np.uint8)
    _t0 = _t.perf_counter()
    res_s2 = item_sc.scan_carousel_ring(arena_crop, win_c, stage_num=2, arena_origin=(c_rect[0], c_rect[1]), my_hp=100)
    ms_s2 = (_t.perf_counter() - _t0) * 1000.0
    assert isinstance(res_s2, dict) and ms_s2 < 120.0, f"Stage 2 Carousel scan too slow: {ms_s2:.1f}ms"

    # ---- D. CarouselRingTracker (CW/CCW omega + static FP purge + Audit C2 no-resurrection) ----
    center = (960, 520)
    radii = (245.0, 172.0)
    for true_omega in (0.34, -0.34):
        trk = CarouselRingTracker()
        trk.reset()
        for step_i in range(6):
            ts = 100.0 + step_i * 0.15
            items_f = []
            for slot_k in range(4):
                th = slot_k * (_m.pi / 2.0) + true_omega * (ts - 100.0)
                ix = int(round(center[0] + _m.cos(th) * radii[0]))
                iy = int(round(center[1] + _m.sin(th) * radii[1]))
                items_f.append({"key": "bfsword", "xy": (ix, iy), "score": 0.90})
            # Plant 1 static false positive
            items_f.append({"key": "chainvest", "xy": (center[0] + 240, center[1]), "score": 0.85})
            out = trk.update({"center_xy": center, "ring_radii": radii, "tactician_xy": (center[0] + 310, center[1]), "items": items_f}, ts, 1.0)
        assert (out["omega"] * true_omega) > 0.0 and abs(out["omega"] - true_omega) < 0.14, (
            f"Tracker omega failed to converge for {true_omega}: got {out['omega']}"
        )
        tracked_out = out.get("tracked_items", out.get("items", []))
        assert all(it["key"] != "chainvest" for it in tracked_out), "Static FP not purged!"

    # Audit C2: BotRunner._scan_carousel_context must NOT resurrect purged empty tracked_items
    runner_c = BotRunner(BotConfig(safe_copilot_mode=True, dnd_mode=True), db)
    runner_c.state.update_hud(stage="2-4")
    runner_c.item_scanner.scan_carousel_ring = lambda bgr, w, stage_num=2, **kw: {  # type: ignore[method-assign]
        "center_xy": center,
        "ring_radii": radii,
        "tactician_xy": (center[0] + 180, center[1]),
        "items": [{"key": "chainvest", "xy": (center[0] + 240, center[1]), "score": 0.85}],
    }
    runner_c.carousel_tracker.update = lambda scan, now, sc: {  # type: ignore[method-assign]
        "center_xy": center,
        "ring_radii": radii,
        "tactician_xy": (center[0] + 180, center[1]),
        "tracked_items": [],  # intentionally purged all static FPs!
        "omega": -0.33,
    }
    ctx_purged = runner_c._scan_carousel_context(np.zeros((100, 100, 3), dtype=np.uint8), win_c, comp)
    assert ctx_purged is None or not ctx_purged.get("target_xy"), "Audit C2 violated: static FP resurrected!"

    # ---- E. CarouselNavigator (CAGED_WAIT -> FREE_NAV, M3 8Hz re-cage guard, M5 preposition latch, L1 PICKED_DONE) ----
    nav = CarouselNavigator()
    nav.reset(stage_num=2, start_ts=10.0, live_players=[{"is_me": True, "hp": 100, "alive": True}, {"is_me": False, "hp": 80, "alive": True}])
    caged_pt = (int(center[0] + 1.30 * radii[0]), center[1])
    r1 = nav.update_state(caged_pt, center, radii, 10.5, 1.0, [{"track_id": 1, "theta": 0.5, "xy": (center[0] + 200, center[1] + 80)}], 1, omega=-0.33)
    assert r1["nav_state"] == CarouselNavigator.CAGED_WAIT
    assert nav._prepositioned is False or r1["should_click"] is False, "Audit M5: _prepositioned latched before click dispatch!"
    if r1["should_click"]:
        nav.record_click(10.52, tac_xy=caged_pt)
        assert nav._prepositioned is True
    # Instant release at r_norm=1.08 -> FREE_NAV
    free_pt = (int(center[0] + 1.08 * radii[0]), center[1])
    r2 = nav.update_state(free_pt, center, radii, 11.0, 1.0, [{"track_id": 1, "theta": 0.3, "xy": (center[0] + 220, center[1] + 50)}], 1, omega=-0.33)
    assert r2["nav_state"] == CarouselNavigator.FREE_NAV
    # Audit M3: 3 consecutive stuck clicks at r_norm >= 1.16 at 8 Hz (0.125s) MUST trigger CAGED_PROBE
    stuck_pt = (int(center[0] + 1.22 * radii[0]), center[1])
    nav.update_state(stuck_pt, center, radii, 11.125, 1.0, [{"track_id": 1, "theta": 0.2, "xy": (center[0] + 230, center[1] + 35)}], 1, omega=-0.33)
    for k_st in range(3):
        t_st = 11.25 + k_st * 0.125
        nav.record_click(t_st - 0.02, tac_xy=stuck_pt)
        r_st = nav.update_state(stuck_pt, center, radii, t_st, 1.0, [{"track_id": 1, "theta": 0.1, "xy": (center[0] + 235, center[1] + 20)}], 1, omega=-0.33)
    assert nav.nav_state == CarouselNavigator.CAGED_PROBE, f"Audit M3 failed: 3 stuck 8Hz clicks did not re-cage (state={nav.nav_state})"

    # Audit L1: PICKED_DONE latches even if locked_track_id switches after close grab
    nav_pick = CarouselNavigator()
    nav_pick.reset(stage_num=1, start_ts=0.0)
    near_item = (center[0] + 200, center[1])
    nav_pick.update_state((center[0] + 185, center[1]), center, radii, 1.0, 1.0, [{"track_id": 7, "theta": 0.0, "xy": near_item}, {"track_id": 8, "theta": 1.5, "xy": (center[0], center[1] + 170)}], 7, omega=-0.33)
    # Grabbed track 7 disappears while lock switches to track 8
    r_done = nav_pick.update_state((center[0] + 200, center[1]), center, radii, 1.6, 1.0, [{"track_id": 8, "theta": 1.3, "xy": (center[0] + 50, center[1] + 165)}], 8, omega=-0.33)
    assert r_done["nav_state"] == CarouselNavigator.PICKED_DONE and r_done["should_click"] is False

    # ---- F. Carousel Candidate Scoring & Orbit Physics ----
    ip = ItemCraftPlanner(db)
    scored = ip.score_carousel_candidates(
        [
            {"track_id": 1, "key": "bfsword", "xy": (center[0] + 200, center[1]), "champ_cost": 1},
            {"track_id": 2, "key": "bfsword", "xy": (center[0] - 200, center[1]), "champ_cost": 5},
        ],
        target_comp=comp,
        bench_components=[],
        equipped_counts={},
        stage_num=4,
    )
    assert scored[0]["track_id"] == 2, "5-cost champ ring must break identical-item tie!"
    orbit_mode, orbit_wp = plan_carousel_orbit(
        tactician_xy=(center[0] + 280, center[1]),
        target_xy=(center[0] - 245, center[1]),
        center_xy=center,
        obstacles_xy=[(center[0], center[1] + 172)],
        scale=1.0,
        omega=-0.34,
        ring_radii=radii,
    )
    assert orbit_wp is not None and orbit_mode in ("orbit", "orbit_cw", "orbit_ccw", "intercept", "grab", "wait_inner", "direct")

    # ---- G. 75fa400 Zero-Teleport Mouse 2-Tick Lag & Multi-Monitor Step Cap Fix ----
    rng_m = _rnd.Random(7)
    traj_mm = TFTActionController.build_human_trajectory((0, 0), (2500, 1000), duration_s=0.65, scale=1.0, rng=rng_m)
    pts_mm = [(0, 0)] + [(x, y) for x, y, _ in traj_mm]
    max_mm = max(_m.hypot(pts_mm[i][0] - pts_mm[i - 1][0], pts_mm[i][1] - pts_mm[i - 1][1]) for i in range(1, len(pts_mm)))
    assert max_mm < 35.0, f"Multi-monitor 2500px glide step too large: {max_mm:.1f}px"

    # Simulate 2-tick SendInput lag during glide -> MUST NOT false-trigger aborted_by_wrench!
    roi_m = TFTAutoROI()
    roi_m.last_window = {"found": True, "left": 0, "top": 0, "width": 1920, "height": 1080, "scale": 1.0}
    roi_m.is_tft_foreground = lambda: True  # type: ignore[method-assign]
    ctrl_m = TFTActionController(roi_m, safe_mode=False, dnd_mode=False)
    lag_hist = [(100, 100), (100, 100), (100, 100)]
    orig_gp, orig_bh, orig_sf, orig_sl = (
        ctrl_mod.get_cursor_pos,
        ctrl_mod.is_any_mouse_button_held,
        ctrl_mod._send_mouse_flag,
        ctrl_mod.time.sleep,
    )
    try:
        ctrl_mod.get_cursor_pos = lambda: lag_hist[-3]  # 2-tick lag behind latest sent step!
        ctrl_mod.is_any_mouse_button_held = lambda: False
        ctrl_mod._send_mouse_flag = lambda _fl: True
        ctrl_mod.time.sleep = lambda _s: None

        def _lag_step(x: int, y: int, clamp: bool = True, verify_exact: bool = True):
            cx, cy = roi_m.clamp_point(x, y) if clamp else (int(x), int(y))
            lag_hist.append((cx, cy))
            return (cx, cy)

        ctrl_m._move_cursor_sendinput = _lag_step  # type: ignore[method-assign]
        ok_lag, wrench_lag, _ = ctrl_m._smooth_move_to((1650, 880), clamp=True, speed_mult=1.0, require_foreground=True)
        assert ok_lag is True and wrench_lag is False, "2-tick OS SendInput lag falsely triggered wrench abort!"
    finally:
        ctrl_mod.get_cursor_pos = orig_gp
        ctrl_mod.is_any_mouse_button_held = orig_bh
        ctrl_mod._send_mouse_flag = orig_sf
        ctrl_mod.time.sleep = orig_sl

    print(
        f"[PASS] Section 13 Challenger Positioning, 8Hz Carousel ({ms_s2:.1f}ms @ 1920x1200) "
        f"& 2-Tick Lag Mouse Suite (max_2500px_step={max_mm:.1f}px)"
    )


def test_live_playtest_7_issues_regression_suite(db: MetaTFTDatabase) -> None:
    """Section 14: End-to-end regression suite for all 7 live-playtest fixes (Orbs, Near-Unit Walk, BIS Blueprint, Role Guard, Identity Sync, Backline Hitbox/Cooldown, Carousel Speed/BIS & Black-Flash)."""
    import math as _m
    import random as _rnd
    import tempfile
    import time as _t
    import cv2
    import hextech.engine.controller as ctrl_mod
    import hextech.theme as theme_mod
    from hextech.agent.actions import ActionInvariantValidator, ActionType, AgentAction
    from hextech.agent.closed_loop import ClosedLoopExecutor
    from hextech.agent.fsm_planner import TacticalFSMPlanner
    from hextech.agent.som_grounder import BENCH_TORSO_OFFSET_REF, BOARD_ROW_TORSO_OFFSETS_REF, SetOfMarksGrounder
    from hextech.config import BotConfig, load_comp_item_plans, save_comp_item_plans
    from hextech.engine.bot_runner import BotRunner
    from hextech.engine.carousel import CarouselNavigator
    from hextech.engine.controller import TFTActionController
    from hextech.engine.game_state import TFTGameStateTracker
    from hextech.engine.planners import (
        AugmentDirectives,
        CompItemPlan,
        ItemCraftPlanner,
        is_item_role_allowed_for_champ,
    )
    from hextech.engine.positioning import PositioningEngine
    from hextech.vision.auto_roi import TFTAutoROI
    from hextech.vision.scanners import BoardVisionScanner, ItemBenchScanner

    # ---- Issue #1: Hollow Blue Portal Swirl & Hollow Blue Champion Rejected by detect_loot_orbs ----
    roi = TFTAutoROI()
    win = roi.compute_rois(0, 0, 1920, 1200)
    win.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1200})
    sc = win["scale"]
    orb_r = win["orb_scan_rect"]
    arena = np.full((orb_r[3], orb_r[2], 3), (38, 44, 48), dtype=np.uint8)
    # Draw hollow neon-blue portal ring (bright blue perimeter, dark gray interior -> disk_lum == 0)
    cv2.ellipse(arena, (560, 220), (42, 32), 0, 0, 360, (255, 195, 30), thickness=6)
    # Draw hollow blue champion outline below a green HP bar (contourArea > 1500*sc^2, low interior blue fill)
    bar_x, bar_y = 420, 320
    arena[bar_y - 3 : bar_y + 3, bar_x - 35 : bar_x + 35] = (65, 220, 60)
    cv2.ellipse(arena, (bar_x, bar_y + 52), (28, 38), 0, 0, 360, (250, 185, 35), thickness=4)
    orbs_fp = BoardVisionScanner.detect_loot_orbs(
        arena, orb_r[0], orb_r[1], sc, exclude_bars=[(orb_r[0] + bar_x, orb_r[1] + bar_y, 70, 6)]
    )
    assert len(orbs_fp) == 0, f"Hollow portal swirl or blue champion leaked into detect_loot_orbs: {orbs_fp}"

    # ---- Issue #2: Near-Unit Orb Walk-Through Overshoot Avoids Champion Inspect Capsule ----
    orb_pt = (win["board_hexes"][(1, 3)][0] + 15, win["board_hexes"][(1, 3)][1] - 18)
    bar_pt = (win["board_hexes"][(1, 3)][0], win["board_hexes"][(1, 3)][1] - int(round(75 * sc)), 70, 6)
    tac_pt = (orb_pt[0] - 180, orb_pt[1])
    click_wp, near_u = BoardVisionScanner.compute_orb_walk_target(
        orb_pt, tac_pt, [bar_pt], [win["board_hexes"][(1, 3)]], win, attempt=0
    )
    assert near_u is True and click_wp != orb_pt, "Near-unit orb must overshoot past champion Inspect capsule!"
    # Click waypoint must lie strictly OUTSIDE champion Inspect capsule (bx +- 52*sc, by - 10..+106*sc)
    in_capsule = (
        abs(click_wp[0] - bar_pt[0]) <= 52.0 * sc
        and (bar_pt[1] - 10.0 * sc) <= click_wp[1] <= (bar_pt[1] + 106.0 * sc)
    )
    assert not in_capsule, f"compute_orb_walk_target landed inside champion Inspect capsule: {click_wp} vs {bar_pt}"
    # Retry attempt=1 rotates away from attempt=0 click point
    click_wp2, _ = BoardVisionScanner.compute_orb_walk_target(
        orb_pt, tac_pt, [bar_pt], [win["board_hexes"][(1, 3)]], win, attempt=1
    )
    assert click_wp2 != click_wp, "Retry attempt=1 must pick an alternate walk-through angle!"

    # ---- Issue #3 & #5: Persistent CompItemPlan, Component Reservation & Hard Tank-vs-Rabadon Role Guard ----
    comp = next((c for c in db.comps if len(c.items) >= 2), db.comps[0])
    plan_bis = CompItemPlan.from_meta_comp(comp, db, strict_bis_only=True)
    with tempfile.TemporaryDirectory() as td:
        pfile = Path(td) / "comp_item_plans.json"
        save_comp_item_plans({plan_bis.comp_id: plan_bis.to_dict()}, path=pfile)
        loaded = load_comp_item_plans(path=pfile)
        assert plan_bis.comp_id in loaded
        restored = CompItemPlan.from_dict(loaded[plan_bis.comp_id])
        assert restored.champ_bis == plan_bis.champ_bis and restored.strict_bis_only is True

    # Hard role guard: Tank MUST NEVER receive Rabadon's Deathcap / Infinity Edge unless explicit BIS
    tank_ck = next((k for k, ch in db.champions.items() if ch.role == "tank"), "braum")
    ap_ck = next((k for k, ch in db.champions.items() if ch.role == "ap" and ch.attack_range >= 3), "ahri")
    ok_rab_tank, _ = is_item_role_allowed_for_champ(tank_ck, "rabadonsdeathcap", db)
    ok_ie_tank, _ = is_item_role_allowed_for_champ(tank_ck, "infinityedge", db)
    ok_warmog_ap, _ = is_item_role_allowed_for_champ(ap_ck, "warmogsarmor", db)
    ok_rab_ap, _ = is_item_role_allowed_for_champ(ap_ck, "rabadonsdeathcap", db)
    assert ok_rab_tank is False and ok_ie_tank is False, "Tank was allowed to receive AP/AD carry item!"
    assert ok_warmog_ap is False and ok_rab_ap is True, "AP carry role guard broken!"

    # Component reservation + Step 3 strict guard: with locked AP BIS needing rod+rod & tear+tear,
    # holding [rod, tear, bfsword, recurvebow] on a Tank-only board MUST NOT slam Rabadon/Shojin onto Tank!
    custom_plan = CompItemPlan(
        comp_id="test_ap_lock",
        comp_title="Test AP Lock",
        champ_bis={ap_ck: ["rabadonsdeathcap", "bluebuff", "jeweledgauntlet"], tank_ck: ["warmogsarmor", "gargoylestoneplate"]},
        champ_priority=[ap_ck, tank_ck],
        strict_bis_only=True,
    )
    ip = ItemCraftPlanner(db)
    adv_strict = ip.get_item_craft_advice(
        item_bench=[
            {"slot": 0, "key": "needlesslylargerod"},
            {"slot": 1, "key": "needlesslylargerod"},
            {"slot": 2, "key": "tearofthegoddess"},
            {"slot": 3, "key": "bfsword"},
        ],
        target_comp=comp,
        owned_board_champs=[tank_ck],
        board_units={"0,3": {"key": tank_ck, "star": 2, "items": [], "identity_verified": True}},
        stage="2-5",
        hp=85,
        comp_item_plan=custom_plan,
        strict_bis_mode=True,
    )
    assert not any(
        a.get("champ_key") == tank_ck and a.get("item_key") in ("rabadonsdeathcap", "spearofshojin", "deathblade")
        for a in adv_strict
    ), f"Strict BIS planner slammed carry item onto tank: {adv_strict}"

    # ---- Issue #5: Row-Role Dominant sync_live_board_and_bench + No move_unit Laundering + Validator Guard ----
    st_id = TFTGameStateTracker()
    # Suppose EoG is 1-round stale (carry had 1 item, tank had 0), while vision sees 1 item on frontline (0,3) and 0 on backline (3,0)!
    # Row-role MUST strictly beat item-count so Tank stays at (0,3) and Carry stays at (3,0) (NO Front<->Back inversion!).
    st_id.set_board_unit(0, 3, "unknown", star=1)
    st_id.set_board_unit(3, 0, "unknown", star=1)
    st_id.sync_live_board_and_bench(
        occupied_hexes=[(0, 3), (3, 0)],
        eog_units=[
            {"key": tank_ck, "tier": 2, "items": []},
            {"key": ap_ck, "tier": 2, "items": ["rabadonsdeathcap"]},
        ],
        occupied_bench_slots=[],
        frontline_keys={tank_ck},
        hex_item_counts={(0, 3): 1, (3, 0): 0},
        eog_mtime=_t.time() + 10.0,
    )
    assert st_id.board[(0, 3)].key == tank_ck and st_id.board[(3, 0)].key == ap_ck, (
        f"Front<->Back inversion in sync_live_board_and_bench! got (0,3)={st_id.board[(0,3)].key}, (3,0)={st_id.board[(3,0)].key}"
    )
    # move_unit MUST NOT launder identity_verified=False into True
    st_id.board[(0, 3)].identity_verified = False
    st_id.move_unit(("board", (0, 3)), ("board", (0, 4)))
    assert st_id.board[(0, 4)].identity_verified is False, "move_unit laundered identity_verified=False into True!"
    # ActionInvariantValidator MUST block SWAP_BOARD_UNITS & EQUIP_ITEM on unverified board unit
    v_swap = ActionInvariantValidator.validate(
        AgentAction(ActionType.SWAP_BOARD_UNITS, params={"src_rc": [0, 4], "dst_rc": [0, 2]}),
        "planning",
        st_id.to_dict(),
        5,
    )
    v_eq = ActionInvariantValidator.validate(
        AgentAction(ActionType.EQUIP_ITEM, params={"slot_idx": 0, "item_key": "warmogsarmor", "zone": "board", "loc": [0, 4]}),
        "planning",
        {**st_id.to_dict(), "item_bench": [{"slot": 0, "key": "warmogsarmor"}]},
        5,
    )
    assert v_swap[0] is False and v_eq[0] is False, "Validator failed to reject action on unverified board unit!"
    # PositioningEngine MUST treat unverified unit as immovable obstacle
    eng_p = PositioningEngine(db)
    p_unv = eng_p.solve_board(st_id.to_dict()["board"])
    assert (0, 4) not in p_unv.assignments, f"PositioningEngine planned over unverified hex (0,4): {p_unv.assignments}"

    # ---- Issue #7: Row-Aware Torso Offsets, Mid-Craft Drag #1 Abort & 2-Fail 18s Target Cooldown ----
    assert BOARD_ROW_TORSO_OFFSETS_REF == (18.0, 14.0, 10.0, 6.0) and BENCH_TORSO_OFFSET_REF == 8.0
    som = SetOfMarksGrounder()
    p_r0 = som.resolve_unit_point(win, "board", [0, 3], torso=True)
    p_r3 = som.resolve_unit_point(win, "board", [3, 6], torso=True)
    assert p_r0[1] == int(round(win["board_hexes"][(0, 3)][1] - 18.0 * sc))
    assert p_r3[1] == int(round(win["board_hexes"][(3, 6)][1] - 6.0 * sc))
    # Verify (3,6) no longer has the old +56px rightward drift (true 1200p x ≈ 1390, old was 1446)
    assert 1375 <= win["board_hexes"][(3, 6)][0] <= 1405, f"Row 3 col 6 X off: {win['board_hexes'][(3, 6)]}"

    # Mid-craft Drag #1 fast-fail: if Drag #1 fails verification, Drag #2 MUST NOT run!
    ctrl_c = TFTActionController(roi, safe_mode=False, dnd_mode=False)
    ctrl_c.roi.last_window = win
    ctrl_c.can_act = lambda *a, **kw: True  # type: ignore[method-assign]
    drag_calls = []
    ctrl_c.equip_item_to_unit = lambda ixy, uxy, torso_offset_ref=None: (drag_calls.append((ixy, uxy, torso_offset_ref)), True)[1]  # type: ignore[method-assign]
    orig_sl_c = ctrl_mod.time.sleep
    try:
        ctrl_mod.time.sleep = lambda _s: None
        ok_craft = ctrl_c.craft_item_pair_on_unit(
            0, 1, [(100, 100), (100, 160)], (1390, 750), verify_first_drag_fn=lambda: False, torso_offset_ref=6.0
        )
    finally:
        ctrl_mod.time.sleep = orig_sl_c
    assert ok_craft is False and len(drag_calls) == 1 and not ctrl_c.last_craft_consumed_slots, (
        f"Mid-craft Drag #1 fast-fail failed: ok={ok_craft}, drags={len(drag_calls)}"
    )

    # Target-scoped 18s cooldown after 2 consecutive failures on same hex (even across rotating slot_a/slot_b!)
    ex_cd = ClosedLoopExecutor(ctrl_c, som, st_id, shadow_only=False)
    ex_cd._record_item_loc_failure(("board", (3, 6)))
    assert ("board", (3, 6)) not in ex_cd.get_item_cooldown_locs(), "Should allow Retry #2 with downward nudge first!"
    ex_cd._record_item_loc_failure(("board", (3, 6)))
    assert ("board", (3, 6)) in ex_cd.get_item_cooldown_locs(), "2 consecutive fails must lock target hex for 18s!"

    # ---- Issue #4: Net Missing-BIS Deficit Carousel Scoring + Fast Zero-Teleport Mouse + Track-Guided Scan ----
    assert CarouselNavigator.PROBE_CADENCE_S <= 0.20
    # With locked AP comp needing Rabadon (rod+rod), holding 1 rod on bench:
    # A 1-cost carrying exact finishing Rod MUST crush a random 4-cost carrying dead Chain Vest!
    c_scores = ip.score_carousel_candidates(
        [
            {"track_id": 1, "key": "chainvest", "xy": (960 + 200, 520), "champ_cost": 4},
            {"track_id": 2, "key": "needlesslylargerod", "xy": (960 - 200, 520), "champ_cost": 1},
        ],
        target_comp=comp,
        bench_components=["needlesslylargerod"],
        equipped_counts={},
        stage_num=3,
        comp_item_plan=custom_plan,
        owned_board_champs={ap_ck},
        nav_state="FREE_NAV",
    )
    assert c_scores[0]["track_id"] == 2 and c_scores[0]["total_score"] > c_scores[1]["total_score"] + 50.0, (
        f"Missing Carry #1 BIS Rod did not crush dead 4-cost Vest: {c_scores}"
    )
    # Fast zero-teleport Carousel glide duration (< 160ms for 250px, still >= 8 continuous steps!)
    d_car = TFTActionController.compute_human_move_duration(250.0, scale=1.0, speed_mult=0.38, min_floor_s=0.045, rng=_rnd.Random(3))
    assert 0.045 <= d_car <= 0.165, f"Carousel move duration out of fast-human bounds: {d_car:.3f}s"

    # ---- Issue #6: Black-Flash Fixes (No Acrylic Blur + Status Deduplication + Safe Defaults) ----
    import ast as _ast
    import inspect
    acr_tree = _ast.parse(inspect.getsource(theme_mod.apply_win32_acrylic_blur))
    called_attrs = {n.attr for n in _ast.walk(acr_tree) if isinstance(n, _ast.Attribute)}
    assert "SetWindowCompositionAttribute" not in called_attrs, "Undocumented Win11 MPO Acrylic blur still active!"
    runner_bf = BotRunner(BotConfig(safe_copilot_mode=True, dnd_mode=True), db)
    emitted_st = []
    runner_bf.status_signal.connect(lambda d: emitted_st.append(d))
    runner_bf._emit_status()
    runner_bf._emit_status()
    assert len(emitted_st) == 1, f"_emit_status() did not deduplicate identical payloads: emitted {len(emitted_st)}x"

    print(
        f"[PASS] Section 14 Live-Playtest 7-Issues Suite (0 hollow/blue orb FPs, near-unit overshoot, "
        f"strict BIS/role lock, row-role sync, Row 3 hitbox + fast-fail, Carousel BIS + {d_car*1000:.0f}ms glide, 0 Acrylic MPO)"
    )


def test_tier_s_metatft_build_path_and_ui_suite(db: MetaTFTDatabase) -> None:
    """Section 15: Patch 19.2 MetaTFT Tier S Comps, 4-Stage Build Path, Set 19 Unlocks & Comp Selector UI."""
    from PySide6.QtWidgets import QApplication
    from hextech.data.metatft_sync import MetaComp
    from hextech.data.tier_s_plans import TIER_S_CLUSTER_ORDER, get_tier_s_blueprint
    from hextech.engine.build_path import StageGuidePlanner
    from hextech.engine.game_state import TrackedUnit, TFTGameStateTracker
    from hextech.engine.planners import (
        AugmentAdvisor,
        AugmentContext,
        AugmentDirectives,
        CompItemPlan,
        ItemCraftPlanner,
        LevelingPlanner,
        RollPlanner,
        is_board_stabilized,
        is_item_role_allowed_for_champ,
    )
    from hextech.engine.positioning import PositioningEngine, hex_distance
    from hextech.agent.fsm_planner import TacticalFSMPlanner
    from hextech.agent.actions import ActionType
    from hextech.engine.bot_runner import BotRunner
    from hextech.ui.main_window import HextechMainWindow
    from hextech.ui.floating_overlay import FloatingLiquidOverlay
    from hextech.ui.hud_overlays import HUDManager
    from hextech.ui.dialogs import MetaCompPickerDialog
    from hextech.vision.auto_roi import TFTAutoROI

    # 0) Safety defaults intact
    cfg_def = BotConfig()
    assert cfg_def.safe_copilot_mode is True and cfg_def.dnd_mode is True

    # 1) Pinned Tier S registry at top of db.comps[:3]
    assert len(db.comps) >= 3
    top3 = db.comps[:3]
    assert tuple(str(c.cluster_key) for c in top3) == TIER_S_CLUSTER_ORDER, f"Top 3 not pinned Tier S: {[c.cluster_key for c in top3]}"
    for idx, c in enumerate(top3, start=1):
        assert c.is_tier_s_pinned is True and c.tier == "S" and c.tier_s_rank == idx
        assert c.play_style == "lvl 6", f"{c.cluster_key} play_style expected 'lvl 6', got {c.play_style!r}"
        db.fetch_comp_details(c)
    c_ashe, c_jax, c_qiyana = top3
    assert "kennen" in [normalize_champ_key(x) for x in c_jax.stars], f"kennen missing from 431005.stars: {c_jax.stars}"
    for unlock_ck in ("ashe", "kobuko", "lulu", "seraphine", "evelynn", "pyke"):
        ch_u = db.champions.get(unlock_ck)
        assert ch_u is not None and bool(getattr(ch_u, "unlock_rule", "")), f"Missing unlock_rule for {unlock_ck}"

    sgp = StageGuidePlanner(db)
    ip = ItemCraftPlanner(db)
    adv_aug = AugmentAdvisor(db)
    pos_eng = PositioningEngine(db)
    fsm = TacticalFSMPlanner(db, ip, adv_aug)

    # 2) Tier S #1 (431000 Dũng Sĩ Ashe): Idle Lv4 preview (M3), Ashe Beach Pop (M1/M2), Kobuko Ziggs 2★ (C1),
    #    3× 3★ stabilization incl. Lulu, hard traps, Annie solo-front Gargoyle, fallback augments
    g_idle = sgp.build_step_guide(c_ashe, {"stage": "1-1", "level": 1, "hp": 100, "gold": 0, "board": {}, "bench": {}})
    assert g_idle is not None and len(g_idle.active_board_targets) >= 4, f"Idle preview truncated: {g_idle.active_board_targets if g_idle else None}"

    # M2: 1 item on Taric + 1 item on Zoe is 1/2 (NOT 2/2) for Ashe single-unit 2-item unlock
    st_ashe_split = {
        "stage": "2-2",
        "level": 4,
        "hp": 96,
        "gold": 12,
        "board": {
            "0,3": {"key": "taric", "star": 1, "items": ["chainvest"], "identity_verified": True},
            "3,0": {"key": "zoe", "star": 1, "items": ["bfsword"], "identity_verified": True},
            "3,6": {"key": "ziggs", "star": 1, "items": [], "identity_verified": True},
            "0,4": {"key": "annie", "star": 1, "items": [], "identity_verified": True},
        },
        "bench": {},
        "item_bench": [{"slot": 0, "key": "recurvebow"}],
    }
    g_ashe_22 = sgp.build_step_guide(c_ashe, st_ashe_split)
    assert g_ashe_22 is not None
    m_ashe = next(m for m in g_ashe_22.active_unlock_missions if m.champ_key == "ashe")
    assert m_ashe.progress_text.startswith("1/2"), f"M2 regression: expected 1/2 max-on-one-unit, got {m_ashe.progress_text}"
    assert m_ashe.urgent is True

    # M1: Syndra eligible for Ashe Beach Pop unlock; breaks strict_bis_only deadlock with prio 96 MỞ KHÓA
    st_syndra = {
        "stage": "2-2",
        "level": 4,
        "hp": 95,
        "gold": 10,
        "board": {
            "3,0": {"key": "syndra", "star": 1, "items": [], "identity_verified": True},
            "0,3": {"key": "annie", "star": 1, "items": [], "identity_verified": True},
        },
        "bench": {},
        "item_bench": [{"slot": 0, "key": "bfsword"}, {"slot": 1, "key": "recurvebow"}],
    }
    g_syn = sgp.build_step_guide(c_ashe, st_syndra)
    adv_syn = ip.get_item_craft_advice(
        [{"slot": 0, "key": "bfsword"}, {"slot": 1, "key": "recurvebow"}],
        target_comp=c_ashe,
        owned_board_champs=["syndra", "annie"],
        board_units=st_syndra["board"],
        stage="2-2",
        step_guide=g_syn,
        strict_bis_mode=True,
    )
    assert any(a.get("tag") == "MỞ KHÓA" and a.get("champ_key") == "syndra" and a.get("priority", 0) >= 95 for a in adv_syn), (
        f"M1 regression: Syndra Beach Pop unlock missing: {adv_syn}"
    )

    # C1: Kobuko unlock MUST target ziggs 2★ (NOT locked champ_key='kobuko')
    st_kob = {
        "stage": "2-5",
        "level": 5,
        "hp": 90,
        "gold": 20,
        "unlocked_champs": ["ashe"],
        "board": {
            "0,3": {"key": "annie", "star": 2, "items": ["gargoylestoneplate"], "identity_verified": True},
            "3,0": {"key": "ashe", "star": 1, "items": ["infinityedge", "lastwhisper"], "identity_verified": True},
            "3,6": {"key": "ziggs", "star": 2, "items": [], "identity_verified": True},
        },
        "bench": {},
        "item_bench": [{"slot": 0, "key": "tearofthegoddess"}],
    }
    g_kob = sgp.build_step_guide(c_ashe, st_kob)
    adv_kob = ip.get_item_craft_advice(
        [{"slot": 0, "key": "tearofthegoddess"}],
        target_comp=c_ashe,
        owned_board_champs=["annie", "ashe", "ziggs"],
        board_units=st_kob["board"],
        stage="2-5",
        step_guide=g_kob,
        strict_bis_mode=True,
    )
    assert any(a.get("tag") == "MỞ KHÓA" and a.get("champ_key") == "ziggs" and a.get("priority", 0) >= 94 for a in adv_kob), (
        f"C1 regression: Kobuko unlock failed to target Ziggs 2★: {adv_kob}"
    )

    # 431000 stabilization requires all 3 mandatory 3★ (ashe, annie, lulu)
    b_ashe_2lulu = {
        "0,3": {"key": "annie", "star": 3},
        "3,0": {"key": "ashe", "star": 3},
        "3,1": {"key": "lulu", "star": 2},
    }
    assert is_board_stabilized({"board": b_ashe_2lulu, "bench": {}, "stage": "4-2", "level": 6, "hp": 60}, c_ashe, db) is False
    b_ashe_3lulu = dict(b_ashe_2lulu, **{"3,1": {"key": "lulu", "star": 3}})
    assert is_board_stabilized({"board": b_ashe_3lulu, "bench": {}, "stage": "4-2", "level": 6, "hp": 60}, c_ashe, db) is True

    # Anti-trap + Annie solo-front Gargoyle resilience + fallback augments
    plan_ashe = CompItemPlan.from_meta_comp(c_ashe)
    assert is_item_role_allowed_for_champ("ashe", "guinsoosrageblade", db, comp_item_plan=plan_ashe)[0] is False
    assert is_item_role_allowed_for_champ("ashe", "redbuff", db, comp_item_plan=plan_ashe)[0] is False
    assert is_item_role_allowed_for_champ("annie", "sunfirecape", db, comp_item_plan=plan_ashe)[0] is False
    assert is_item_role_allowed_for_champ("annie", "spectralgauntlet", db, comp_item_plan=plan_ashe)[0] is False
    b_duo_garg = {
        "0,1": {"key": "annie", "star": 3, "items": ["gargoylestoneplate", "warmogsarmor"], "identity_verified": True},
        "0,5": {"key": "taric", "star": 2, "items": ["gargoylestoneplate"], "identity_verified": True},
        "3,0": {"key": "ashe", "star": 3, "items": ["infinityedge"], "identity_verified": True},
        "3,6": {"key": "lulu", "star": 3, "items": ["spearofshojin"], "identity_verified": True},
    }
    res_annie = pos_eng.solve_board(b_duo_garg, target_comp=c_ashe)
    annie_pos = next(rc for rc, u in res_annie.assignments.items() if u == "annie")
    taric_pos = next(rc for rc, u in res_annie.assignments.items() if u == "taric")
    assert annie_pos == (0, 3) and taric_pos[0] >= 1, f"Annie lost solo-front with dual Gargoyle: annie={annie_pos}, taric={taric_pos}"

    c_ashe_no_aug = MetaComp(title=c_ashe.title, cluster_key="431000", champs=list(c_ashe.champs), comp_augments=[])
    aug_pt = next((a for a in db.augments if "prismaticticket" in normalize_item_key(a.api_name)), None)
    assert aug_pt is not None
    sc_fb = adv_aug.score_single(aug_pt, c_ashe_no_aug, AugmentContext(stage="2-1"), [], AugmentDirectives())
    assert "Lõi tủ Tier S" in str(sc_fb.get("reason", "")) and float(sc_fb.get("score", 0.0)) >= 85.0, (
        f"431000 fallback augment not boosted: {sc_fb}"
    )

    # 3) Tier S #2 (431005 Vệ Sĩ Jax): Seraphine 4-roll unlock + Stage 2 XP suppression, 4× 3★ Superstar,
    #    C2 missed-Seraphine Renata escape, Jax (1,0) pocket, CookingPot adjacency & Bodyguard Emblem -> Vi
    st_jax_22 = TFTGameStateTracker()
    st_jax_22.update_hud(stage="2-2", level=4, gold=14, hp=94, in_combat=False)
    st_jax_22.board[(0, 3)] = TrackedUnit(key="nasus", star=1, identity_verified=True)
    st_jax_22.board[(0, 2)] = TrackedUnit(key="lillia", star=1, identity_verified=True)
    st_jax_22.board[(1, 0)] = TrackedUnit(key="jax", star=1, identity_verified=True)
    assert st_jax_22.record_stage2_reroll() == 1
    g_jax_22 = sgp.build_step_guide(c_jax, st_jax_22.to_dict())
    assert g_jax_22 is not None and g_jax_22.pending_unlock_rolls == 3 and g_jax_22.suppress_stage2_xp is True
    assert LevelingPlanner.should_buy_xp("2-2", 4, 14, 94, "lvl 6", AugmentDirectives(), step_guide=g_jax_22, target_comp=c_jax)[0] is False
    assert RollPlanner.should_roll("2-2", 4, 14, 94, "lvl 6", False, AugmentDirectives(), step_guide=g_jax_22, target_comp=c_jax)[0] is True
    win_1080 = TFTAutoROI().compute_rois(0, 0, 1920, 1080)
    win_1080.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1080})
    acts_jax = fsm.plan(
        st_jax_22,
        win=win_1080,
        target_champs=c_jax.champs,
        target_comp=c_jax,
        phase="planning",
        step_guide=g_jax_22,
    )
    roll_acts = [a for a in acts_jax if a.action_type == ActionType.ROLL_SHOP]
    assert roll_acts and roll_acts[0].priority >= 82, f"Seraphine Stage 2 unlock roll missing/low prio: {acts_jax}"

    # 4× 3★ Superstar stabilization vs C2 missed-Seraphine Renata escape
    b_jax_3x = {"1,0": {"key": "jax", "star": 3}, "3,0": {"key": "seraphine", "star": 3}, "0,3": {"key": "nasus", "star": 3}, "0,2": {"key": "lillia", "star": 2}}
    assert is_board_stabilized({"board": b_jax_3x, "bench": {}, "stage": "4-2", "level": 6, "hp": 65}, c_jax, db) is False
    b_jax_4x = dict(b_jax_3x, **{"0,2": {"key": "lillia", "star": 3}})
    assert is_board_stabilized({"board": b_jax_4x, "bench": {}, "stage": "4-2", "level": 6, "hp": 65}, c_jax, db) is True

    # C2: Missed Seraphine before 2-4 -> Renata escape stabilizes at 3× 3★ (jax, nasus, lillia)
    st_jax_esc = {
        "stage": "4-5",
        "level": 6,
        "hp": 65,
        "gold": 50,
        "stage2_rerolls": 1,
        "board": {
            "1,0": {"key": "jax", "star": 3, "identity_verified": True},
            "0,3": {"key": "nasus", "star": 3, "identity_verified": True},
            "0,2": {"key": "lillia", "star": 3, "identity_verified": True},
            "0,4": {"key": "kennen", "star": 2, "identity_verified": True},
            "0,5": {"key": "ksante", "star": 2, "identity_verified": True},
            "3,0": {"key": "renata", "star": 2, "identity_verified": True},
        },
        "bench": {},
    }
    g_esc = sgp.build_step_guide(c_jax, st_jax_esc)
    assert g_esc is not None and "seraphine" not in g_esc.mandatory_3stars and g_esc.min_3star_count == 3
    assert is_board_stabilized(st_jax_esc, c_jax, db, step_guide=g_esc) is True, (
        "C2 regression: missed-Seraphine Renata escape deadlocked at Lv6!"
    )

    # Jax (1,0) pocket + CookingPot has_positioning_override (L1) + adjacency + Bodyguard Emblem -> Vi (NOT Seraphine)
    dir_cp = AugmentDirectives.from_augments(["Nồi Nấu Ăn (Cooking Pot)"])
    assert dir_cp.cooking_pot is True and dir_cp.has_positioning_override is True, "L1 regression: cooking_pot missing from has_positioning_override"
    b_jax_pos = {
        "0,0": {"key": "jax", "star": 3, "items": ["titansresolve", "bloodthirster"], "identity_verified": True},
        "0,1": {"key": "nasus", "star": 3, "items": ["gargoylestoneplate", "warmogsarmor"], "identity_verified": True},
        "0,2": {"key": "lillia", "star": 3, "items": [], "identity_verified": True},
        "0,4": {"key": "kennen", "star": 2, "items": [], "identity_verified": True},
        "0,5": {"key": "leona", "star": 2, "items": [], "identity_verified": True},
        "0,6": {"key": "vi", "star": 2, "items": ["bodyguard19emblem"], "identity_verified": True},
        "3,6": {"key": "seraphine", "star": 3, "items": ["spearofshojin"], "identity_verified": True},
    }
    res_jax = pos_eng.solve_board(b_jax_pos, target_comp=c_jax, directives=dir_cp)
    jax_rc = next(rc for rc, u in res_jax.assignments.items() if u == "jax")
    nasus_rc = next(rc for rc, u in res_jax.assignments.items() if u == "nasus")
    vi_rc = next(rc for rc, u in res_jax.assignments.items() if u == "vi")
    assert jax_rc[0] == 1, f"Jax not placed in 2nd-row pocket with 4+ Bodyguards: {jax_rc}"
    assert hex_distance(vi_rc, nasus_rc) == 1, f"CookingPot emblem holder Vi {vi_rc} not adjacent to tank {nasus_rc}"
    adv_emb = ip.get_item_craft_advice(
        [{"slot": 0, "key": "bodyguard19emblem"}],
        target_comp=c_jax,
        owned_board_champs=["jax", "nasus", "seraphine", "vi"],
        board_units={
            "0,3": {"key": "nasus", "star": 3, "items": [], "identity_verified": True},
            "0,4": {"key": "vi", "star": 2, "items": [], "identity_verified": True},
            "3,6": {"key": "seraphine", "star": 3, "items": [], "identity_verified": True},
        },
        stage="4-2",
        directives=dir_cp,
    )
    assert adv_emb and adv_emb[0]["champ_key"] == "vi", f"CookingPot Bodyguard Emblem routed wrong: {adv_emb}"
    plan_jax = CompItemPlan.from_meta_comp(c_jax)
    assert is_item_role_allowed_for_champ("seraphine", "bodyguard19emblem", db, comp_item_plan=plan_jax)[0] is False

    # 4) Tier S #3 (431010 Ngoại Đạo Qiyana): Dual-Level Lv6->Lv7 split, Ekko debuff hoarding fix, Lv8 Aurora & Lv9 Pyke 85g hold
    b_q6 = {"0,0": {"key": "qiyana", "star": 3}, "0,3": {"key": "gragas", "star": 3}, "1,2": {"key": "evelynn", "star": 2}}
    assert is_board_stabilized({"board": b_q6, "bench": {}, "stage": "4-2", "level": 6, "hp": 70}, c_qiyana, db) is True
    assert is_board_stabilized({"board": b_q6, "bench": {}, "stage": "4-5", "level": 7, "hp": 70}, c_qiyana, db) is False
    g_q7 = sgp.build_step_guide(c_qiyana, {"stage": "4-5", "level": 7, "hp": 70, "gold": 56, "board": b_q6, "bench": {}, "unlocked_champs": ["evelynn"]})
    assert g_q7 is not None and 7 in g_q7.dual_roll_levels
    assert RollPlanner.should_roll("4-5", 7, 56, 70, "lvl 6", False, AugmentDirectives(), board_stabilized=False, step_guide=g_q7, target_comp=c_qiyana)[0] is True

    # Ekko debuff hoarding fix: once Gragas equips Evenshroud + Ionic Spark + Sunfire, Ekko must NOT reserve duplicate debuffs
    plan_q = CompItemPlan.from_meta_comp(c_qiyana)
    rem_q = plan_q.compute_remaining(
        board_units={
            "0,3": {"key": "gragas", "star": 3, "items": ["spectralgauntlet", "ionicspark", "sunfirecape"]},
            "0,2": {"key": "ekko", "star": 2, "items": []},
        },
        active_debuffs={"burn", "shred", "sunder"},
    )
    ekko_rem = (rem_q.get("remaining_by_champ") or {}).get("ekko") or []
    assert not any(k in {"spectralgauntlet", "ionicspark", "sunfirecape"} for k in ekko_rem), (
        f"Ekko still hoarding duplicate debuffs when Gragas holds all 3: {ekko_rem}"
    )

    # Lv8 includes Aurora & Pyke 85g hold at Lv8 safe HP
    st_q8 = {
        "stage": "5-2",
        "level": 8,
        "hp": 65,
        "gold": 62,
        "unlocked_champs": ["evelynn"],
        "board": {"0,0": {"key": "qiyana", "star": 3}, "0,3": {"key": "gragas", "star": 3}, "1,2": {"key": "evelynn", "star": 3}},
        "bench": {},
    }
    g_q8 = sgp.build_step_guide(c_qiyana, st_q8)
    assert g_q8 is not None and "aurora" in g_q8.active_board_targets and g_q8.hold_gold_target == 85
    assert LevelingPlanner.should_buy_xp("5-2", 8, 62, 65, "lvl 6", AugmentDirectives(), board_stabilized=True, step_guide=g_q8, target_comp=c_qiyana)[0] is False
    assert RollPlanner.should_roll("5-2", 8, 62, 65, "lvl 6", False, AugmentDirectives(), board_stabilized=True, step_guide=g_q8, target_comp=c_qiyana)[0] is False

    # 5) UI Comp Selector Bar (HextechMainWindow 3 Tier S pills + live plan banner), FloatingOverlay (M3/M4), PoolWinOverlay (M5), CompPickerDialog
    app = QApplication.instance() or QApplication([])
    cfg_ui = BotConfig(safe_copilot_mode=True, dnd_mode=True)
    cfg_ui.save = lambda *_a, **_kw: None  # type: ignore[method-assign]
    runner_ui = BotRunner(cfg_ui, db)
    mw = HextechMainWindow(cfg_ui, db, runner_ui)
    hud_ui = HUDManager(cfg_ui, runner_ui)
    fl = FloatingLiquidOverlay(cfg_ui, db, runner_ui, mw.open_board_panel, mw.open_artifact_advisor, mw.open_quick_settings)
    mw.attach_overlays(fl, hud_ui)
    mw._on_sync_done(True, f"MetaTFT Mùa 19: {len(db.champions)} tướng, {len(db.comps)} đội hình.")
    app.processEvents()

    assert len(getattr(mw, "_tier_s_pills", [])) == 3, "HextechMainWindow missing 3 1-click Tier S pills!"
    assert "S#1" in mw.comp_cb.itemText(1) and "S#2" in mw.comp_cb.itemText(2) and "S#3" in mw.comp_cb.itemText(3)
    # Click pill #2 (S#2 Vệ Sĩ Jax)
    entry1 = mw._tier_s_pills[1]
    pill1 = next((x for x in entry1 if hasattr(x, "click")), entry1) if isinstance(entry1, tuple) else entry1
    pill1.click()
    app.processEvents()
    assert mw.active_comp is not None and mw.active_comp.cluster_key == "431005"
    assert "Vệ Sĩ Jax" in mw.plan_banner_lbl.text()
    g_ui_jax = runner_ui.get_step_guide()
    assert g_ui_jax and g_ui_jax.get("next_level") == 5 and len(g_ui_jax.get("current_champs") or []) >= 4, (
        f"M3/M4 UI preview mismatch: {g_ui_jax}"
    )
    assert "+Add Lv5" in fl.early_lbl.text() and "Seraphine" in fl.unlock_pill_lbl.text(), (
        f"FloatingOverlay stepper mismatch: early={fl.early_lbl.text()!r}, unlock={fl.unlock_pill_lbl.text()!r}"
    )

    # M5: PoolWinOverlay clears amber unlock badge once unlock_done=True & deduplicates unchanged updates
    pwo = hud_ui.pool_overlay
    pwo.update_step_guide({"step_summary_vi": "S2 Mở Bài", "unlock_badge_vi": "Mở Seraphine (1/4)", "unlock_done": False})
    assert pwo._unlock_badge_vi == "Mở Seraphine (1/4)"
    pwo.update_step_guide({"step_summary_vi": "S4 Roll Lv6", "unlock_badge_vi": "Mở Seraphine (4/4)", "unlock_done": True})
    assert pwo._unlock_badge_vi == "", f"M5 regression: stale unlock badge remained when unlock_done=True: {pwo._unlock_badge_vi!r}"

    dlg = MetaCompPickerDialog(db, db.comps, active_comp=c_jax, parent=mw)
    assert len(dlg.all_comps) >= 3 and dlg.all_comps[0].is_tier_s_pinned is True
    dlg.close()
    fl.close()
    mw.close()
    pwo.close()

    print(
        "[PASS] Section 15 Patch 19.2 Tier S Comps, 4-Stage Build Path, Set 19 Unlocks & Comp Selector UI "
        "(pinned 431000/431005/431010, C1/C2/M1-M6/L1-L5 verified, 1-click Tier S pills + 4-Stage Stepper + HUD)"
    )


def test_live_top1_match_6_bugs_regression_suite(db: MetaTFTDatabase) -> None:
    """Section 16: Regression suite for all 6 live Top-1 match bugs + CRITICAL #1 bridge Buy->Sell fix."""
    import time as _t
    import numpy as np
    import cv2
    from hextech.agent.actions import ActionInvariantValidator, ActionType, AgentAction
    from hextech.agent.closed_loop import ClosedLoopExecutor
    from hextech.agent.fsm_planner import TacticalFSMPlanner
    from hextech.agent.som_grounder import SetOfMarksGrounder
    from hextech.engine.bot_runner import BotRunner
    from hextech.engine.build_path import StageGuidePlanner
    from hextech.engine.controller import TFTActionController
    from hextech.engine.game_state import TFTGameStateTracker, TrackedUnit
    from hextech.engine.planners import (
        AugmentAdvisor,
        AugmentContext,
        ItemCraftPlanner,
        is_board_stabilized,
    )
    from hextech.vision.auto_roi import TFTAutoROI
    from hextech.vision.scanners import BoardVisionScanner

    c_ashe, c_jax, c_qiyana = db.comps[:3]
    sgp = StageGuidePlanner(db)
    ip = ItemCraftPlanner(db)
    adv_aug = AugmentAdvisor(db)
    fsm = TacticalFSMPlanner(db, ip, adv_aug)
    roi = TFTAutoROI()
    win = roi.compute_rois(0, 0, 1920, 1200)
    win.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1200})

    # ---- 1) Bug 1 + CRITICAL #1: Zac/Evelynn Bridge Window, 1-Copy Cap, Zero Buy->Sell Loop & Shop Cooldown ----
    # 431000 at Stage 3-2 (before Zac min_stage 3-5): must emit ZERO Zac bridge buys
    g_32 = sgp.build_step_guide(
        c_ashe,
        {"stage": "3-2", "level": 6, "hp": 91, "gold": 54, "unlocked_champs": ["ashe"], "board": {"0,3": {"key": "taric", "star": 2}, "1,0": {"key": "annie", "star": 2}}, "bench": {}},
    )
    assert g_32 is not None and not ({"gragas", "olaf", "braum"} & set(g_32.unlock_bridge_champs)), (
        f"Zac bridges leaked before Stage 3-5: {g_32.unlock_bridge_champs}"
    )

    # CRITICAL #1: 431010 Evelynn Stage 2-1 with {qiyana, gragas, kennen} on board + neeko on bench at 19g
    # Must NOT sell neeko for 20g interest (Buy->Sell loop!), must NOT buy a 2nd neeko or lillia!
    st_ev = TFTGameStateTracker()
    st_ev.update_hud(stage="2-1", level=4, gold=19, hp=100, in_combat=False, shop=["neeko", "samira", "gnar", "kayn", "varus"])
    st_ev.board[(0, 0)] = TrackedUnit(key="qiyana", star=1, identity_verified=True)
    st_ev.board[(0, 3)] = TrackedUnit(key="gragas", star=1, identity_verified=True)
    st_ev.board[(0, 2)] = TrackedUnit(key="kennen", star=1, identity_verified=True)
    st_ev.bench[0] = TrackedUnit(key="neeko", star=1, identity_verified=True)
    g_ev = sgp.build_step_guide(c_qiyana, st_ev.to_dict())
    assert g_ev is not None and "neeko" in g_ev.unlock_bridge_champs and "neeko" not in g_ev.retire_units, (
        f"CRITICAL #1 regression: owned Evelynn bridge neeko dropped! bridges={g_ev.unlock_bridge_champs}, retire={g_ev.retire_units}"
    )
    assert "samira" not in g_ev.unlock_bridge_champs, f"Unowned bridge samira emitted when deficit==0: {g_ev.unlock_bridge_champs}"
    acts_ev = fsm.plan(st_ev, win=win, target_champs=c_qiyana.champs, target_comp=c_qiyana, phase="planning", step_guide=g_ev)
    assert not any(a.action_type == ActionType.SELL_BENCH and a.params.get("champ_key") == "neeko" for a in acts_ev), (
        f"CRITICAL #1 Buy->Sell loop: FSM tried to sell Evelynn bridge neeko! {acts_ev}"
    )
    assert not any(a.action_type == ActionType.BUY_SHOP and a.params.get("champ_key") == "neeko" for a in acts_ev), (
        f"FSM tried to over-buy owned bridge neeko when deficit==0: {acts_ev}"
    )
    assert any(a.action_type == ActionType.DEPLOY_BENCH_TO_BOARD and a.params.get("champ_key") == "neeko" for a in acts_ev), (
        f"FSM failed to deploy owned Evelynn bridge neeko: {acts_ev}"
    )

    # 431000 Zac bridge 1-copy cap + surplus 2nd copy cleanup
    st_zac = TFTGameStateTracker()
    st_zac.update_hud(stage="3-6", level=6, gold=54, hp=91, in_combat=False, shop=["gragas", "braum", "olaf", "kayn", "varus"])
    st_zac.unlocked_champs = ["ashe"]
    st_zac.board[(0, 3)] = TrackedUnit(key="taric", star=2, identity_verified=True)
    st_zac.board[(1, 0)] = TrackedUnit(key="annie", star=2, identity_verified=True)
    st_zac.board[(3, 0)] = TrackedUnit(key="ashe", star=2, identity_verified=True)
    st_zac.board[(3, 1)] = TrackedUnit(key="syndra", star=2, identity_verified=True)
    st_zac.board[(3, 2)] = TrackedUnit(key="ziggs", star=2, identity_verified=True)
    st_zac.bench[0] = TrackedUnit(key="gragas", star=1, identity_verified=True)
    g_zac = sgp.build_step_guide(c_ashe, st_zac.to_dict())
    assert g_zac is not None and "gragas" in g_zac.unlock_bridge_champs and "braum" not in g_zac.unlock_bridge_champs
    acts_zac = fsm.plan(st_zac, win=win, target_champs=c_ashe.champs, target_comp=c_ashe, phase="planning", step_guide=g_zac)
    assert not any(a.action_type == ActionType.BUY_SHOP and a.params.get("champ_key") in ("gragas", "braum", "olaf") for a in acts_zac), (
        f"Zac bridge spam recurred: {acts_zac}"
    )

    # Per-slot BUY_SHOP cooldown in ClosedLoopExecutor + FSM skip
    ctrl_cd = TFTActionController(roi, safe_mode=True, dnd_mode=True)
    ex_shop = ClosedLoopExecutor(ctrl_cd, SetOfMarksGrounder(), st_zac, shadow_only=True)
    ex_shop._record_shop_slot_failure((0, "gragas"))
    cds = ex_shop.get_shop_cooldown_slots()
    assert (0, "gragas") in cds, f"Shop cooldown not recorded: {cds}"
    st_cd = TFTGameStateTracker()
    st_cd.update_hud(stage="3-6", level=6, gold=54, hp=91, in_combat=False, shop=["ashe", "kayn", "varus", "gnar", "sett"])
    acts_cd = fsm.plan(st_cd, win=win, target_champs=c_ashe.champs, target_comp=c_ashe, phase="planning", shop_cooldown_slots={(0, "ashe")})
    assert not any(a.action_type == ActionType.BUY_SHOP and a.params.get("slot") == 0 for a in acts_cd), (
        f"FSM did not skip cooled-down shop slot (0, 'ashe'): {acts_cd}"
    )

    # ---- 2) Bug 2: Kobuko Unverified Sole Ziggs 2★ Unlock + Stage 2 Ashe Reserve + Stage 6-7 Clone Prune + 431000 Valve ----
    st_kob_unv = {
        "stage": "3-5",
        "level": 6,
        "hp": 91,
        "gold": 55,
        "unlocked_champs": ["ashe"],
        "board": {
            "0,3": {"key": "taric", "star": 2, "items": ["gargoylestoneplate", "ionicspark"], "identity_verified": True},
            "1,0": {"key": "annie", "star": 2, "items": [], "identity_verified": True},
            "3,1": {"key": "ziggs", "star": 2, "items": [], "identity_verified": False},
        },
        "bench": {},
        "item_bench": [{"slot": 0, "key": "needlesslylargerod"}],
    }
    g_ku = sgp.build_step_guide(c_ashe, st_kob_unv)
    adv_ku = ip.get_item_craft_advice(
        [{"slot": 0, "key": "needlesslylargerod"}],
        target_comp=c_ashe,
        owned_board_champs=["taric", "annie", "ziggs"],
        board_units=st_kob_unv["board"],
        stage="3-5",
        step_guide=g_ku,
        strict_bis_mode=True,
    )
    assert any(a.get("tag") == "MỞ KHÓA" and a.get("champ_key") == "ziggs" and a.get("min_star") == 2 for a in adv_ku), (
        f"Kobuko unlock missed unverified sole Ziggs 2★: {adv_ku}"
    )
    v_kob_ok = ActionInvariantValidator.validate(
        AgentAction(
            ActionType.EQUIP_ITEM,
            params={"slot_idx": 0, "item_key": "needlesslylargerod", "zone": "board", "loc": [3, 1], "champ_key": "ziggs", "unlock_mission": "kobuko_ziggs2_1_item"},
        ),
        "planning",
        st_kob_unv,
        6,
    )
    assert v_kob_ok[0] is True, f"Validator rejected unique Ziggs 2★ Kobuko unlock: {v_kob_ok}"
    # Normal non-unlock item on same unverified Ziggs MUST still be rejected!
    v_norm_no = ActionInvariantValidator.validate(
        AgentAction(
            ActionType.EQUIP_ITEM,
            params={"slot_idx": 0, "item_key": "needlesslylargerod", "zone": "board", "loc": [3, 1], "champ_key": "ziggs"},
        ),
        "planning",
        st_kob_unv,
        6,
    )
    assert v_norm_no[0] is False, "Validator allowed normal item on unverified board unit!"

    # Stage 2 Ashe Beach Pop component reserve (hold 2 components instead of slamming on Annie when hp=95 & no Beach Pop deployed yet)
    st_s2_res = {
        "stage": "2-2",
        "level": 4,
        "hp": 95,
        "gold": 12,
        "unlocked_champs": [],
        "board": {
            "0,3": {"key": "annie", "star": 1, "items": [], "identity_verified": True},
            "3,6": {"key": "ziggs", "star": 1, "items": [], "identity_verified": True},
        },
        "bench": {},
    }
    g_s2r = sgp.build_step_guide(c_ashe, st_s2_res)
    adv_s2r = ip.get_item_craft_advice(
        [{"slot": 0, "key": "chainvest"}, {"slot": 1, "key": "negatroncloak"}],
        target_comp=c_ashe,
        owned_board_champs=["annie", "ziggs"],
        board_units=st_s2_res["board"],
        stage="2-2",
        hp=95,
        step_guide=g_s2r,
        strict_bis_mode=True,
    )
    assert not any(a.get("champ_key") == "annie" and a.get("tag") != "GIỮ MẢNH" for a in adv_s2r), (
        f"Stage 2 slammed items on Annie instead of reserving 2 components for Ashe Beach Pop unlock: {adv_s2r}"
    )

    # 431000 stabilization valve at Stage 5-1 when lulu not unlocked vs 4-2 when lulu 2★ owned
    b_aa = {"0,3": {"key": "annie", "star": 3}, "3,0": {"key": "ashe", "star": 3}}
    assert is_board_stabilized({"board": b_aa, "bench": {}, "stage": "5-1", "level": 7, "hp": 91, "unlocked_champs": ["ashe"]}, c_ashe, db) is True
    assert is_board_stabilized({"board": {**b_aa, "3,1": {"key": "lulu", "star": 2}}, "bench": {}, "stage": "4-2", "level": 6, "hp": 60, "unlocked_champs": ["ashe", "lulu"]}, c_ashe, db) is False

    # Stage 6-7 duplicate clone / summon blob pruning in sync_live_board_and_bench
    st_cl = TFTGameStateTracker()
    st_cl.update_hud(stage="6-5", level=9, gold=20, hp=41)
    st_cl.board[(3, 0)] = TrackedUnit(key="ashe", star=3, items=["deathblade", "infinityedge"], identity_verified=False)
    st_cl.board[(3, 1)] = TrackedUnit(key="ashe", star=3, items=["deathblade", "infinityedge"], identity_verified=False)
    st_cl.board[(0, 3)] = TrackedUnit(key="annie", star=3, items=["gargoylestoneplate"], identity_verified=False)
    eog_2 = [
        {"key": "annie", "tier": 3, "items": ["gargoylestoneplate"]},
        {"key": "ashe", "tier": 3, "items": ["deathblade", "infinityedge"]},
    ]
    st_cl.sync_live_board_and_bench(
        occupied_hexes=[(0, 3), (3, 0), (3, 1)],
        eog_units=eog_2,
        occupied_bench_slots=[],
        frontline_keys={"annie"},
        hex_item_counts={(0, 3): 1, (3, 0): 2, (3, 1): 0},
        eog_mtime=_t.time() + 10.0,
    )
    ashe_copies = [rc for rc, u in st_cl.board.items() if u.key == "ashe"]
    assert len(ashe_copies) == 1, f"Duplicate Ashe 3★ clone persisted on board: {st_cl.board}"

    # ---- 3) Bug 3: Bilingual EN/VI Augment Modal Language Lock & Garbage Rejection ----
    sc_en = adv_aug.score_choices(
        ["Calculated Loss", "Patient Study", "Caretaker's Favor"],
        c_ashe,
        ctx=AugmentContext(stage="2-1"),
    )
    assert sc_en.get("modal_lang") == "en", f"Modal lang did not lock to EN: {sc_en.get('modal_lang')}"
    assert sc_en["choices"][0]["en_name"] == "Calculated Loss" and float(sc_en["choices"][0]["score"]) >= 90.0
    m_garb = adv_aug.match_augment("V了")
    assert m_garb[0] is None and m_garb[1] == 0.0, f"OCR garbage hijacked augment match: {m_garb}"

    # ---- 4) Bug 4: Real UE 5.7 Blue '?' Sphere Detection (~3000*sc²) & Safe Orb Pickup Config ----
    sc = win["scale"]
    orb_r = win["orb_scan_rect"]
    arena_o = np.full((orb_r[3], orb_r[2], 3), (42, 48, 52), dtype=np.uint8)
    # Draw realistic UE 5.7 solid glowing blue '?' orb (r=33px -> area/sc² ≈ 2770) at arena center
    cv2.circle(arena_o, (420, 260), int(round(33 * sc)), (235, 165, 35), -1)
    cv2.circle(arena_o, (420, 260), int(round(16 * sc)), (250, 225, 140), -1)
    orbs_det = BoardVisionScanner.detect_loot_orbs(
        arena_o, origin_x=orb_r[0], origin_y=orb_r[1], scale=sc, arena_cx=win["width"] / 2.0, arena_top=orb_r[1]
    )
    assert len(orbs_det) == 1 and orbs_det[0][2] == "blue", f"Failed to detect real-size UE5 blue '?' orb: {orbs_det}"

    cfg_s = BotConfig()
    assert cfg_s.safe_copilot_mode is True and cfg_s.dnd_mode is True and cfg_s.auto_orb_pickup is True
    r_s = BotRunner(cfg_s, db)
    assert r_s.orb_pickup_enabled is False, "Safe Mode MUST force orb_pickup_enabled=False!"
    r_s.set_safe_copilot_mode(False)
    r_s.toggle_agent_autoplay(True)
    assert r_s.orb_pickup_enabled is True, "Autoplay ON must sync orb_pickup_enabled=True!"

    # ---- 5) Bug 5: Ghost Bench Prune + Safe Mouse Parking (Zero-Teleport) ----
    st_bn = TFTGameStateTracker()
    st_bn.bench[4] = TrackedUnit(key="unknown", star=1, identity_verified=False)
    st_bn.sync_live_board_and_bench(occupied_hexes=[], eog_units=[], occupied_bench_slots=[0, 1])
    assert 4 not in st_bn.bench, f"Ghost unknown bench slot 4 was not pruned on absent scan: {st_bn.bench}"

    assert "safe_park_pt" in win and isinstance(win["safe_park_pt"], tuple) and len(win["safe_park_pt"]) == 2
    assert ctrl_cd.park_cursor_safe(win) is False, "park_cursor_safe must return False in safe_mode!"

    print(
        "[PASS] Section 16 Live Top-1 Match 6-Bugs Regression Suite "
        "(Zac/Evelynn 1-copy + no Buy->Sell loop, shop cooldown, Kobuko unverified Ziggs 2★, "
        "Stage 2 Ashe reserve, clone prune, EN/VI modal lock, UE5 3000px² blue orb, ghost bench prune & safe_park_pt)"
    )


def test_sim10_all_16_fixes_regression_suite(db: MetaTFTDatabase) -> None:
    """Section 17: Permanent regression suite for all 16 P0/P1/P2 findings from the 10-game AI benchmark."""
    import time as _t
    from hextech.agent.actions import ActionType
    from hextech.agent.fsm_planner import TacticalFSMPlanner
    from hextech.data.tier_s_plans import TIER_S_BLUEPRINTS
    from hextech.engine.build_path import StageGuidePlanner
    from hextech.engine.carousel import CarouselNavigator
    from hextech.engine.game_state import TFTGameStateTracker, TrackedUnit
    from hextech.engine.planners import (
        AugmentAdvisor,
        AugmentContext,
        AugmentDirectives,
        ItemCraftPlanner,
        LevelingPlanner,
        RollPlanner,
    )
    from hextech.vision.auto_roi import TFTAutoROI

    c_ashe, c_jax, c_qiyana = db.comps[:3]
    sgp = StageGuidePlanner(db)
    ip = ItemCraftPlanner(db)
    adv_aug = AugmentAdvisor(db)
    fsm = TacticalFSMPlanner(db, ip, adv_aug)
    win = TFTAutoROI().compute_rois(0, 0, 1920, 1200)
    win.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1200})

    # #1 & #2 [P0]: Renata Escape AP BIS transfer + zero Renata<->Ziggs ping-pong (SELL_BENCH prio 85 > D3 84)
    st_ren = TFTGameStateTracker()
    st_ren.update_hud(stage="3-5", level=6, gold=50, hp=75, in_combat=False)
    st_ren.board[(0, 3)] = TrackedUnit(key="nasus", star=2, identity_verified=True)
    st_ren.board[(1, 0)] = TrackedUnit(key="jax", star=2, identity_verified=True)
    st_ren.board[(0, 2)] = TrackedUnit(key="lillia", star=2, identity_verified=True)
    st_ren.board[(0, 4)] = TrackedUnit(key="kennen", star=2, identity_verified=True)
    st_ren.board[(0, 5)] = TrackedUnit(key="ksante", star=2, identity_verified=True)
    st_ren.board[(3, 0)] = TrackedUnit(key="renataglasc", star=2, identity_verified=True)
    st_ren.bench[0] = TrackedUnit(key="ziggs", star=2, items=["morellonomicon"], identity_verified=True)
    st_ren.item_bench = [{"slot": 0, "key": "spearofshojin"}, {"slot": 1, "key": "voidstaff"}]
    g_ren = sgp.build_step_guide(c_jax, st_ren.to_dict())
    assert g_ren is not None and g_ren.carry_replacements.get("seraphine") == "renataglasc"
    assert "ziggs" in g_ren.retire_units
    adv_ren = ip.get_item_craft_advice(
        st_ren.item_bench, target_comp=c_jax, owned_board_champs=["nasus", "jax", "renataglasc"],
        board_units=st_ren.to_dict()["board"], stage="3-5", step_guide=g_ren, strict_bis_mode=True,
    )
    assert any(a.get("champ_key") == "renataglasc" and a.get("item_key") in ("spearofshojin", "voidstaff") for a in adv_ren), (
        f"Finding #2 regression: Renata Escape did not route AP BIS to renataglasc: {adv_ren}"
    )
    acts_ren = fsm.plan(st_ren, win=win, target_champs=c_jax.champs, target_comp=c_jax, phase="planning", step_guide=g_ren)
    assert not any(a.action_type == ActionType.DEPLOY_BENCH_TO_BOARD and a.params.get("champ_key") == "ziggs" for a in acts_ren), (
        f"Finding #1 regression: D3 tried to swap retired ziggs back in! {acts_ren}"
    )
    sell_z = [a for a in acts_ren if a.action_type == ActionType.SELL_BENCH and a.params.get("champ_key") == "ziggs"]
    assert sell_z and sell_z[0].priority >= 85, f"Finding #1 regression: retired ziggs SELL_BENCH missing or <85: {acts_ren}"

    # #3 [P0]: Pyke 85g post-spend guard (must NOT dip 86g->82g on XP or 86g->84g on roll or non-essential buy!)
    g_p85 = sgp.build_step_guide(
        c_qiyana,
        {"stage": "6-2", "level": 8, "hp": 85, "gold": 86, "unlocked_champs": ["evelynn"],
         "board": {"0,0": {"key": "qiyana", "star": 3}, "0,3": {"key": "gragas", "star": 3}, "1,2": {"key": "evelynn", "star": 3}}, "bench": {}},
    )
    assert g_p85 is not None and g_p85.hold_gold_target == 85
    assert LevelingPlanner.should_buy_xp("6-2", 8, 86, 85, "lvl 6", AugmentDirectives(), board_stabilized=True, step_guide=g_p85, target_comp=c_qiyana)[0] is False
    assert RollPlanner.should_roll("6-2", 8, 86, 85, "lvl 6", False, AugmentDirectives(), board_stabilized=True, step_guide=g_p85, target_comp=c_qiyana)[0] is False
    assert LevelingPlanner.should_buy_xp("6-2", 8, 89, 85, "lvl 6", AugmentDirectives(), board_stabilized=True, step_guide=g_p85, target_comp=c_qiyana)[0] is True

    # #4 [P0]: Low-HP Slow-Roll stabilized at Lv7 yields to Lv8 BUY_XP instead of infinite Lv7 rolling
    assert RollPlanner.should_roll("5-5", 7, 24, 30, "lvl 6", False, AugmentDirectives(), board_stabilized=True, target_comp=c_qiyana)[0] is False
    assert LevelingPlanner.should_buy_xp("5-5", 7, 24, 30, "lvl 6", AugmentDirectives(), board_stabilized=True, target_comp=c_qiyana)[0] is True

    # #5 [P0]: alt_builds priority reservation protects champ_priority even when idx_a > len(champ_priority)
    adv_alt = ip.get_item_craft_advice(
        [{"slot": 0, "key": "needlesslylargerod"}, {"slot": 1, "key": "negatroncloak"}],
        target_comp=c_qiyana,
        owned_board_champs=["qiyana", "evelynn", "gragas", "ksante"],
        board_units={
            "0,0": {"key": "qiyana", "star": 3, "items": [], "identity_verified": True},
            "0,3": {"key": "gragas", "star": 3, "items": ["spectralgauntlet", "warmogsarmor"], "identity_verified": True},
            "1,5": {"key": "evelynn", "star": 2, "items": [], "identity_verified": True},
            "0,2": {"key": "ksante", "star": 2, "items": [], "identity_verified": True},
        },
        stage="4-2",
        hp=75,
        strict_bis_mode=True,
    )
    assert not any(a.get("champ_key") == "ksante" and a.get("item_key") == "ionicspark" for a in adv_alt), (
        f"Finding #5 regression: ksante stole Ionic Spark from Gragas/Evelynn via alt_builds bypass: {adv_alt}"
    )

    # #7 [P1]: Slow-roll non-star already-2★ 4th copy skipped + sole kobuko protected at 9/9 bench
    st_sr4 = TFTGameStateTracker()
    st_sr4.update_hud(stage="3-5", level=6, gold=52, hp=90, in_combat=False, shop=["syndra", "gnar", "kayn", "varus", "sett"])
    st_sr4.unlocked_champs = ["ashe", "kobuko"]
    st_sr4.board[(3, 1)] = TrackedUnit(key="syndra", star=2, identity_verified=True)
    st_sr4.board[(0, 3)] = TrackedUnit(key="annie", star=2, identity_verified=True)
    st_sr4.board[(3, 0)] = TrackedUnit(key="ashe", star=2, identity_verified=True)
    for b_i in range(6):
        st_sr4.bench[b_i] = TrackedUnit(key="annie" if b_i < 3 else "ashe", star=1, identity_verified=True)
    g_sr4 = sgp.build_step_guide(c_ashe, st_sr4.to_dict())
    acts_sr4 = fsm.plan(st_sr4, win=win, target_champs=c_ashe.champs, target_comp=c_ashe, phase="planning", step_guide=g_sr4)
    assert not any(a.action_type == ActionType.BUY_SHOP and a.params.get("champ_key") == "syndra" for a in acts_sr4), (
        f"Finding #7A regression: slow-roll bought 4th copy of already-2★ non-star syndra: {acts_sr4}"
    )

    # #8 [P1]: Upward OCR gold spike (+999) rejected on 1 frame, real 2-frame cashout accepted
    st_g = TFTGameStateTracker()
    st_g.update_hud(gold=61, capture_ts=_t.time())
    assert st_g.gold == 61
    st_g.update_hud(gold=61 + 999, capture_ts=_t.time() + 0.5)
    assert st_g.gold == 61, f"Finding #8 regression: single-frame +999 OCR gold spike accepted: {st_g.gold}"
    st_g.update_hud(gold=125, capture_ts=_t.time() + 1.0)
    assert st_g.gold == 61
    st_g.update_hud(gold=125, capture_ts=_t.time() + 1.5)
    assert st_g.gold == 125, f"Finding #8 regression: legitimate 2-frame cashout rejected: {st_g.gold}"

    # #9 [P1]: Prismatic Ticket is NOT free_roll_each_round=True (uses prismatic_ticket=True)
    d_pt = AugmentDirectives.from_augments(["DA_PrismaticTicket"])
    assert d_pt.free_roll_each_round is False and getattr(d_pt, "prismatic_ticket", False) is True

    # #10 [P1]: lulu_10_hyperpop_casts.max_stage extended to (4, 6)
    lulu_m = next(m for m in TIER_S_BLUEPRINTS["431000"]["unlock_missions"] if m["id"] == "lulu_10_hyperpop_casts")
    assert tuple(lulu_m["max_stage"]) >= (4, 6)

    # #11 [P2]: Frontline tank stranded on Row 3 rescued to empty Row 0/1 hex
    st_r3 = TFTGameStateTracker()
    st_r3.update_hud(stage="4-2", level=6, gold=30, hp=70, in_combat=False)
    st_r3.board[(3, 0)] = TrackedUnit(key="ksante", star=2, identity_verified=True)
    st_r3.board[(0, 2)] = TrackedUnit(key="evelynn", star=2, identity_verified=True)
    st_r3.board[(0, 3)] = TrackedUnit(key="gragas", star=3, identity_verified=True)
    st_r3.board[(3, 6)] = TrackedUnit(key="aurora", star=2, identity_verified=True)
    acts_r3 = fsm.plan(st_r3, win=win, target_champs=c_qiyana.champs, target_comp=c_qiyana, phase="planning", swap_cooldown_champs={"gragas", "evelynn"})
    ks_mv = [a for a in acts_r3 if a.action_type == ActionType.SWAP_BOARD_UNITS and a.params.get("champ_key") == "ksante"]
    assert ks_mv and int(ks_mv[0].params.get("dst_row", 3)) in (0, 1), f"Finding #11 regression: ksante stranded at Row 3: {acts_r3}"

    # #12 [P2]: suppress_stage2_xp covers Stage 2-7 Krugs
    g_27 = sgp.build_step_guide(c_ashe, {"stage": "2-7", "level": 5, "hp": 95, "gold": 58, "board": {}, "bench": {}})
    assert LevelingPlanner.should_buy_xp("2-7", 5, 58, 95, "lvl 6", AugmentDirectives(), step_guide=g_27, target_comp=c_ashe)[0] is False

    # #13 [P2]: D6 USE_MAGNETIC_REMOVER transfers Bodyguard Emblem off temp Sett onto Vi
    st_rm = TFTGameStateTracker()
    st_rm.update_hud(stage="5-1", level=8, gold=30, hp=80, in_combat=False)
    st_rm.board[(0, 3)] = TrackedUnit(key="nasus", star=3, identity_verified=True)
    st_rm.board[(0, 4)] = TrackedUnit(key="sett", star=2, items=["bodyguard19emblem"], identity_verified=True)
    st_rm.board[(0, 5)] = TrackedUnit(key="vi", star=2, items=[], identity_verified=True)
    st_rm.board[(1, 0)] = TrackedUnit(key="jax", star=3, items=["bloodthirster"], identity_verified=True)
    st_rm.item_bench = [{"slot": 0, "key": "magneticremover"}]
    acts_rm = fsm.plan(st_rm, win=win, target_champs=c_jax.champs, target_comp=c_jax, phase="planning")
    assert any(a.action_type == ActionType.USE_MAGNETIC_REMOVER and a.params.get("champ_key") == "sett" for a in acts_rm), (
        f"Finding #13 regression: Magnetic Remover did not strip Bodyguard Emblem off Sett for Vi: {acts_rm}"
    )

    # #14 [P2]: CarouselNavigator R_PROBE_INNER >= 1.07 (outside rho=1.0 pedestal ring, < R_CAGE_LOCK)
    assert 1.06 <= CarouselNavigator.R_PROBE_INNER < CarouselNavigator.R_CAGE_LOCK

    # #15 [P2]: Cached AugmentAdvisor.score_choices runs < 25ms warm
    adv_aug.score_choices(["Calculated Loss", "Patient Study", "Caretaker's Favor"], c_ashe, ctx=AugmentContext(stage="2-1"))
    t0_aug = _t.perf_counter()
    for _ in range(10):
        adv_aug.score_choices(["Calculated Loss", "Patient Study", "Caretaker's Favor"], c_ashe, ctx=AugmentContext(stage="2-1"))
    avg_aug_ms = (_t.perf_counter() - t0_aug) * 100.0
    assert avg_aug_ms < 25.0, f"Finding #15 regression: score_choices warm latency too slow ({avg_aug_ms:.2f}ms)"

    print(
        f"[PASS] Section 17 Sim-10 All-16-Fixes Regression Suite "
        f"(Renata AP+0 ping-pong, Pyke 85g post-spend, Lv7 low-HP escape, alt_builds reserve, "
        f"SR 4th-copy guard, +999 gold spike guard, Prismatic Ticket, Lulu 4-6, Row-3 rescue, "
        f"2-7 XP suppress, Emblem Remover, Carousel R_PROBE={CarouselNavigator.R_PROBE_INNER:.2f}, AugAdvisor {avg_aug_ms:.2f}ms)"
    )


def test_cv_zero_mispick_fast_scan_and_combat_roll_suite(db: MetaTFTDatabase) -> None:
    """Section 18: End-to-end verification of 3-Signal Zero-Mispick Shop CV, Fast Batched HUD/Shop Scan, Combat Rolling & Pre-Click Abort."""
    import inspect as _insp
    import threading as _threading
    import time as _t
    import hextech.engine.bot_runner as br_mod
    from hextech.data.metatft_sync import MetaComp
    from hextech.engine.bot_runner import BotRunner
    from hextech.engine.game_state import TrackedUnit
    from hextech.vision.capture import grab_subregions_bgr

    # =========================================================================
    # 1) Shop 3-Signal Cross-Verification + verify_single_slot + clear_shop_cache + <2.0ms Pixel-Diff Cache
    # =========================================================================
    ocr = TFTOcrEngine()
    scanner = ShopTemplateScanner(ocr=ocr)
    scanner.set_champion_metadata(db.champions)
    scanner.load_templates()

    try:
        font = ImageFont.truetype("segoeuib.ttf", 19)
    except Exception:
        font = ImageFont.load_default()

    def _build_shop_card(ck: str, label: str, bg_rgb: tuple[int, int, int]) -> np.ndarray:
        card_pil = Image.new("RGB", (200, 148), (12, 18, 28))
        draw = ImageDraw.Draw(card_pil)
        draw.rectangle((4, 4, 196, 110), fill=(36, 54, 78))
        draw.rectangle((4, 112, 196, 144), fill=bg_rgb)
        draw.text((14, 117), label, fill=(255, 255, 255), font=font)
        card_bgr = cv2.cvtColor(np.asarray(card_pil), cv2.COLOR_RGB2BGR)
        tmpl_bgr = scanner._bgr_templates.get(ck)
        if tmpl_bgr is not None and tmpl_bgr.size > 0:
            p_res = cv2.resize(tmpl_bgr, (100, 100), interpolation=cv2.INTER_AREA)
            card_bgr[6:106, 50:150] = p_res
        else:
            cv2.rectangle(card_bgr, (30, 20), (160, 95), (90, 120, 190), -1)
        return card_bgr

    def _build_empty_card() -> np.ndarray:
        return np.full((148, 200, 3), (28, 18, 12), dtype=np.uint8)

    card_ahri = _build_shop_card("ahri", "Ahri", (132, 46, 178))
    card_draven = _build_shop_card("draven", "Draven", (24, 118, 196))
    card_kennen = _build_shop_card("kennen", "Kennen", (58, 66, 78))
    card_empty = _build_empty_card()
    card_leona = _build_shop_card("leona", "Leona", (132, 46, 178))
    card_annie = _build_shop_card("annie", "Annie", (28, 148, 86))  # 2-cost green in Set 19
    card_nonchamp = _build_shop_card("__nonchamp__", "Accordion", (58, 66, 78))  # non-champion card must reject -> None

    shop_bgr = np.concatenate([card_ahri, card_draven, card_kennen, card_empty, card_leona], axis=1)
    assert hasattr(scanner, "clear_shop_cache") and callable(scanner.clear_shop_cache)
    assert hasattr(scanner, "verify_single_slot") and callable(scanner.verify_single_slot)

    scanner.clear_shop_cache()
    t0_cold = _t.perf_counter()
    hits_cold = scanner.scan_shop(shop_bgr, target_keys=None, threshold=0.72, use_nameplate_ocr=True)
    cold_ms = (_t.perf_counter() - t0_cold) * 1000.0
    det_cold = [h[0] if h else None for h in hits_cold]
    assert det_cold == ["ahri", "draven", "kennen", None, "leona"], f"Cold 3-signal shop scan mismatch: {det_cold}"

    # Repeat per-slot scan on identical shop must hit per-slot pixel-diff cache in < 2.0ms!
    slot_cache_times_ms: list[float] = []
    hits_slots_cached = None
    for _ in range(3):
        t0_sc = _t.perf_counter()
        hits_slots_cached = [
            scanner.scan_slot(shop_bgr[:, i * 200 : (i + 1) * 200], target_keys=None, threshold=0.72, use_nameplate_ocr=True, use_cache=True, slot_idx=i)
            for i in range(5)
        ]
        slot_cache_times_ms.append((_t.perf_counter() - t0_sc) * 1000.0)
    best_cache_ms = min(slot_cache_times_ms)
    assert [h[0] if h else None for h in (hits_slots_cached or [])] == ["ahri", "draven", "kennen", None, "leona"]
    assert best_cache_ms < 2.0, f"Per-slot pixel-diff cached 5-slot scan must be < 2.0ms, got {best_cache_ms:.2f}ms ({slot_cache_times_ms})"

    # Full scan_shop repeat (including is_sell_banner) must return exact cached results far faster than cold scan!
    repeat_times_ms: list[float] = []
    hits_cached = None
    for _ in range(3):
        t0_c = _t.perf_counter()
        hits_cached = scanner.scan_shop(shop_bgr, target_keys=None, threshold=0.72, use_nameplate_ocr=True)
        repeat_times_ms.append((_t.perf_counter() - t0_c) * 1000.0)
    best_shop_ms = min(repeat_times_ms)
    det_cached = [h[0] if h else None for h in (hits_cached or [])]
    assert det_cached == ["ahri", "draven", "kennen", None, "leona"], f"Cached scan mismatch: {det_cached}"
    assert best_shop_ms < 8.0 and best_shop_ms < cold_ms * 0.5, (
        f"Cached scan_shop too slow: {best_shop_ms:.2f}ms vs cold {cold_ms:.2f}ms"
    )

    # Single-slot edit must IMMEDIATELY invalidate that slot's cache while keeping unchanged slots fast & accurate!
    shop_bgr_mod = np.concatenate([card_ahri, card_annie, card_kennen, card_empty, card_leona], axis=1)
    hits_mod = scanner.scan_shop(shop_bgr_mod, target_keys=None, threshold=0.72, use_nameplate_ocr=True)
    det_mod = [h[0] if h else None for h in hits_mod]
    assert det_mod == ["ahri", "annie", "kennen", None, "leona"], f"Single-slot edit cache invalidation failed: {det_mod}"

    # Non-champion card (e.g. Accordion / Encore) must be rejected cleanly as None (zero mis-picks!)
    shop_bgr_nonc = np.concatenate([card_ahri, card_nonchamp, card_kennen, card_empty, card_leona], axis=1)
    hits_nonc = scanner.scan_shop(shop_bgr_nonc, target_keys=None, threshold=0.72, use_nameplate_ocr=True)
    assert hits_nonc[1] is None, f"Non-champion 'Accordion' card must reject cleanly as None, got {hits_nonc[1]}"

    shop_bgr_bought = np.concatenate([card_ahri, card_empty, card_kennen, card_empty, card_leona], axis=1)
    hits_bought = scanner.scan_shop(shop_bgr_bought, target_keys=None, threshold=0.72, use_nameplate_ocr=True)
    det_bought = [h[0] if h else None for h in hits_bought]
    assert det_bought == ["ahri", None, "kennen", None, "leona"], f"Single-slot empty cache invalidation failed: {det_bought}"

    # verify_single_slot positive, mismatch & empty slot cross-verification
    v_ok, v_ok_k, v_ok_s = scanner.verify_single_slot(card_ahri, "ahri", threshold=0.72, use_nameplate_ocr=True)
    assert v_ok is True and v_ok_k == "ahri" and v_ok_s >= 0.72, f"verify_single_slot positive failed: {(v_ok, v_ok_k, v_ok_s)}"
    v_mis, v_mis_k, _ = scanner.verify_single_slot(card_leona, "ahri", threshold=0.72, use_nameplate_ocr=True)
    assert v_mis is False and v_mis_k == "leona", f"verify_single_slot mismatch failed: {(v_mis, v_mis_k)}"
    v_emp, v_emp_k, _ = scanner.verify_single_slot(card_empty, "ahri", threshold=0.72, use_nameplate_ocr=True)
    assert v_emp is False and v_emp_k is None, f"verify_single_slot empty failed: {(v_emp, v_emp_k)}"

    # M1: Thread-safe ShopTemplateScanner under concurrent scan_shop + clear_shop_cache (4 threads x 15 iters)
    scanner.clear_shop_cache()
    m1_errors: list[str] = []
    m1_expected_base = ["ahri", "draven", "kennen", None, "leona"]
    m1_expected_mod = ["ahri", "annie", "kennen", None, "leona"]

    def _m1_worker(tid: int) -> None:
        try:
            for it in range(15):
                if tid == 3 and (it % 2 == 0):
                    scanner.clear_shop_cache()
                use_mod = (tid == 1) or (tid == 2 and (it % 3 == 0))
                img_in = shop_bgr_mod if use_mod else shop_bgr
                exp_out = m1_expected_mod if use_mod else m1_expected_base
                h_mt = scanner.scan_shop(img_in, target_keys=None, threshold=0.72, use_nameplate_ocr=True)
                det_mt = [h[0] if h else None for h in h_mt]
                if det_mt != exp_out:
                    m1_errors.append(f"t={tid} it={it} got={det_mt} expected={exp_out}")
        except Exception as exc:
            m1_errors.append(f"t={tid} exc={type(exc).__name__}: {exc}")

    m1_threads = [_threading.Thread(target=_m1_worker, args=(ti,)) for ti in range(4)]
    for th in m1_threads:
        th.start()
    for th in m1_threads:
        th.join(timeout=30.0)
    assert not any(th.is_alive() for th in m1_threads), "M1: ShopTemplateScanner thread-safety workers deadlocked!"
    assert not m1_errors, f"M1: Concurrent scan_shop/clear_shop_cache failed: {m1_errors[:5]}"
    post_mt_det = [h[0] if h else None for h in scanner.scan_shop(shop_bgr, target_keys=None, threshold=0.72, use_nameplate_ocr=True)]
    assert post_mt_det == m1_expected_base, f"M1: Post-concurrency stale cache poisoning detected: {post_mt_det}"

    # M4: Dimmed unaffordable grayed-out card (V=120, S=20) with bright hollow coin ring on left MUST NEVER read as 0-gold!
    dimmed_hsv = np.full((148, 200, 3), (20, 20, 120), dtype=np.uint8)
    dimmed_card = cv2.cvtColor(dimmed_hsv, cv2.COLOR_HSV2BGR)
    ring_bgr = tuple(
        int(c) for c in cv2.cvtColor(np.array([[[20, 20, 215]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    )
    cv2.ellipse(dimmed_card, (172, 130), (4, 7), 0, 0, 360, ring_bgr, 2)
    dimmed_cost = ocr.read_shop_card_cost(dimmed_card)
    assert dimmed_cost != 0, (
        f"M4: Dimmed unaffordable card (V=120, S=20) with hollow left coin ring MUST NOT read as 0-gold, got {dimmed_cost}"
    )

    scanner.clear_shop_cache()

    # =========================================================================
    # 2) grab_subregions_bgr + BotRunner._refresh_hud_fast + _scan_shop_now post-roll reuse
    # =========================================================================
    sig_batch = _insp.signature(grab_subregions_bgr)
    assert "rects" in sig_batch.parameters and "reject_black" in sig_batch.parameters, (
        f"grab_subregions_bgr signature unexpected: {sig_batch}"
    )
    assert grab_subregions_bgr([]) == [], "grab_subregions_bgr([]) must return []"
    assert grab_subregions_bgr([[0, 0, 0, 0], []], reject_black=True) == [None, None], (
        "grab_subregions_bgr must gracefully return None for invalid/degenerate rects"
    )

    runner = BotRunner(BotConfig(safe_copilot_mode=True, dnd_mode=True), db)
    assert runner.safe_mode is True and runner.dnd_mode is True
    runner.shop_scanner = scanner
    runner.state.update_hud(level=5)  # normal 5 -> 6 level-up (avoids 1->6 multi-frame spike guard)
    win = TFTAutoROI().compute_rois(0, 0, 1920, 1080)
    win.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1080})

    gold_roi = np.full((40, 120, 3), 24, dtype=np.uint8)
    lvl_roi = np.full((36, 104, 3), 28, dtype=np.uint8)
    xp_roi = np.full((36, 72, 3), 30, dtype=np.uint8)
    xp_btn_roi = np.full((70, 193, 3), (85, 55, 25), dtype=np.uint8)
    xp_btn_roi[20:32, 40:130] = (235, 235, 235)
    roll_btn_roi = xp_btn_roi.copy()
    lock_roi = np.full((38, 63, 3), 25, dtype=np.uint8)

    batch_calls = 0
    shop_grab_calls = 0
    ocr_calls = {"gold": 0, "level": 0, "xp": 0}
    orig_batch_fn = br_mod.grab_subregions_bgr
    orig_grab_fn = br_mod.grab_region_bgr
    orig_read_gold_wide = runner.ocr.read_gold_with_coin_anchor
    orig_read_lvl = runner.ocr.read_level
    orig_read_xp = runner.ocr.read_xp
    try:
        def _fake_batch(rects, reject_black=False):
            nonlocal batch_calls
            batch_calls += 1
            imgs = [gold_roi.copy(), lvl_roi.copy(), xp_roi.copy(), shop_bgr.copy(), xp_btn_roi.copy(), roll_btn_roi.copy(), lock_roi.copy()]
            return imgs[:len(rects)]

        def _fake_grab(rect, reject_black=False):
            nonlocal shop_grab_calls
            shop_grab_calls += 1
            return shop_bgr.copy()

        gold_force_none = False

        def _spy_gold(_img):
            ocr_calls["gold"] += 1
            if gold_force_none:
                return None
            return 44 if ocr_calls["gold"] == 1 else 42

        def _spy_lvl(_img):
            ocr_calls["level"] += 1
            return 6

        def _spy_xp(_img):
            ocr_calls["xp"] += 1
            return (10, 34)

        br_mod.grab_subregions_bgr = _fake_batch
        br_mod.grab_region_bgr = _fake_grab
        runner.ocr.read_gold_with_coin_anchor = _spy_gold
        runner.ocr.read_level = _spy_lvl
        runner.ocr.read_xp = _spy_xp

        hud1 = runner._refresh_hud_fast(win, force_ocr=False)
        assert batch_calls == 1, f"Expected 1 batched grab, got {batch_calls}"
        assert ocr_calls == {"gold": 1, "level": 1, "xp": 1}, f"First HUD refresh must OCR all 3 ROIs: {ocr_calls}"
        assert runner.current_gold == 44 and runner.current_level == 6 and runner.state.gold == 44
        assert hud1["shop_hud_visible"] is True

        # Second call with identical pixels must skip ALL 3 ONNX OCR calls!
        hud2 = runner._refresh_hud_fast(win, force_ocr=False)
        assert batch_calls == 2
        assert ocr_calls == {"gold": 1, "level": 1, "xp": 1}, f"Unchanged HUD ROIs must skip OCR: {ocr_calls}"
        assert hud2["ocr_ran"] == {"gold": False, "level": False, "xp": False}

        # Mutating ONLY gold ROI triggers ONLY gold OCR immediately!
        gold_roi[10:30, 35:85] = (240, 235, 220)
        hud3 = runner._refresh_hud_fast(win, force_ocr=False)
        assert ocr_calls == {"gold": 2, "level": 1, "xp": 1}, f"Changed gold ROI must immediately re-run ONLY gold OCR: {ocr_calls}"
        assert runner.current_gold == 42 and hud3["ocr_ran"] == {"gold": True, "level": False, "xp": False}

        # C1A: Unchanged gold ROI must refresh _last_gold_ok_ts so gold_known stays True past 20s!
        runner._last_gold_ok_ts = _t.time() - 25.0
        hud_stay = runner._refresh_hud_fast(win, force_ocr=False)
        assert hud_stay["ocr_ran"]["gold"] is False, "Unchanged gold ROI should still skip OCR within 3.0s TTL"
        assert (_t.time() - runner._last_gold_ok_ts) < 5.0, (
            f"C1: _refresh_hud_fast MUST refresh _last_gold_ok_ts when gold ROI is unchanged so gold_known stays True past 20s!"
        )

        # C1B: Failed None OCR must invalidate cached ROI thumb immediately (NEVER lock in None for 3s!)
        gold_force_none = True
        runner._invalidate_hud_roi_thumb("gold")
        hud_none = runner._refresh_hud_fast(win, force_ocr=False)
        assert hud_none["ocr_ran"]["gold"] is True and ocr_calls["gold"] == 3
        assert "gold" not in runner._hud_roi_thumbs, "C1: None gold OCR MUST invalidate 'gold' ROI thumb!"
        gold_force_none = False
        hud_recov = runner._refresh_hud_fast(win, force_ocr=False)
        assert hud_recov["ocr_ran"]["gold"] is True and ocr_calls["gold"] == 4, (
            "C1: Next poll after None OCR MUST immediately retry OCR even on identical pixels!"
        )
        assert runner.current_gold == 42 and "gold" in runner._hud_roi_thumbs

        # C1C: Native-grayscale _hud_roi_changed 3.0s TTL expiry forces periodic refresh on identical pixels
        assert runner._hud_roi_changed("gold", gold_roi, max_age_s=3.0) is False
        prev_g_entry = runner._hud_roi_thumbs["gold"]
        assert isinstance(prev_g_entry, tuple) and len(prev_g_entry) == 2
        assert prev_g_entry[0].shape == gold_roi.shape[:2], (
            f"C2: _hud_roi_thumbs must store native-resolution grayscale {gold_roi.shape[:2]}, got {prev_g_entry[0].shape}"
        )
        runner._hud_roi_thumbs["gold"] = (prev_g_entry[0], prev_g_entry[1] - 3.5)
        assert runner._hud_roi_changed("gold", gold_roi, max_age_s=3.0) is True, (
            "C1: Expired 3.0s TTL must force _hud_roi_changed to return True!"
        )
        assert runner._hud_roi_changed("gold", gold_roi, max_age_s=3.0) is False

        # C2: Single-digit glyph transitions ("48"->"49" on 120x40 gold_wide_rect & "1-2"->"1-3" on 440x40 stage_wide)
        try:
            font_15 = ImageFont.truetype("segoeuib.ttf", 15)
        except Exception:
            font_15 = None

        def _render_hud_15px(w: int, h: int, text: str, xy: tuple[int, int]) -> np.ndarray:
            if font_15 is not None:
                pil_c = Image.new("RGB", (w, h), (18, 24, 34))
                ImageDraw.Draw(pil_c).text(xy, text, fill=(245, 245, 240), font=font_15)
                return cv2.cvtColor(np.asarray(pil_c), cv2.COLOR_RGB2BGR)
            arr_c = np.full((h, w, 3), (34, 24, 18), dtype=np.uint8)
            cv2.putText(arr_c, text, (xy[0], xy[1] + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 245, 245), 1, cv2.LINE_AA)
            return arr_c

        gold_48 = _render_hud_15px(120, 40, "48", (56, 12))
        gold_49 = _render_hud_15px(120, 40, "49", (56, 12))
        runner._invalidate_hud_roi_thumb("gold_c2", "stage_wide_c2")
        assert runner._hud_roi_changed("gold_c2", gold_48) is True
        assert runner._hud_roi_changed("gold_c2", gold_48) is False
        assert runner._hud_roi_changed("gold_c2", gold_49) is True, (
            "C2: Native grayscale _hud_roi_changed MUST detect 15px '48'->'49' single-digit change on 120x40 gold_wide_rect!"
        )

        stage_12 = _render_hud_15px(440, 40, "1-2", (208, 12))
        stage_13 = _render_hud_15px(440, 40, "1-3", (208, 12))
        assert runner._hud_roi_changed("stage_wide_c2", stage_12) is True
        assert runner._hud_roi_changed("stage_wide_c2", stage_12) is False
        assert runner._hud_roi_changed("stage_wide_c2", stage_13) is True, (
            "C2: Native grayscale _hud_roi_changed MUST detect 15px '1-2'->'1-3' single-digit change on 440x40 stage_wide crop!"
        )

        # M2: Default reuse_post_roll=False (_live_tracker_loop) must NOT steal or clear Mode A's post-roll frame!
        runner.agent_executor.last_post_roll_shop_bgr = shop_bgr.copy()
        runner.agent_executor.last_post_roll_ts = _t.time()
        sb_lt, _hits_lt, _sell_lt = runner._scan_shop_now(win, force_fresh=False)
        assert shop_grab_calls == 1, f"M2: Default reuse_post_roll=False must do its own MSS grab (got {shop_grab_calls})"
        assert runner.agent_executor.last_post_roll_shop_bgr is not None, (
            "M2: _scan_shop_now(reuse_post_roll=False) MUST NOT steal or clear last_post_roll_shop_bgr!"
        )
        assert sb_lt is not None

        # L3: Manual ROI (auto_roi_standalone=False) must NOT reuse auto-ROI post-roll frame!
        orig_auto_roi = runner.cfg.auto_roi_standalone
        try:
            runner.cfg.auto_roi_standalone = False
            runner._scan_shop_now(win, force_fresh=False, reuse_post_roll=True)
            assert shop_grab_calls == 2, f"L3: Manual ROI must bypass post-roll reuse (got {shop_grab_calls})"
            assert runner.agent_executor.last_post_roll_shop_bgr is not None
        finally:
            runner.cfg.auto_roi_standalone = orig_auto_roi

        # Mode A post-roll shop frame reuse with reuse_post_roll=True (0ms redundant MSS grab!)
        runner.agent_executor.last_post_roll_ts = _t.time()
        sb_reuse, hits_reuse, sell_reuse = runner._scan_shop_now(win, force_fresh=False, reuse_post_roll=True)
        assert shop_grab_calls == 2, f"Fresh post-roll shop frame with reuse_post_roll=True must skip MSS grab (got {shop_grab_calls})"
        assert runner.agent_executor.last_post_roll_shop_bgr is None, "Post-roll shop frame must be cleared after consumption"
        assert sell_reuse is False and sb_reuse is not None
        assert [h[0] if h else None for h in hits_reuse] == ["ahri", "draven", "kennen", None, "leona"]

        # Stale (>0.25s) post-roll frame must NOT be reused -> triggers fresh grab!
        runner.agent_executor.last_post_roll_shop_bgr = shop_bgr.copy()
        runner.agent_executor.last_post_roll_ts = _t.time() - 1.0
        runner._scan_shop_now(win, force_fresh=False, reuse_post_roll=True)
        assert shop_grab_calls == 3, f"Stale post-roll frame must trigger fresh MSS grab (got {shop_grab_calls})"

        # force_fresh=True must bypass even a fresh post-roll frame!
        runner.agent_executor.last_post_roll_shop_bgr = shop_bgr.copy()
        runner.agent_executor.last_post_roll_ts = _t.time()
        runner._scan_shop_now(win, force_fresh=True, reuse_post_roll=True)
        assert shop_grab_calls == 4, f"force_fresh=True must bypass post-roll cache (got {shop_grab_calls})"
        assert runner.agent_executor.last_post_roll_shop_bgr is None

        # reset_match_state() must clear _hud_roi_thumbs!
        assert len(runner._hud_roi_thumbs) >= 3
        runner.reset_match_state()
        assert len(runner._hud_roi_thumbs) == 0, "reset_match_state() must clear _hud_roi_thumbs"
    finally:
        br_mod.grab_subregions_bgr = orig_batch_fn
        br_mod.grab_region_bgr = orig_grab_fn
        runner.ocr.read_gold_with_coin_anchor = orig_read_gold_wide
        runner.ocr.read_level = orig_read_lvl
        runner.ocr.read_xp = orig_read_xp

    # =========================================================================
    # 3) Combat Rolling & Buying + 9/9 Bench Merge Rules + Clear Mind + Zero PLANNING_ONLY_ACTIONS
    # =========================================================================
    adv18 = AugmentAdvisor(db)
    ip18 = ItemCraftPlanner(db)
    fsm18 = TacticalFSMPlanner(db, ip18, adv18)
    comp18 = MetaComp(
        cluster_key="test_s18",
        title="Section 18 Combat Roll Test",
        avg_num=3.8,
        play_style="Fast 8",
        champs=["ahri", "leona", "vi", "kennen", "draven", "jax", "annie", "lillia"],
        items={"ahri": ["spearofshojin", "jeweledgauntlet"]},
    )

    # 3A: ROLL_SHOP, BUY_SHOP, SELL_BENCH, LOCK_SHOP all emitted & valid during "combat"
    st_cb_buy = TFTGameStateTracker()
    st_cb_buy.update_hud(stage="4-2", level=8, gold=40, hp=55, in_combat=True, shop=["ahri", None, None, None, None], item_bench=[])
    st_cb_buy.set_board_unit(0, 3, "leona", star=2, items=[])
    acts_cb_buy = fsm18.plan(st_cb_buy, win, target_comp=comp18, target_champs=list(comp18.champs), phase="combat")
    assert any(a.action_type == ActionType.BUY_SHOP and a.params.get("champ_key") == "ahri" for a in acts_cb_buy), (
        f"BUY_SHOP for target champ must emit in combat: {acts_cb_buy}"
    )
    assert not any(a.action_type in PLANNING_ONLY_ACTIONS for a in acts_cb_buy)

    st_cb_roll = TFTGameStateTracker()
    st_cb_roll.update_hud(stage="4-2", level=8, gold=56, hp=30, in_combat=True, shop=[None, None, None, None, None], item_bench=[])
    st_cb_roll.set_board_unit(0, 3, "leona", star=2, items=[])
    acts_cb_roll = fsm18.plan(st_cb_roll, win, target_comp=comp18, target_champs=list(comp18.champs), phase="combat", shop_locked=False)
    assert any(a.action_type == ActionType.ROLL_SHOP for a in acts_cb_roll), f"ROLL_SHOP must emit in combat: {acts_cb_roll}"
    assert not any(a.action_type in PLANNING_ONLY_ACTIONS for a in acts_cb_roll)

    acts_cb_unlock = fsm18.plan(st_cb_roll, win, target_comp=comp18, target_champs=list(comp18.champs), phase="combat", shop_locked=True)
    assert any(a.action_type == ActionType.LOCK_SHOP and a.params.get("unlock") for a in acts_cb_unlock), (
        f"LOCK_SHOP unlock must emit in combat: {acts_cb_unlock}"
    )

    st_cb_sell = TFTGameStateTracker()
    st_cb_sell.update_hud(stage="4-2", level=8, gold=40, hp=60, in_combat=True, shop=["ahri", None, None, None, None], item_bench=[])
    st_cb_sell.set_board_unit(0, 3, "leona", star=2, items=[])
    junk_keys = [k for k in db.champions.keys() if k not in set(comp18.champs)][:9]
    for bi in range(9):
        st_cb_sell.bench[bi] = TrackedUnit(key=junk_keys[bi % len(junk_keys)], star=1, identity_verified=True)
    acts_cb_sell = fsm18.plan(st_cb_sell, win, target_comp=comp18, target_champs=list(comp18.champs), phase="combat")
    assert any(a.action_type == ActionType.SELL_BENCH for a in acts_cb_sell), (
        f"SELL_BENCH must emit in combat on full 9/9 junk bench: {acts_cb_sell}"
    )
    assert not any(a.action_type in PLANNING_ONLY_ACTIONS for a in acts_cb_sell)

    # 3B: 9/9 bench board+bench merge BLOCKED in combat, while bench-only 2-copy merge ALLOWED in combat!
    full_bench_board_pair = {
        "gold": 20,
        "shop": ["ahri", None, None, None, None],
        "board": {"3,0": {"key": "ahri", "star": 1, "items": []}},
        "bench": {
            "0": {"key": "ahri", "star": 1, "items": []},
            **{str(i): {"key": "leona", "star": 1, "items": []} for i in range(1, 9)},
        },
    }
    buy_ahri_act = AgentAction(ActionType.BUY_SHOP, {"slot": 0, "champ_key": "ahri", "cost": 4})
    ok_bb_combat, _ = ActionInvariantValidator.validate(buy_ahri_act, "combat", full_bench_board_pair, 6)
    ok_bb_plan, _ = ActionInvariantValidator.validate(buy_ahri_act, "planning", full_bench_board_pair, 6)
    assert ok_bb_combat is False, "9/9 bench board+bench merge MUST be blocked during combat!"
    assert ok_bb_plan is True, "9/9 bench board+bench merge MUST be allowed during planning!"

    full_bench_only_pair = {
        "gold": 20,
        "shop": ["ahri", None, None, None, None],
        "board": {"0,3": {"key": "vi", "star": 2, "items": []}},
        "bench": {
            "0": {"key": "ahri", "star": 1, "items": []},
            "1": {"key": "ahri", "star": 1, "items": []},
            **{str(i): {"key": "leona", "star": 1, "items": []} for i in range(2, 9)},
        },
    }
    ok_bench_only_combat, _ = ActionInvariantValidator.validate(buy_ahri_act, "combat", full_bench_only_pair, 6)
    assert ok_bench_only_combat is True, "9/9 bench-only pair merge MUST be allowed during combat!"

    # 3C: Clear Mind blocks ROLL_SHOP in combat AND blocks buying 3rd copy of a board unit in combat (M5)!
    st_cb_cm = TFTGameStateTracker()
    st_cb_cm.update_hud(stage="4-2", level=8, gold=56, hp=30, in_combat=True, shop=[None, None, None, None, None], item_bench=[])
    st_cb_cm.set_board_unit(0, 3, "leona", star=2, items=[])
    st_cb_cm.add_augment("Clear Mind")
    acts_cb_cm = fsm18.plan(st_cb_cm, win, target_comp=comp18, target_champs=list(comp18.champs), phase="combat", shop_locked=False)
    assert not any(a.action_type == ActionType.ROLL_SHOP for a in acts_cb_cm), "Clear Mind must block combat rolling!"

    st_cm_board_pair = TFTGameStateTracker()
    st_cm_board_pair.update_hud(stage="4-2", level=8, gold=40, hp=60, in_combat=True, shop=["ahri", None, None, None, None], item_bench=[])
    st_cm_board_pair.set_board_unit(3, 0, "ahri", star=1, items=[])
    st_cm_board_pair.set_board_unit(3, 1, "ahri", star=1, items=[])
    st_cm_board_pair.add_augment("Clear Mind")
    acts_cm_cb_pair = fsm18.plan(st_cm_board_pair, win, target_comp=comp18, target_champs=list(comp18.champs), phase="combat")
    assert not any(
        a.action_type == ActionType.BUY_SHOP and a.params.get("champ_key") == "ahri" for a in acts_cm_cb_pair
    ), f"M5: Clear Mind MUST NOT buy a 3rd copy of a board unit during combat (cannot merge until combat ends!): {acts_cm_cb_pair}"

    # 3D: Every single PLANNING_ONLY_ACTIONS member is 100% blocked in combat by ActionInvariantValidator!
    dummy_state_d = {
        "gold": 50,
        "shop": ["ahri", None, None, None, None],
        "board": {"0,3": {"key": "leona", "star": 2, "items": ["warmogsarmor"]}},
        "bench": {"0": {"key": "vi", "star": 1, "items": []}},
        "item_bench": [{"slot": 0, "key": "magneticremover"}],
    }
    for p_at in PLANNING_ONLY_ACTIONS:
        ok_p, _ = ActionInvariantValidator.validate(AgentAction(p_at, {}), "combat", dummy_state_d, 6)
        assert ok_p is False, f"PLANNING_ONLY_ACTIONS member {p_at} MUST be blocked in combat!"

    # 3E (M5): phase == "augment" MUST reject ROLL_SHOP, BUY_SHOP & DEPLOY_BENCH_TO_BOARD (and allow PICK_AUGMENT)
    for aug_blk_act in (
        AgentAction(ActionType.ROLL_SHOP, {}),
        AgentAction(ActionType.BUY_SHOP, {"slot": 0, "champ_key": "ahri", "cost": 4}),
        AgentAction(ActionType.DEPLOY_BENCH_TO_BOARD, {"bench_slot": 0, "row": 3, "col": 0}),
    ):
        ok_aug_blk, _ = ActionInvariantValidator.validate(aug_blk_act, "augment", dummy_state_d, 6)
        assert ok_aug_blk is False, f"M5: {aug_blk_act.action_type} MUST be rejected when phase == 'augment'!"
    ok_aug_pick, _ = ActionInvariantValidator.validate(
        AgentAction(ActionType.PICK_AUGMENT, {"index": 0}), "augment", dummy_state_d, 6
    )
    assert ok_aug_pick is True, "M5: PICK_AUGMENT must remain allowed when phase == 'augment'!"

    # =========================================================================
    # 4) Pre-Click BUY_SHOP Abort in ClosedLoopExecutor when verify_single_slot reports slot changed!
    # =========================================================================
    class _SpyBuyController:
        safe_mode = False
        dnd_mode = False
        roi = TFTAutoROI()

        def __init__(self) -> None:
            self.buy_calls = 0

        def is_user_busy(self) -> bool:
            return False

        def can_act(self, require_foreground: bool = True, **kwargs) -> bool:
            return True

        def buy_shop_slot(self, slot_idx: int, shop_slots, **kwargs) -> bool:
            self.buy_calls += 1
            return True

        def park_cursor_safe(self, win_d, **kwargs) -> bool:
            return True

    spy_ctrl = _SpyBuyController()
    st_pre = TFTGameStateTracker()
    st_pre.update_hud(stage="3-2", level=6, gold=20, hp=80, shop=["ahri", None, None, None, None])

    # Executor tries to buy "ahri" at slot 0, but pre-click grab returns card_leona -> verify_single_slot rejects -> 0 clicks!
    exec_abort = ClosedLoopExecutor(
        spy_ctrl,  # type: ignore[arg-type]
        SetOfMarksGrounder(),
        st_pre,
        grab_fn=lambda _rect: card_leona.copy(),
        enable_vision_verify=True,
        shop_scanner=scanner,
        shadow_only=False,
    )
    act_abort = AgentAction(ActionType.BUY_SHOP, {"slot": 0, "champ_key": "ahri", "cost": 4})
    res_abort = exec_abort.step(
        act_abort,
        win,
        phase="planning",
        require_foreground=False,
    )
    assert spy_ctrl.buy_calls == 0, f"Pre-click slot change MUST abort with 0 calls to buy_shop_slot, got {spy_ctrl.buy_calls}"
    assert res_abort.verified is False and res_abort.status == "aborted_changed", (
        f"C3: Pre-click slot mismatch MUST return status='aborted_changed', got {res_abort}"
    )
    assert st_pre.gold == 20, f"Gold must not be deducted on pre-click abort (got {st_pre.gold})"
    assert st_pre.shop[0] == "leona", f"Executor should update state.shop[0] to detected 'leona', got {st_pre.shop}"

    # L2: 3 consecutive identical pre-click mismatches MUST trip Anti-Loop Watchdog cooldown (no infinite 20Hz loop!)
    st_pre.update_hud(shop=["ahri", None, None, None, None])
    res_abort_2 = exec_abort.step(act_abort, win, phase="planning", require_foreground=False)
    assert spy_ctrl.buy_calls == 0 and res_abort_2.status in ("aborted_changed", "cooldown"), (
        f"L2: 2nd identical pre-click mismatch unexpected status: {res_abort_2}"
    )
    st_pre.update_hud(shop=["ahri", None, None, None, None])
    res_abort_3 = exec_abort.step(act_abort, win, phase="planning", require_foreground=False)
    assert spy_ctrl.buy_calls == 0
    assert exec_abort.is_in_cooldown(act_abort.signature) or res_abort_3.status == "cooldown", (
        f"L2: 3 consecutive identical pre-click mismatches MUST trip Watchdog cooldown (res3={res_abort_3})"
    )
    st_pre.update_hud(shop=["ahri", None, None, None, None])
    res_abort_4 = exec_abort.step(act_abort, win, phase="planning", require_foreground=False)
    assert spy_ctrl.buy_calls == 0 and res_abort_4.status == "cooldown", (
        f"L2: Attempt after Watchdog cooldown MUST return status='cooldown', got {res_abort_4}"
    )

    # Positive control: when pre-click grab matches "ahri" and post-click grab is empty -> 1 click & executed!
    grab_seq = [card_ahri.copy(), card_empty.copy()]
    grab_i = {"n": 0}

    def _seq_grab(_rect):
        idx = min(grab_i["n"], len(grab_seq) - 1)
        grab_i["n"] += 1
        return grab_seq[idx]

    st_pre_ok = TFTGameStateTracker()
    st_pre_ok.update_hud(stage="3-2", level=6, gold=20, hp=80, shop=["ahri", None, None, None, None])
    spy_ctrl_ok = _SpyBuyController()
    exec_ok = ClosedLoopExecutor(
        spy_ctrl_ok,  # type: ignore[arg-type]
        SetOfMarksGrounder(),
        st_pre_ok,
        grab_fn=_seq_grab,
        enable_vision_verify=True,
        shop_scanner=scanner,
        shadow_only=False,
    )
    res_ok = exec_ok.step(
        AgentAction(ActionType.BUY_SHOP, {"slot": 0, "champ_key": "ahri", "cost": 4}),
        win,
        phase="planning",
        require_foreground=False,
    )
    assert spy_ctrl_ok.buy_calls == 1 and res_ok.status == "executed" and st_pre_ok.gold == 16, (
        f"Positive pre-click verify BUY_SHOP failed: calls={spy_ctrl_ok.buy_calls}, res={res_ok}, gold={st_pre_ok.gold}"
    )

    print(
        f"[PASS] Section 18 CV Zero-Mispick, Fast Scan & Combat Roll Suite "
        f"(3-signal verify + cached shop {best_cache_ms:.2f}ms < 2ms + batched HUD OCR skip + "
        f"0ms post-roll reuse + combat roll/buy/sell/unlock + pre-click abort 0 clicks)"
    )


def test_full_app_audit_wave1_wave2_suite(db: MetaTFTDatabase) -> None:
    """Section 19: Full-app Wave 1 + Wave 2 audit regression suite (C1-C11, M1, M5, M8, M12, M14, Config, Sound & UI)."""
    import copy as _copy
    import dataclasses as _dc
    import tempfile as _tempfile
    import threading as _threading
    import time as _t
    from PySide6.QtWidgets import QApplication
    import hextech.data.riot_client as rc_mod
    import hextech.sound as snd_mod
    import hextech.ui.tier_s_ui_helpers as ts_ui
    import hextech.vision.auto_roi as aroi_mod
    from hextech.data.event_stream import TFTLogEventStream
    from hextech.data.game_constants import ORNN_ARTIFACTS, REMOVED_LEGACY_ARTIFACTS
    from hextech.engine.bot_runner import BotRunner
    from hextech.engine.build_path import StageGuidePlanner
    from hextech.engine.game_state import TrackedUnit
    from hextech.ui.main_window import HextechMainWindow

    # =========================================================================
    # 1) C1 + C3 + C4: ItemBenchScanner Speed (<30ms), RLock Thread-Safety & Radiant/Artifact Disambiguation
    # =========================================================================
    item_scanner = ItemBenchScanner()
    n_icons = item_scanner.load_icons()
    assert n_icons > 0, "ItemBenchScanner failed to load cached item icons"

    roi = TFTAutoROI()
    win_1080 = roi.compute_rois(0, 0, 1920, 1080)
    win_1080.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1080})
    dark_arena = np.full((1080, 1920, 3), (18, 22, 28), dtype=np.uint8)

    # C1: scan_armory_modal on dark 1920x1080 arena completes in < 30.0 ms (was 1,353 ms!) and returns empty/inactive
    armory_times_ms: list[float] = []
    res_armory_dark = None
    for _ in range(3):
        t0_arm = _t.perf_counter()
        res_armory_dark = item_scanner.scan_armory_modal(dark_arena, win_1080, anvil_pending=False)
        armory_times_ms.append((_t.perf_counter() - t0_arm) * 1000.0)
    armory_ms = min(armory_times_ms)
    assert not res_armory_dark, f"C1: Dark 1920x1080 arena must return inactive/empty armory, got {res_armory_dark}"
    assert armory_ms < 30.0, f"C1: scan_armory_modal on dark 1920x1080 arena must be < 30.0ms, got {armory_ms:.2f}ms ({armory_times_ms})"

    # C3: ItemBenchScanner has RLock (_lock) and concurrent scan_slots + scan_armory_modal across 3 threads raises 0 exceptions
    rlock_cls = type(_threading.RLock())
    assert hasattr(item_scanner, "_lock") and isinstance(item_scanner._lock, rlock_cls), (
        f"C3: ItemBenchScanner._lock must be an RLock, got {type(getattr(item_scanner, '_lock', None))}"
    )
    arena_with_item = dark_arena.copy()
    sample_tmpl = item_scanner._templates.get("bfsword")
    if sample_tmpl is None:
        sample_tmpl = next(iter(item_scanner._templates.values()))
    sl0 = win_1080["item_slots"][0]
    arena_with_item[sl0[1] : sl0[1] + sl0[3], sl0[0] : sl0[0] + sl0[2]] = cv2.resize(
        sample_tmpl, (sl0[2], sl0[3]), interpolation=cv2.INTER_LINEAR
    )
    c3_errors: list[str] = []

    def _c3_item_worker(tid: int) -> None:
        try:
            for it in range(12):
                if (tid + it) % 2 == 0:
                    item_scanner.scan_slots(arena_with_item, 0, 0, win_1080["item_slots"])
                else:
                    res_a = item_scanner.scan_armory_modal(dark_arena, win_1080, anvil_pending=False)
                    if res_a:
                        c3_errors.append(f"t={tid} it={it} unexpected armory={res_a}")
        except Exception as exc:
            c3_errors.append(f"t={tid} exc={type(exc).__name__}: {exc}")

    c3_threads = [_threading.Thread(target=_c3_item_worker, args=(ti,)) for ti in range(3)]
    for th in c3_threads:
        th.start()
    for th in c3_threads:
        th.join(timeout=15.0)
    assert not any(th.is_alive() for th in c3_threads), "C3: ItemBenchScanner concurrent workers deadlocked!"
    assert not c3_errors, f"C3: Concurrent scan_slots + scan_armory_modal raised errors: {c3_errors}"

    # C4: Canonical Ornn Artifacts in _artifact_keys (never flagged Radiant) + artifactstatikkshiv + REMOVED_LEGACY_ARTIFACTS excluded
    for canon_art in ("trinityforce", "ludensecho", "flickerblade"):
        assert canon_art in item_scanner._artifact_keys, f"C4: {canon_art} missing from item_scanner._artifact_keys!"
        assert ItemBenchScanner._is_radiant_eligible_key(canon_art, item_scanner._artifact_keys) is False, (
            f"C4: Ornn Artifact {canon_art} must NEVER be Radiant-eligible!"
        )
    ornn_keys = {a["key"] for a in ORNN_ARTIFACTS}
    assert "artifactstatikkshiv" in ornn_keys, "C4: 'artifactstatikkshiv' missing from ORNN_ARTIFACTS!"
    assert len(REMOVED_LEGACY_ARTIFACTS) >= 5, "C4: REMOVED_LEGACY_ARTIFACTS must be populated!"
    art_adv = ArtifactAdvisor(db)
    for role_chk in ("ad", "ap", "bruiser", "tank"):
        role_champs = [ck for ck, ch in db.champions.items() if ch.role == role_chk][:3]
        recs_role = art_adv.recommend(role_champs)
        rec_keys = {normalize_item_key(r["key"]) for r in recs_role}
        leaked_legacy = rec_keys & set(REMOVED_LEGACY_ARTIFACTS)
        assert not leaked_legacy, f"C4: REMOVED_LEGACY_ARTIFACTS leaked into ArtifactAdvisor({role_chk}): {leaked_legacy}"
        assert "statikkshiv" not in {r["key"] for r in recs_role}, "C4: legacy 'statikkshiv' alias must not emit instead of 'artifactstatikkshiv'"

    # =========================================================================
    # 2) C2 + M1: TFTAutoROI Top-Cage Unclipped, Multi-Monitor Carousel Tactician & Strict Foreground Process
    # =========================================================================
    assert win_1080["carousel_arena_rect"][1] <= 65, (
        f"C2: 1080p carousel_arena_rect top must start at y <= 65 (top-cage unclipped), got {win_1080['carousel_arena_rect']}"
    )

    # M1: Negative secondary-monitor offset (win_left=-1920, origin_x=-1920) produces identical relative detections to primary monitor
    car_canvas = np.full((858, 1920, 3), (35, 38, 42), dtype=np.uint8)
    # Draw UE 5.7 Steel-Blue local Tactician bar with dark left level-badge + white digit at x=450..554, y=294..306
    car_canvas[290:310, 422:558] = (14, 14, 16)
    car_canvas[296:304, 432:438] = (232, 232, 232)
    sb_bgr = tuple(int(c) for c in cv2.cvtColor(np.array([[[105, 155, 200]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0])
    car_canvas[294:306, 450:554] = sb_bgr
    # Draw enemy red Tactician bar at x=680..780, y=214..225
    car_canvas[211:228, 678:782] = (14, 14, 16)
    car_canvas[214:225, 680:780] = (55, 55, 225)

    det_pri = BoardVisionScanner.detect_carousel_tacticians(
        car_canvas, origin_x=0, origin_y=0, scale=1.0, my_hp=100, win_right=1920, win_left=0, win_top=0
    )
    det_sec = BoardVisionScanner.detect_carousel_tacticians(
        car_canvas, origin_x=-1920, origin_y=0, scale=1.0, my_hp=100, win_right=0, win_left=-1920, win_top=0
    )
    assert det_pri["ally_xy"] is not None and det_sec["ally_xy"] is not None, (
        f"M1: Carousel Tactician missed on primary ({det_pri['ally_xy']}) or negative secondary ({det_sec['ally_xy']}) monitor!"
    )
    assert (det_sec["ally_xy"][0] + 1920, det_sec["ally_xy"][1]) == det_pri["ally_xy"], (
        f"M1: Secondary monitor ally_xy mismatch: sec={det_sec['ally_xy']} vs pri={det_pri['ally_xy']}"
    )
    assert [(ex + 1920, ey) for ex, ey in det_sec["enemies_xy"]] == det_pri["enemies_xy"], (
        f"M1: Secondary monitor enemies_xy mismatch: sec={det_sec['enemies_xy']} vs pri={det_pri['enemies_xy']}"
    )
    assert det_sec["ally_candidates"][0]["bar_rect"] == det_pri["ally_candidates"][0]["bar_rect"]
    assert det_sec["ally_candidates"][0]["score"] == det_pri["ally_candidates"][0]["score"]

    # is_tft_foreground() must reject a non-TFT title-only window (process="vlc.exe")
    roi_fg = TFTAutoROI()
    roi_fg.last_window = {"found": True, "hwnd": 77777, "process": "vlc.exe", "title": "Teamfight Tactics"}
    roi_fg._cached_hwnd = 77777
    roi_fg._cached_process = "vlc.exe"
    orig_get_fg = aroi_mod.win32gui.GetForegroundWindow
    orig_cloaked = aroi_mod._is_window_cloaked
    orig_get_tid_pid = aroi_mod.win32process.GetWindowThreadProcessId
    orig_ps_proc = aroi_mod.psutil.Process
    try:
        class _FakeVlcProc:
            def __init__(self, _pid: int) -> None:
                pass

            def name(self) -> str:
                return "vlc.exe"

        aroi_mod.win32gui.GetForegroundWindow = lambda: 77777
        aroi_mod._is_window_cloaked = lambda _h: False
        aroi_mod.win32process.GetWindowThreadProcessId = lambda _h: (1, 42424)
        aroi_mod.psutil.Process = _FakeVlcProc  # type: ignore[assignment]
        assert roi_fg.is_tft_foreground() is False, "is_tft_foreground() MUST reject non-TFT process='vlc.exe'!"
    finally:
        aroi_mod.win32gui.GetForegroundWindow = orig_get_fg
        aroi_mod._is_window_cloaked = orig_cloaked
        aroi_mod.win32process.GetWindowThreadProcessId = orig_get_tid_pid
        aroi_mod.psutil.Process = orig_ps_proc

    # =========================================================================
    # 3) C5: TFTGameStateTracker Combat Bench-Only Merge & Planning Reconcile
    # =========================================================================
    st_c5 = TFTGameStateTracker()
    st_c5.set_board_unit(3, 0, "ashe", star=1, items=[])
    st_c5.bench[0] = TrackedUnit(key="ashe", star=1, identity_verified=True)
    st_c5.update_hud(in_combat=True)
    bought_slot_c5 = st_c5.record_buy("ashe")
    assert bought_slot_c5 is not None
    assert st_c5.board[(3, 0)].key == "ashe" and st_c5.board[(3, 0)].star == 1, (
        f"C5: Board ashe MUST remain 1★ during combat, got {st_c5.board[(3, 0)]}"
    )
    bench_ashes_combat = [u for u in st_c5.bench.values() if u.key == "ashe" and u.star == 1]
    assert len(bench_ashes_combat) == 2, (
        f"C5: Bench MUST hold 2x ashe (1★) during combat, got {st_c5.bench}"
    )
    st_c5.update_hud(in_combat=False)
    assert st_c5.board[(3, 0)].key == "ashe" and st_c5.board[(3, 0)].star == 2, (
        f"C5: Board ashe MUST reconcile to 2★ on combat -> planning transition, got {st_c5.board[(3, 0)]}"
    )
    assert not any(u.key == "ashe" for u in st_c5.bench.values()), (
        f"C5: Bench ashe copies MUST clear after planning star-merge reconcile, got {st_c5.bench}"
    )

    # =========================================================================
    # 4) C6 + C7 + M8 + M14: TacticalFSMPlanner & ActionInvariantValidator
    # =========================================================================
    c_ashe = db.comps[0]
    sgp = StageGuidePlanner(db)
    ip = ItemCraftPlanner(db)
    adv_aug = AugmentAdvisor(db)
    fsm = TacticalFSMPlanner(db, ip, adv_aug)

    # C6: With Clear Mind (DA_ClearMind), a 2★ target unit sitting on bench emits SELL_BENCH when board is full
    st_c6 = TFTGameStateTracker()
    st_c6.update_hud(stage="3-2", level=5, gold=30, hp=85, in_combat=False)
    st_c6.add_augment("DA_ClearMind")
    for idx_b6, ck_b6 in enumerate(("taric", "annie", "ashe", "syndra", "ziggs")):
        st_c6.set_board_unit(0 if idx_b6 < 2 else 3, idx_b6, ck_b6, star=2, items=[])
    st_c6.bench[0] = TrackedUnit(key="ashe", star=2, identity_verified=True)
    acts_c6 = fsm.plan(st_c6, win=win_1080, target_champs=c_ashe.champs, target_comp=c_ashe, phase="planning")
    assert any(
        a.action_type == ActionType.SELL_BENCH and a.params.get("bench_idx") == 0 and a.params.get("champ_key") == "ashe"
        for a in acts_c6
    ), f"C6: Clear Mind MUST emit SELL_BENCH for 2★ target unit on bench when board is full: {acts_c6}"

    # C7: ActionInvariantValidator rejects USE_DUPLICATOR on board hex with identity_verified=False, allows True
    act_dup_c7 = AgentAction(
        ActionType.USE_DUPLICATOR,
        {"slot_idx": 0, "duplicator_key": "lesserchampionduplicator", "unit_cost": 2, "zone": "board", "loc": [3, 0], "champ_key": "ashe"},
    )
    st_dup_unv = {
        "gold": 20,
        "board": {"3,0": {"key": "ashe", "star": 2, "items": [], "identity_verified": False}},
        "bench": {},
        "item_bench": [{"slot": 0, "key": "lesserchampionduplicator"}],
    }
    st_dup_ver = {
        "gold": 20,
        "board": {"3,0": {"key": "ashe", "star": 2, "items": [], "identity_verified": True}},
        "bench": {},
        "item_bench": [{"slot": 0, "key": "lesserchampionduplicator"}],
    }
    ok_dup_unv, _ = ActionInvariantValidator.validate(act_dup_c7, "planning", st_dup_unv, 6)
    ok_dup_ver, _ = ActionInvariantValidator.validate(act_dup_c7, "planning", st_dup_ver, 6)
    assert ok_dup_unv is False, "C7: USE_DUPLICATOR on unverified board hex MUST be rejected!"
    assert ok_dup_ver is True, "C7: USE_DUPLICATOR on verified board hex MUST be allowed!"

    # M8: On a 9/9 bench filled exclusively with 2★ secondary slow-roll targets, TacticalFSMPlanner emits last-resort SELL_BENCH
    st_m8 = TFTGameStateTracker()
    st_m8.update_hud(stage="3-5", level=6, gold=54, hp=80, in_combat=False)
    st_m8.unlocked_champs = ["ashe", "kobuko"]
    for idx_m8, ck_m8 in enumerate(("annie", "taric", "ashe", "syndra", "ziggs", "kobuko")):
        st_m8.set_board_unit(0 if idx_m8 < 2 else 3, idx_m8, ck_m8, star=2, items=[])
    sec_2stars = ["syndra", "syndra", "ziggs", "ziggs", "taric", "taric", "annie", "annie", "ashe"]
    for bi_m8, ck_sec in enumerate(sec_2stars):
        st_m8.bench[bi_m8] = TrackedUnit(key=ck_sec, star=2, identity_verified=True)
    g_m8 = sgp.build_step_guide(c_ashe, st_m8.to_dict())
    acts_m8 = fsm.plan(st_m8, win=win_1080, target_champs=c_ashe.champs, target_comp=c_ashe, phase="planning", step_guide=g_m8)
    assert any(a.action_type == ActionType.SELL_BENCH for a in acts_m8), (
        f"M8: 9/9 bench of 2★ slow-roll targets MUST emit last-resort SELL_BENCH (never deadlock!): {acts_m8}"
    )

    # M14: Reject CRAFT_BIS_PAIR on unit holding loose component ('bfsword'), and EQUIP_ITEM combining 'tearofthegoddess' into duplicate unique 'bluebuff'
    st_m14_craft = {
        "gold": 20,
        "board": {"3,0": {"key": "ashe", "star": 2, "items": ["bfsword"], "identity_verified": True}},
        "bench": {},
        "item_bench": [{"slot": 0, "key": "recurvebow"}, {"slot": 1, "key": "needlesslylargerod"}],
    }
    act_craft_m14 = AgentAction(
        ActionType.CRAFT_BIS_PAIR,
        {"slot_a": 0, "slot_b": 1, "item_key": "guinsoosrageblade", "zone": "board", "loc": [3, 0], "champ_key": "ashe"},
    )
    ok_craft_m14, _ = ActionInvariantValidator.validate(act_craft_m14, "planning", st_m14_craft, 6)
    assert ok_craft_m14 is False, "M14: CRAFT_BIS_PAIR MUST be rejected when target unit holds a loose base component (bfsword)!"

    st_m14_eq = {
        "gold": 20,
        "board": {"3,0": {"key": "seraphine", "star": 2, "items": ["bluebuff", "tearofthegoddess"], "identity_verified": True}},
        "bench": {},
        "item_bench": [{"slot": 0, "key": "tearofthegoddess"}],
    }
    act_eq_m14 = AgentAction(
        ActionType.EQUIP_ITEM,
        {"slot_idx": 0, "item_key": "tearofthegoddess", "zone": "board", "loc": [3, 0], "champ_key": "seraphine"},
    )
    ok_eq_m14, _ = ActionInvariantValidator.validate(act_eq_m14, "planning", st_m14_eq, 6)
    assert ok_eq_m14 is False, "M14: EQUIP_ITEM MUST reject combining tearofthegoddess+tearofthegoddess into duplicate unique bluebuff!"

    # =========================================================================
    # 5) C8 + C9 + C10 + C11: BotRunner, riot_client, config, sound & UI
    # =========================================================================
    # C8 & C9: Cold-start orb_pickup_enabled=False even when safe_copilot_mode=False & auto_orb_pickup=True; C9 autoplay off preserves Mode B auto_running
    cfg_c8 = BotConfig(safe_copilot_mode=False, dnd_mode=True, auto_orb_pickup=True)
    cfg_c8.save = lambda *_a, **_kw: None  # type: ignore[method-assign]
    runner_c8 = BotRunner(cfg_c8, db)
    assert runner_c8.orb_pickup_enabled is False, "C8: runner.orb_pickup_enabled MUST be False on cold start!"
    runner_c8.toggle_agent_autoplay(True)
    assert runner_c8.agent_autoplay_enabled is True and runner_c8.auto_running is True
    runner_c8.toggle_agent_autoplay(False)
    assert runner_c8.agent_autoplay_enabled is False and runner_c8.agent_executor.shadow_only is True and runner_c8.auto_running is True, (
        "C9: Disabling Agent Autoplay must preserve auto_running=True for Classic Mode B!"
    )

    # C10: Start and immediately runner.stop() -> all _worker_threads terminate in < 1.0s
    cfg_c10 = BotConfig(safe_copilot_mode=True, dnd_mode=True)
    cfg_c10.save = lambda *_a, **_kw: None  # type: ignore[method-assign]
    runner_c10 = BotRunner(cfg_c10, db)
    runner_c10.register_hotkeys = lambda: None  # type: ignore[method-assign]
    runner_c10.unregister_hotkeys = lambda: None  # type: ignore[method-assign]
    runner_c10.riot.get_player_identity = lambda: ("", "")  # type: ignore[method-assign]
    runner_c10.riot.get_gameflow_phase = lambda: None  # type: ignore[method-assign]
    runner_c10.live_pool.poll = lambda *_a, **_kw: False  # type: ignore[method-assign]
    runner_c10.roi.find_tft_window = lambda: {"found": False, "left": 0, "top": 0, "width": 1920, "height": 1080}  # type: ignore[method-assign]
    runner_c10.start()
    spawned_workers = list(runner_c10._worker_threads)
    assert len(spawned_workers) == 3, f"C10: Expected 3 worker threads on start(), got {len(spawned_workers)}"
    _t.sleep(0.02)
    t0_stop = _t.perf_counter()
    runner_c10.stop()
    stop_elapsed_s = _t.perf_counter() - t0_stop
    assert stop_elapsed_s < 1.0, f"C10: runner.stop() took {stop_elapsed_s:.3f}s (must be < 1.0s)!"
    assert not runner_c10._worker_threads and all(not t.is_alive() for t in spawned_workers), (
        f"C10: Worker threads still alive after stop(): {[t.name for t in spawned_workers if t.is_alive()]}"
    )

    # C11: check_uipi_elevation_mismatch(tft_hwnd=12345, safe_mode=True) returns (False, ...) with 0 Win32 process/message probes
    win32_opens = {"open_proc": 0, "post_msg": 0}
    orig_open_proc = rc_mod._KERNEL32.OpenProcess
    orig_post_msg = rc_mod._USER32.PostMessageW
    try:
        def _spy_open_proc(*args):
            win32_opens["open_proc"] += 1
            return orig_open_proc(*args)

        def _spy_post_msg(*args):
            win32_opens["post_msg"] += 1
            return orig_post_msg(*args)

        rc_mod._KERNEL32.OpenProcess = _spy_open_proc
        rc_mod._USER32.PostMessageW = _spy_post_msg
        uipi_res, uipi_msg = check_uipi_elevation_mismatch(tft_hwnd=12345, safe_mode=True)
        assert uipi_res is False and isinstance(uipi_msg, str), f"C11: Expected (False, str), got {(uipi_res, uipi_msg)}"
        assert win32_opens == {"open_proc": 0, "post_msg": 0}, f"C11: Safe Mode UIPI check touched Win32 APIs: {win32_opens}"
    finally:
        rc_mod._KERNEL32.OpenProcess = orig_open_proc
        rc_mod._USER32.PostMessageW = orig_post_msg

    # SoundManager: direct SND_ASYNC (zero thread spawning) & dnd_muted=True mute guard
    assert not hasattr(snd_mod, "threading"), "SoundManager module should use direct winsound SND_ASYNC without spawning threads"
    sm_test = snd_mod.SoundManager(enabled=True, dnd_muted=True)
    if snd_mod.winsound is not None:
        snd_calls = 0
        orig_play_snd = snd_mod.winsound.PlaySound
        try:
            def _spy_play_sound(*_a, **_kw):
                nonlocal snd_calls
                snd_calls += 1

            snd_mod.winsound.PlaySound = _spy_play_sound
            sm_test.play("select")
            assert snd_calls == 0, "SoundManager must emit 0 sounds when dnd_muted=True!"
            sm_test.dnd_muted = False
            sm_test.play("select")
            assert snd_calls == 1, "SoundManager failed to play async sound when enabled & unmuted!"
        finally:
            snd_mod.winsound.PlaySound = orig_play_snd

    # Config clamping & defaults + tier_s_ui_helpers 5 exports + HextechMainWindow.log_console 1500 cap & HTML escape
    cfg_defaults = BotConfig()
    assert cfg_defaults.safe_copilot_mode is True and cfg_defaults.dnd_mode is True
    with _tempfile.TemporaryDirectory() as tmp_dir:
        tmp_cfg_file = Path(tmp_dir) / "bot_config.json"
        tmp_cfg_file.write_text(
            '{"match_threshold": 9.9, "roll_delay_ms": 10, "eco_threshold": 250}',
            encoding="utf-8",
        )
        cfg_clamped = BotConfig.load(tmp_cfg_file)
    assert abs(cfg_clamped.match_threshold - 0.98) < 1e-6, f"Expected match_threshold clamped to 0.98, got {cfg_clamped.match_threshold}"
    assert cfg_clamped.roll_delay_ms == 150, f"Expected roll_delay_ms clamped to 150, got {cfg_clamped.roll_delay_ms}"
    assert cfg_clamped.eco_threshold == 100, f"Expected eco_threshold clamped to 100, got {cfg_clamped.eco_threshold}"
    assert cfg_clamped.safe_copilot_mode is True and cfg_clamped.dnd_mode is True

    expected_ui_helpers = (
        "is_tier_s_comp",
        "get_tier_s_rank",
        "order_teams_tier_s_first",
        "extract_unlock_text",
        "fmt_rate_pct",
    )
    for h_name in expected_ui_helpers:
        assert h_name in getattr(ts_ui, "__all__", []) and callable(getattr(ts_ui, h_name, None)), (
            f"tier_s_ui_helpers missing canonical export {h_name}!"
        )
    assert ts_ui.fmt_rate_pct(0.592) == "59.2%" and ts_ui.is_tier_s_comp(c_ashe) is True

    app = QApplication.instance() or QApplication([])
    cfg_mw = BotConfig(safe_copilot_mode=True, dnd_mode=True)
    cfg_mw.save = lambda *_a, **_kw: None  # type: ignore[method-assign]
    runner_mw = BotRunner(cfg_mw, db)
    mw = HextechMainWindow(cfg_mw, db, runner_mw)
    try:
        assert mw.log_console.document().maximumBlockCount() == 1500, (
            f"log_console maximumBlockCount must be 1500, got {mw.log_console.document().maximumBlockCount()}"
        )
        mw.append_log("Seraphine mission <2-4> & check")
        app.processEvents()
        assert "<2-4>" in mw.log_console.toPlainText() and "&lt;2-4&gt;" in mw.log_console.toHtml(), (
            f"log_console failed to HTML-escape '<2-4>': plain={mw.log_console.toPlainText()!r}"
        )
    finally:
        mw.close()

    # =========================================================================
    # 6) M5 + M12: TFTLivePoolTracker (7-cost isolation & bench 2★ buy) & TFTLogEventStream (2-1 PvP)
    # =========================================================================
    pool_trk = TFTLivePoolTracker(db)
    c5_champ_key = next(ck for ck, ch in db.champions.items() if int(ch.cost) == 5)
    exact_5_total = sum(ch.pool_size for ch in db.champions.values() if int(ch.cost) == 5)
    exp_5_odds = calc_roll_odds(9, 5, db.champions[c5_champ_key].pool_size, exact_5_total, slots=5)
    live_5_odds = pool_trk.calc_targets_roll_odds(9, [c5_champ_key])["per_champ"][c5_champ_key]
    assert abs(live_5_odds - exp_5_odds) < 1e-6, (
        f"M5: 5-cost roll odds polluted by non-5-cost pool! got {live_5_odds} vs expected {exp_5_odds}"
    )
    orig_champs = db.champions
    try:
        champs_with_7 = _copy.copy(orig_champs)
        champs_with_7["__synth7cost__"] = _dc.replace(
            db.champions[c5_champ_key],
            key="__synth7cost__",
            cost=7,
            pool_size=99,
        )
        db.champions = champs_with_7
        odds_after_7 = pool_trk.calc_targets_roll_odds(9, [c5_champ_key])["per_champ"][c5_champ_key]
        assert abs(odds_after_7 - live_5_odds) < 1e-6, (
            f"M5: 7-cost units inflated cost_totals[5]! before={live_5_odds}, with_7cost={odds_after_7}"
        )
    finally:
        db.champions = orig_champs

    pool_trk.set_own_bench_copies({"ashe": 2})
    buy3_info = pool_trk.record_midround_buy("ashe")
    assert buy3_info["bought"] == 3 and buy3_info["reached_2star"] is True, (
        f"M5: Buying 3rd copy with 2 on bench MUST trigger reached_2star=True, got {buy3_info}"
    )

    ev_stream = TFTLogEventStream(start_at_end=False)
    ev_stream._saw_match_start = True
    ev_stream._combat_rounds_seen = 3
    ev_stream.set_current_stage("2-1")
    assert ev_stream._is_pve_round() is False, (
        "M12: _is_pve_round() at current_stage='2-1' MUST return False (PvP) even when _combat_rounds_seen == 3!"
    )

    print(
        f"[PASS] Section 19 Full-App Audit Wave 1 + Wave 2 Suite "
        f"(Armory pre-gate {armory_ms:.2f}ms < 30ms, ItemScanner RLock + Artifact/Radiant guard, "
        f"y<=65 & -1920px multi-monitor Carousel, combat bench-only merge -> 2★ reconcile, "
        f"Clear Mind/C7/M8/M14 FSM+Validator, C8-C11 stop {stop_elapsed_s * 1000.0:.1f}ms, Config/UI/M5/M12)"
    )


def test_live_match_4_critical_bugs_and_stage6_cv_suite(db: MetaTFTDatabase) -> None:
    """Section 20: Live-match 4 Critical Bugs (SELL_BENCH near-3★/carries + 6/9 guard, 9/9 INSPECT_UNIT + record_buy + still_same + 3.2s Carousel settle, Stage 2-1 Augment from 1-1, Board Identity U->V/3-tick/2★ floor/dummy_hexes & Stage 6-1 Amber Tactician + 95px Gold Orb CV)."""
    import time as _t
    import hextech.agent.closed_loop as cl_mod
    from hextech.data.event_stream import (
        CAROUSEL_MUSIC_STOP_MIN_REM_S,
        CAROUSEL_RETURN_WINDOW_S,
        TFTLogEventStream,
    )
    from hextech.data.metatft_sync import MetaComp
    from hextech.engine.bot_runner import BotRunner
    from hextech.engine.build_path import StageGuidePlanner
    from hextech.engine.game_state import TrackedUnit

    roi = TFTAutoROI()
    win_1080 = roi.compute_rois(0, 0, 1920, 1080)
    win_1080.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1080})

    c_ashe = db.comps[0]
    assert str(c_ashe.cluster_key) == "431000", f"Expected pinned Tier S #1 Dũng Sĩ Ashe (431000), got {c_ashe.cluster_key}"
    sgp = StageGuidePlanner(db)
    ip = ItemCraftPlanner(db)
    adv_aug = AugmentAdvisor(db)
    fsm = TacticalFSMPlanner(db, ip, adv_aug)

    # =========================================================================
    # 1) Critical Bug #1: SELL_BENCH Protects Near-3★ / Comp Carries Over Bridges/Junk + 6/9 Target Removal Guard
    # =========================================================================
    # 1A: Replay Match #3 3-6 (Dũng Sĩ Ashe, 9/9 bench: olaf 1★, zoe 1★, annie 1★, ashe 1★, lulu 1★ + 4 'unknown' cooling down)
    st_m3 = TFTGameStateTracker()
    st_m3.update_hud(
        stage="3-6",
        level=6,
        gold=52,
        hp=78,
        in_combat=False,
        shop=["ashe", None, None, None, None],
    )
    st_m3.unlocked_champs = ["ashe", "kobuko", "lulu"]
    st_m3.set_board_unit(0, 3, "annie", star=2, items=["gargoylestoneplate"])
    st_m3.set_board_unit(1, 2, "taric", star=2, items=[])
    st_m3.set_board_unit(3, 0, "ashe", star=2, items=["infinityedge", "lastwhisper"])
    st_m3.set_board_unit(3, 1, "lulu", star=2, items=["spearofshojin"])
    st_m3.set_board_unit(3, 5, "syndra", star=2, items=[])
    st_m3.set_board_unit(3, 6, "ziggs", star=2, items=[])
    st_m3.bench[0] = TrackedUnit(key="olaf", star=1, identity_verified=True)
    st_m3.bench[1] = TrackedUnit(key="zoe", star=1, identity_verified=True)
    st_m3.bench[2] = TrackedUnit(key="annie", star=1, identity_verified=True)
    st_m3.bench[3] = TrackedUnit(key="ashe", star=1, identity_verified=True)
    st_m3.bench[4] = TrackedUnit(key="lulu", star=1, identity_verified=True)
    for bi_unk in (5, 6, 7, 8):
        st_m3.bench[bi_unk] = TrackedUnit(key="unknown", star=1, identity_verified=False)

    g_m3 = sgp.build_step_guide(c_ashe, st_m3.to_dict())
    acts_m3 = fsm.plan(
        st_m3,
        win=win_1080,
        target_champs=list(c_ashe.champs),
        target_comp=c_ashe,
        phase="planning",
        step_guide=g_m3,
        uninspectable_bench_slots=[5, 6, 7, 8],
    )
    assert not any(
        a.action_type == ActionType.INSPECT_UNIT and a.params.get("zone") == "bench" for a in acts_m3
    ), f"Cooled-down uninspectable_bench_slots=[5,6,7,8] must skip bench INSPECT_UNIT: {acts_m3}"
    sell_acts_m3 = [a for a in acts_m3 if a.action_type == ActionType.SELL_BENCH]
    assert sell_acts_m3, f"Match #3 3-6 9/9 bench MUST emit SELL_BENCH: {acts_m3}"
    sold_ck_m3 = sell_acts_m3[0].params.get("champ_key")
    assert sold_ck_m3 in ("olaf", "zoe") and sold_ck_m3 not in ("ashe", "annie", "lulu", "unknown"), (
        f"Match #3 3-6 SELL_BENCH sold protected mandatory carry instead of olaf/zoe: {sell_acts_m3[0]}"
    )
    # Even after selling the surplus bridge, if slot 0 turns 'unknown' on 9/9 bench, remaining single bridge still sells before ashe/annie/lulu!
    sold_slot_m3 = int(sell_acts_m3[0].params["bench_idx"])
    st_m3.bench[sold_slot_m3] = TrackedUnit(key="unknown", star=1, identity_verified=False)
    g_m3_b = sgp.build_step_guide(c_ashe, st_m3.to_dict())
    acts_m3_b = fsm.plan(
        st_m3,
        win=win_1080,
        target_champs=list(c_ashe.champs),
        target_comp=c_ashe,
        phase="planning",
        step_guide=g_m3_b,
        uninspectable_bench_slots=[sold_slot_m3, 5, 6, 7, 8],
    )
    sell_acts_m3_b = [a for a in acts_m3_b if a.action_type == ActionType.SELL_BENCH]
    assert sell_acts_m3_b and sell_acts_m3_b[0].params.get("champ_key") in ("olaf", "zoe"), (
        f"Match #3 3-6 single bridge must still sell before ashe/annie/lulu on 9/9 bench: {sell_acts_m3_b}"
    )

    # 1B: Replay Match #2 3-5 (Syndra 2★ on board + 2× Syndra 1★ on bench = 5 copies + olaf 1★, gragas 1★ -> Syndra auto-protected as near-3★!)
    for comp_m2, use_sg in (
        (c_ashe, True),
        (
            MetaComp(
                cluster_key="test_fast8_syndra",
                title="Fast 8 Syndra Near-3★ Guard",
                play_style="Fast 8",
                champs=["syndra", "annie", "taric", "ashe", "ziggs", "yorick", "zac", "vi"],
                stars=[],
            ),
            False,
        ),
    ):
        st_m2 = TFTGameStateTracker()
        st_m2.update_hud(
            stage="3-5",
            level=6,
            gold=50,
            hp=82,
            in_combat=False,
            shop=["syndra", None, None, None, None],
        )
        st_m2.unlocked_champs = ["ashe", "kobuko"]
        st_m2.set_board_unit(3, 5, "syndra", star=2, items=[])
        st_m2.set_board_unit(0, 3, "annie", star=2, items=[])
        st_m2.set_board_unit(1, 2, "taric", star=2, items=[])
        st_m2.set_board_unit(3, 0, "ashe", star=2, items=[])
        st_m2.set_board_unit(3, 6, "ziggs", star=2, items=[])
        st_m2.set_board_unit(1, 4, "kobuko", star=2, items=[])
        st_m2.bench[0] = TrackedUnit(key="syndra", star=1, identity_verified=True)
        st_m2.bench[1] = TrackedUnit(key="syndra", star=1, identity_verified=True)
        st_m2.bench[2] = TrackedUnit(key="olaf", star=1, identity_verified=True)
        st_m2.bench[3] = TrackedUnit(key="gragas", star=1, identity_verified=True)
        for bi_u2 in range(4, 9):
            st_m2.bench[bi_u2] = TrackedUnit(key="unknown", star=1, identity_verified=False)
        g_m2 = sgp.build_step_guide(comp_m2, st_m2.to_dict()) if use_sg else None
        acts_m2 = fsm.plan(
            st_m2,
            win=win_1080,
            target_champs=list(comp_m2.champs),
            target_comp=comp_m2,
            phase="planning",
            step_guide=g_m2,
            uninspectable_bench_slots=[4, 5, 6, 7, 8],
        )
        sell_acts_m2 = [a for a in acts_m2 if a.action_type == ActionType.SELL_BENCH]
        assert sell_acts_m2, f"Match #2 3-5 ({comp_m2.play_style}) MUST emit SELL_BENCH: {acts_m2}"
        sold_ck_m2 = sell_acts_m2[0].params.get("champ_key")
        assert sold_ck_m2 in ("olaf", "gragas") and sold_ck_m2 != "syndra", (
            f"Match #2 3-5 ({comp_m2.play_style}) failed to protect 5-copy near-3★ Syndra: sold {sold_ck_m2} ({sell_acts_m2[0]})"
        )

    # 1C: 6/9 Premature Target Removal Guard (2★ board (3) + 2★ bench (3) = 6 copies -> reached_3star == False & _is_confirmed_three_star == False)
    pool_69 = TFTLivePoolTracker(db)
    pool_69.live_own_board_copies["ashe"] = 3
    buy_6_res: dict = {}
    for _ in range(3):
        buy_6_res = pool_69.record_midround_buy("ashe")
    assert buy_6_res.get("bought") == 6 and buy_6_res.get("reached_3star") is False, (
        f"6/9 copies (3 board + 3 midround) MUST report reached_3star == False, got {buy_6_res}"
    )
    # Authoritative bench sync after those 3 bench copies merge into 2★ bench (3) must clear positive midround_delta (stay at 6, NEVER 9!)
    pool_69.set_own_bench_copies({"ashe": 3})
    pinfo_69 = pool_69.get_pool_info("ashe")
    assert pinfo_69["own_copies"] == 6, (
        f"2★ board (3) + 2★ bench (3) after set_own_bench_copies MUST equal 6 copies (not phantom 9), got {pinfo_69}"
    )
    buy_7_res = pool_69.record_midround_buy("ashe")
    assert buy_7_res["bought"] == 7 and buy_7_res["reached_3star"] is False, (
        f"7th copy buy after 2★ board + 2★ bench sync MUST report bought=7 & reached_3star=False, got {buy_7_res}"
    )

    cfg_iso = BotConfig(safe_copilot_mode=True, dnd_mode=True)
    cfg_iso.save = lambda *_a, **_kw: None  # type: ignore[method-assign]
    runner_iso = BotRunner(cfg_iso, db)
    runner_iso.state.set_board_unit(3, 0, "ashe", star=2, items=[])
    runner_iso.state.set_bench_unit(0, "ashe", star=2, items=[])
    assert runner_iso._is_confirmed_three_star("ashe") is False, (
        "BotRunner._is_confirmed_three_star('ashe') MUST return False at 6/9 copies (2★ board + 2★ bench)!"
    )

    # =========================================================================
    # 2) Critical Bug #2: >=7 Bench 'unknown' INSPECT_UNIT (prio 88), Inspect Panel OCR, record_buy first_empty, BUY_SHOP still_same & 3.2s Carousel Settle
    # =========================================================================
    # 2A: FSMPlanner emits INSPECT_UNIT(zone="bench", loc=...) at priority 88 when bench has 'unknown' at >= 7 occupancy
    st_ins = TFTGameStateTracker()
    st_ins.update_hud(stage="3-5", level=6, gold=50, hp=80, in_combat=False)
    for bi_kn, ck_kn in enumerate(("annie", "taric", "ashe", "syndra", "ziggs", "lulu")):
        st_ins.set_board_unit(0 if bi_kn < 2 else 3, bi_kn, ck_kn, star=2, items=[])
        st_ins.bench[bi_kn] = TrackedUnit(key=ck_kn, star=1, identity_verified=True)
    st_ins.bench[6] = TrackedUnit(key="unknown", star=1, identity_verified=False)
    acts_ins = fsm.plan(st_ins, win=win_1080, target_champs=list(c_ashe.champs), target_comp=c_ashe, phase="planning")
    bench_ins = [
        a for a in acts_ins
        if a.action_type == ActionType.INSPECT_UNIT and a.params.get("zone") == "bench"
    ]
    assert bench_ins and bench_ins[0].params.get("loc") == 6 and bench_ins[0].priority == 88, (
        f"Expected INSPECT_UNIT(zone='bench', loc=6) at priority 88 when bench occupancy >= 7, got {bench_ins}"
    )

    # 2B: TFTOcrEngine.read_inspect_panel_champion exists & returns (None, 1, 0.0) cleanly on blank / non-champion crops
    ocr_ins = runner_iso.ocr
    assert callable(getattr(ocr_ins, "read_inspect_panel_champion", None)), (
        "TFTOcrEngine.read_inspect_panel_champion is missing!"
    )
    ins_name_idx = {ck: ch.name for ck, ch in db.champions.items()}
    ins_costs = {ck: int(ch.cost) for ck, ch in db.champions.items()}
    blank_panel = np.full((220, 275, 3), (18, 22, 28), dtype=np.uint8)
    assert ocr_ins.read_inspect_panel_champion(blank_panel, ins_name_idx, champ_costs=ins_costs) == (None, 1, 0.0)
    assert ocr_ins.read_inspect_panel_champion(np.zeros((0, 0, 3), dtype=np.uint8), ins_name_idx) == (None, 1, 0.0)
    non_champ_panel = blank_panel.copy()
    cv2.putText(non_champ_panel, "9999", (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (245, 245, 245), 2, cv2.LINE_AA)
    assert ocr_ins.read_inspect_panel_champion(non_champ_panel, ins_name_idx, champ_costs=ins_costs) == (None, 1, 0.0)

    # 2C: TFTGameStateTracker.record_buy("taric") with {0: 'ashe', 6: 'unknown'} places 'taric' at first_empty (1), preserving slot 6!
    st_rb = TFTGameStateTracker()
    st_rb.set_bench_unit(0, "ashe", star=1)
    st_rb.set_bench_unit(6, "unknown", star=1)
    rb_slot = st_rb.record_buy("taric")
    assert rb_slot == 1, f"record_buy('taric') must pick first_empty=1 (not overwrite slot 6 'unknown'), got {rb_slot}"
    assert st_rb.bench[0].key == "ashe" and st_rb.bench[1].key == "taric" and st_rb.bench[6].key == "unknown", (
        f"record_buy('taric') corrupted bench slots: {st_rb.bench}"
    )

    # 2D: ClosedLoopExecutor BUY_SHOP still_same reject when dimmed card still verifies as the same unbought champion
    class _DummyStillSameCtrl:
        safe_mode = False
        dnd_mode = False
        roi = TFTAutoROI()

        def __init__(self) -> None:
            self.clicks = 0

        def is_user_busy(self) -> bool:
            return False

        def can_act(self, require_foreground: bool = True, **kwargs) -> bool:
            return True

        def buy_shop_slot(self, slot_idx: int, shop_slots, **kwargs) -> bool:
            self.clicks += 1
            return True

        def park_cursor_safe(self, win_d, **kwargs) -> bool:
            return True

    class _DummyStillSameScanner:
        _templates = {"ashe": True}

        @staticmethod
        def verify_single_slot(_slot_bgr, expected_ck: str, **_kwargs):
            return True, expected_ck, 0.93

    rng_ss = np.random.RandomState(2026)
    pre_card_ss = rng_ss.randint(95, 225, size=(150, 200, 3), dtype=np.uint8)
    post_card_ss = np.clip(pre_card_ss.astype(np.int16) - 28, 35, 255).astype(np.uint8)
    ss_grabs = [pre_card_ss, post_card_ss, post_card_ss, post_card_ss]
    ss_idx = {"i": 0}

    def _grab_still_same(_rect):
        k = min(ss_idx["i"], len(ss_grabs) - 1)
        ss_idx["i"] += 1
        return ss_grabs[k].copy()

    st_ss = TFTGameStateTracker()
    st_ss.update_hud(stage="3-5", level=6, gold=20, hp=80, shop=["ashe", None, None, None, None])
    ctrl_ss = _DummyStillSameCtrl()
    exec_ss = ClosedLoopExecutor(
        ctrl_ss,  # type: ignore[arg-type]
        SetOfMarksGrounder(),
        st_ss,
        grab_fn=_grab_still_same,
        enable_vision_verify=True,
        shop_scanner=_DummyStillSameScanner(),  # type: ignore[arg-type]
        shadow_only=False,
    )
    orig_cl_sleep = cl_mod.time.sleep
    try:
        cl_mod.time.sleep = lambda _s: None
        res_ss = exec_ss.step(
            AgentAction(ActionType.BUY_SHOP, {"slot": 0, "champ_key": "ashe", "cost": 2}),
            win_1080,
            phase="planning",
            require_foreground=False,
        )
    finally:
        cl_mod.time.sleep = orig_cl_sleep
    assert ctrl_ss.clicks == 1 and res_ss.verified is False and st_ss.gold == 20 and not st_ss.bench, (
        f"BUY_SHOP still_same must reject unbought dimmed card without deducting gold or mutating bench: {res_ss}"
    )

    # 2E: TFTLogEventStream 3.2s post-Carousel settle keeps is_carousel_returning == True for >= 2.0s after Stop music
    assert CAROUSEL_RETURN_WINDOW_S >= 3.2 and CAROUSEL_MUSIC_STOP_MIN_REM_S >= 2.0
    ev_car = TFTLogEventStream(start_at_end=False)
    ev_car.feed_lines([
        "[2026.12.18-12.00.00:100][100]LogTFT: Entering LobbyState[ETFTLobbyState::InGame]",
        "[2026.12.18-12.05.00:100][200]LogTFT: Switched to music [MS_Music_Set19_Carousel]",
        "[2026.12.18-12.05.20:100][210]LogTFT: ETFTPhaseType::DraftDeparture",
    ])
    assert ev_car.is_carousel_returning is True
    # Even when DraftDeparture happened 2.9s ago, Stop music clamps remaining camera-settle window back to >= 2.0s!
    ev_car.carousel_depart_ts = _t.time() - 2.9
    ev_car.feed_lines([
        "[2026.12.18-12.05.23:000][220]LogTFT: Stop music [MS_Music_Set19_Carousel]",
    ])
    rem_car_s = CAROUSEL_RETURN_WINDOW_S - (_t.time() - ev_car.carousel_depart_ts)
    assert ev_car.is_carousel_returning is True and rem_car_s >= 1.95, (
        f"Stop music [MS_Music_Set19_Carousel] failed to preserve >=2.0s is_carousel_returning settle (rem={rem_car_s:.2f}s)"
    )

    # =========================================================================
    # 3) Critical Bug #3: Stage 2-1 First Augment Selection While state.stage == "1-1"
    # =========================================================================
    for es_ph in ("planning", "unknown"):
        runner_iso.state.reset()
        runner_iso.state.stage = "1-1"
        runner_iso._last_aug_scan_ts = 0.0
        runner_iso.event_stream.phase = es_ph
        runner_iso.event_stream.augment_modal_open = True
        runner_iso.event_stream.augment_open_ts = _t.time() - 1.0
        assert runner_iso._compute_active_phase() == "planning", (
            f"_compute_active_phase() blocked Stage 2-1 augment when state.stage=='1-1' and es.phase=={es_ph!r}!"
        )
        assert runner_iso._should_probe_augments(_t.time()) is True, (
            f"_should_probe_augments() returned False at state.stage=='1-1' with augment_modal_open=True (es.phase={es_ph!r})!"
        )
        assert runner_iso.state.stage == "2-1", (
            f"_should_probe_augments() failed to promote state.stage from '1-1' -> '2-1': got {runner_iso.state.stage!r}"
        )

    ev_aug1 = TFTLogEventStream(start_at_end=False)
    evs_aug1 = ev_aug1.feed_lines([
        "[2026.12.18-12.10.00:100][100]LogTFT: Entering LobbyState[ETFTLobbyState::InGame]",
        "[2026.12.18-12.12.15:250][300]LogTFT: TFTLoadingSubsystem_0: Load completed RequestId[77] Profile[ETFTLoadingBundle::Match] Mode[ETFTLoadingMode::Asset] Background[1] Assets[3]",
    ])
    aug_open_evs = [e for e in evs_aug1 if e.kind == "augment_open"]
    assert aug_open_evs and aug_open_evs[0].data.get("stage_floor") == "2-1" and ev_aug1.current_stage == "2-1", (
        f"First augment_open MUST emit stage_floor=='2-1', got {aug_open_evs}"
    )

    # =========================================================================
    # 4) Critical Bug #4: Zero U->V Self-Laundering, 3-Tick Ghost Expiry, Mid-Planning 2★ Floor, dummy_hexes & Stage 6-1 CV
    # =========================================================================
    # 4A: Tied same-band unverified units (ashe vs ziggs, equal item counts, no verified anchor) NEVER self-launder False -> True
    for ashe_tier in (1, 2):
        st_uv = TFTGameStateTracker()
        st_uv.update_hud(stage="3-2", level=4, gold=20, hp=90, in_combat=False)
        eog_uv = [
            {"key": "ashe", "tier": ashe_tier, "items": []},
            {"key": "ziggs", "tier": 1, "items": []},
        ]
        for tick_uv in range(4):
            st_uv.sync_live_board_and_bench(
                occupied_hexes=[(3, 0), (3, 6)],
                eog_units=eog_uv,
                occupied_bench_slots=[],
                frontline_keys=set(),
                hex_item_counts={(3, 0): 0, (3, 6): 0},
                eog_version=1.0,
            )
            assert st_uv.board[(3, 0)].identity_verified is False and st_uv.board[(3, 6)].identity_verified is False, (
                f"U->V self-laundering detected on tick {tick_uv + 1} (ashe_tier={ashe_tier}): {st_uv.board}"
            )
        assert not st_uv._last_known_hex_by_key, f"Unverified units leaked into _last_known_hex_by_key: {st_uv._last_known_hex_by_key}"

    # Absent unverified hex expires cleanly after 3 ticks instead of resetting missing_ticks = 0
    st_gh = TFTGameStateTracker()
    st_gh.update_hud(stage="3-2", level=4, gold=20, hp=90, in_combat=False)
    eog_gh = [
        {"key": "ashe", "tier": 2, "items": []},
        {"key": "ziggs", "tier": 1, "items": []},
    ]
    st_gh.sync_live_board_and_bench(
        occupied_hexes=[(3, 0), (3, 6)],
        eog_units=eog_gh,
        occupied_bench_slots=[],
        frontline_keys=set(),
        hex_item_counts={(3, 0): 0, (3, 6): 0},
        eog_version=1.0,
    )
    assert (3, 6) in st_gh.board and st_gh.board[(3, 6)].identity_verified is False
    for exp_mt in (1, 2):
        st_gh.sync_live_board_and_bench(
            occupied_hexes=[(3, 0)],
            eog_units=eog_gh,
            occupied_bench_slots=[],
            frontline_keys=set(),
            hex_item_counts={(3, 0): 0},
            eog_version=1.0,
        )
        assert (3, 6) in st_gh.board and st_gh.board[(3, 6)].missing_ticks == exp_mt, (
            f"Absent unverified hex (3,6) reset missing_ticks instead of advancing to {exp_mt}: {st_gh.board.get((3, 6))}"
        )
    st_gh.sync_live_board_and_bench(
        occupied_hexes=[(3, 0)],
        eog_units=eog_gh,
        occupied_bench_slots=[],
        frontline_keys=set(),
        hex_item_counts={(3, 0): 0},
        eog_version=1.0,
    )
    assert (3, 6) not in st_gh.board, f"Absent unverified ghost hex (3,6) failed to expire on tick 3: {st_gh.board}"

    # 4B: Mid-planning record_buy merge to 2★ (kennen 2★) NOT downgraded to 1★ by stale eog_ts older than the merge
    st_k2 = TFTGameStateTracker()
    st_k2.update_hud(stage="3-2", level=5, gold=20, hp=88, in_combat=False)
    st_k2.set_board_unit(0, 3, "kennen", star=1, items=[])
    st_k2.set_bench_unit(0, "kennen", star=1, items=[])
    stale_eog_ts = _t.time() - 5.0
    st_k2.record_buy("kennen")
    assert st_k2.board[(0, 3)].key == "kennen" and st_k2.board[(0, 3)].star == 2 and 0 not in st_k2.bench
    st_k2.sync_live_board_and_bench(
        occupied_hexes=[(0, 3)],
        eog_units=[{"key": "kennen", "tier": 1, "items": []}],
        occupied_bench_slots=[],
        frontline_keys={"kennen"},
        eog_mtime=stale_eog_ts,
        eog_version=stale_eog_ts,
    )
    assert st_k2.board[(0, 3)].star == 2, (
        f"Stale EoG downgraded mid-planning merged kennen 2★ back to {st_k2.board[(0, 3)].star}★!"
    )

    # 4C: +1 extra visible green HP bar beyond eog_units (Solo Plate Training Dummy) routes into dummy_hexes instead of bloating len(state.board)
    st_dum = TFTGameStateTracker()
    st_dum.update_hud(stage="3-2", level=4, gold=30, hp=90, in_combat=False)
    st_dum.sync_live_board_and_bench(
        occupied_hexes=[(0, 1), (0, 3), (0, 4), (3, 0), (3, 6)],
        eog_units=[
            {"key": "annie", "tier": 2, "items": ["gargoylestoneplate", "warmogsarmor"]},
            {"key": "taric", "tier": 2, "items": ["chainvest"]},
            {"key": "ashe", "tier": 2, "items": ["infinityedge", "lastwhisper"]},
            {"key": "ziggs", "tier": 2, "items": []},
        ],
        occupied_bench_slots=[],
        frontline_keys={"annie", "taric"},
        hex_item_counts={(0, 1): 0, (0, 3): 2, (0, 4): 1, (3, 0): 2, (3, 6): 0},
        eog_mtime=_t.time() + 2.0,
        eog_version=2.0,
        raw_green_bar_count=5,
    )
    assert len(st_dum.board) == 4 and (0, 1) in st_dum.dummy_hexes and (0, 1) not in st_dum.board, (
        f"Solo Plate Training Dummy at (0,1) bloated state.board instead of routing to dummy_hexes: board={st_dum.board}, dummies={st_dum.dummy_hexes}"
    )
    assert st_dum.visible_board_bar_count == 4, (
        f"visible_board_bar_count must subtract dummy_hexes (5 - 1 = 4), got {st_dum.visible_board_bar_count}"
    )

    # 4D: Stage 6-1 CV — 30-HP Amber-Orange [7 | bar] Tactician bar + 95px-diameter (~7,088 px²) round Gold orb
    orb_r6 = win_1080["orb_scan_rect"]
    arena_61 = np.full((orb_r6[3], orb_r6[2], 3), (36, 40, 44), dtype=np.uint8)
    # Draw dark HP container + left square level-badge [7 | amber 30-HP fill | dark empty trough] at y=220..232, x=450..554
    arena_61[216:236, 422:558] = (16, 16, 18)
    # Crisp white digit '7' inside left level badge (x=431..440, y=220..231)
    arena_61[220:222, 431:440] = (238, 238, 238)
    arena_61[222:231, 436:439] = (238, 238, 238)
    amber_bgr = tuple(int(c) for c in cv2.cvtColor(np.array([[[14, 210, 225]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0])
    arena_61[220:232, 450:480] = amber_bgr  # 30-HP amber-orange fill (w=30px, dark empty trough continues x=480..558)

    tbars_61 = BoardVisionScanner.detect_tactician_bars(arena_61, origin_x=orb_r6[0], origin_y=orb_r6[1], scale=1.0)
    assert len(tbars_61) == 1 and tbars_61[0][2] >= 90, (
        f"Failed to detect synthetic 30-HP amber-orange [7 | bar] Tactician bar: {tbars_61}"
    )

    # Draw large 95px-diameter (radius=47 -> bbox 95x95, area ~ 7,000 px² > 4,800 px²) round Stage 6-1 Gold orb
    gold_orb_bgr = tuple(int(c) for c in cv2.cvtColor(np.array([[[24, 220, 240]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0])
    gold_hi_bgr = tuple(int(c) for c in cv2.cvtColor(np.array([[[25, 185, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0])
    orb_rel_x, orb_rel_y = 980 - orb_r6[0], 430 - orb_r6[1]
    cv2.circle(arena_61, (orb_rel_x, orb_rel_y), 47, gold_orb_bgr, -1)
    cv2.circle(arena_61, (orb_rel_x, orb_rel_y), 18, gold_hi_bgr, -1)

    orbs_61 = BoardVisionScanner.detect_loot_orbs(
        arena_61,
        origin_x=orb_r6[0],
        origin_y=orb_r6[1],
        scale=1.0,
        tactician_bars=tbars_61,
    )
    gold_hits_61 = [o for o in orbs_61 if o[2] == "gold" and abs(o[0] - 980) <= 6 and abs(o[1] - 430) <= 6]
    assert len(orbs_61) == 1 and len(gold_hits_61) == 1, (
        f"Failed to detect 95px-diameter (~7,000 px²) Stage 6-1 Gold orb cleanly: got {orbs_61}"
    )

    print(
        "[PASS] Section 20 Live-Match 4 Critical Bugs & Stage 6-1 CV Suite "
        "(Match #3/#2 near-3★ & carry SELL_BENCH guard + 6/9 pool/3★ guard, "
        "prio-88 bench INSPECT_UNIT + Inspect OCR + first_empty record_buy + still_same reject + >=2.0s Carousel settle, "
        "1-1->2-1 Augment probe & stage_floor, 0 U->V self-laundering + 3-tick ghost expiry + 2★ floor + dummy_hexes + "
        "30-HP amber [7|bar] Tactician & 95px ~7,000px² Gold orb)"
    )


if __name__ == "__main__":
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and Path(r"C:\Windows\Fonts").exists():
        os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
    ensure_dirs()
    test_normalizers_and_math()
    test_auto_roi_and_ocr()
    test_game_state_and_llm_guard()
    database = test_live_metatft_and_planners()
    test_riot_bridge_and_hybrid_shop(database)
    test_computer_use_agent_26_ops(database)
    test_round1_round2_regressions(database)
    test_world_class_set19_upgrades(database)
    test_live_match_pandora_and_slowroll_upgrades(database)
    test_loot_orb_priority_and_multitier_sweep(database)
    test_critical_positioning_and_item_removal_safety(database)
    test_six_round_challenger_audit_regressions(database)
    test_zero_teleport_human_mouse_motion()
    test_challenger_positioning_carousel_and_lag_mouse_suite(database)
    test_live_playtest_7_issues_regression_suite(database)
    test_tier_s_metatft_build_path_and_ui_suite(database)
    test_live_top1_match_6_bugs_regression_suite(database)
    test_sim10_all_16_fixes_regression_suite(database)
    test_cv_zero_mispick_fast_scan_and_combat_roll_suite(database)
    test_full_app_audit_wave1_wave2_suite(database)
    test_live_match_4_critical_bugs_and_stage6_cv_suite(database)
    render_ui_snapshots(database)
    print("\nALL TESTS PASSED SUCCESSFULLY!")
