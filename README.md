# Hextech TFT (Open Edition — Set 19)

Ứng dụng desktop **PySide6 + OpenCV + MSS + MetaTFT** hỗ trợ chơi Đấu Trường Chân Lý (TFT Standalone UE 5.7 & LMHT Client), xây dựng lại mã nguồn mở sạch (không khóa key/DRM).

## Tính năng chính

- **Giao diện Apple Liquid Glass tối giản (`Hextech TFT - MÙA 19`)**:
  - Công tắc gạt On/Off mượt, thanh `VÀNG • ECO`, chọn Mùa (`19`/`18`), Độ phân giải, Ngưỡng ECO, Nhịp Roll (`0.30s – 2.00s`).
  - Lưới tướng 6 cột theo từng bậc giá (`1, 2, 3, 4, 5, 7`), lọc theo Tộc/Hệ Tiếng Việt, `+ Chọn hệ`, tìm kiếm nhanh, nhập & copy mã **Team Planner**.
- **Đồng bộ dữ liệu trực tiếp (MetaTFT & Riot Client)**:
  - Tải trực tiếp danh sách tướng, 50 Tộc/Hệ Tiếng Việt, 159 trang bị, 373 Lõi công nghệ, 68+ đội hình MetaTFT Mùa 19, sơ đồ xếp bài (`positioning`) & line giữ máu Lv 4–7 (`early_options`).
  - Tự động đọc đội hình soạn trong game (`TFTU.TeamPlannerPreferences` / `TFTTeamPlansPreferences.yaml`) và tự chấp nhận trận (LCU + TFT Standalone).
- **📡 Luồng sự kiện UE 5.7 thời gian thực (`hextech/data/event_stream.py` — 100% chỉ đọc `TFT.log`, <0.2ms/lần)**:
  - Bắt chính xác 10 loại sự kiện từ client UE 5.7: **Vào/Kết thúc trận & Chiến thắng Top 1 (`WB_Victory_C`)**, **Đi Chợ bắt đầu/kết thúc (`MS_Music_Set19_Carousel`)**, **Chuyển pha Planning ⇄ Combat**, **Mua tướng thủ công (`Audio.Event.VO.Unit.Purchase`)** đồng bộ hàng chờ tức thì (loại bỏ tướng `unknown`), **Lên 2★/3★ (`StarUp.2Star`/`.3Star`)** tự động nâng sao & bỏ chọn mục tiêu 3★, **Chuỗi thắng/thua (`UnitCombatVictory`)** tối ưu nhịp lên cấp (đẩy Cấp 6 vòng 3-1 khi chuỗi thắng `≥3`, giữ chuỗi thua `≤-3` bỏ qua pre-level 2-3), **Trạng thái kéo chuột (`ETFTCursorStyle::Drag`)** nhường tay 100% khi người chơi tự kéo, **Sự kiện Khởi đầu Encounter Mùa 19**, **Mở khóa tướng đặc biệt (`AC_VO_Unlock19`)**, và **Trạng thái AFK 8 nhà**.
- **Bảng Overlay trượt mép trên (`F9`)**:
  - Tự trượt mượt 60fps khi rê chuột lên mép trên màn hình, nút Ghim (`📌`), kéo ngang, chuyển bài nhanh (`F12`/`PgDn`), tỉ lệ Roll 5 ô, line giữ máu Lv 4–7, gợi ý 1-click S-Tier.
- **7 lớp phủ HUD xuyên chuột (`WS_EX_TRANSPARENT | WDA_EXCLUDEFROMCAPTURE`)**:
  - Bể tướng còn lại trên 5 ô Shop, thẻ đôi `TỈ LỆ THẮNG XX% | AI COACH` (đọc trực tiếp `TFTEoGStats.json` & `TFT.log`, không đọc RAM), dải thẻ cột phải `[AFK] [TRANH] [WIN XX%] [⚔ 33%]`, Lưới 28 ô + Bóng ma MetaTFT, Gợi ý ghép đồ góc trên-trái, Thông báo nổi Scout 7 nhà, và **Shadow Agent HUD** vẽ mũi tên Bezier kế hoạch trực tiếp lên sân TFT.
- **⚡ Cố Vấn Chọn Lõi Nâng Cấp Mùa 19 bậc Thách Đấu (`augment_data.py`, `planners.py`, `AugmentOverlay`, `AugmentAdvisorDialog`)**:
  - **Dữ liệu MetaTFT trực tiếp**: đồng bộ live **366 Lõi Mùa 19** với bậc chuẩn `Bạc / Vàng / Kim Cương`, xếp hạng Thách Đấu (`augments_tiers`: `S/A/B/C/D`), Lõi tủ từng đội hình (`comp_augment_tiers` & `proComps`), 7 Lõi Anh Hùng Mùa 19, và tự điền **616 chỉ số `<TFTCurveTable>`** vào mô tả Tiếng Việt.
  - **Chấm điểm 5 nhân tố + Toán học Option-Value EV đổi từng ô**: đánh giá `F_meta` (bậc Meta + vòng 2-1/3-2/4-2), `F_comp` (lõi tủ + mốc tộc/hệ Ấn/Vương Miện + lối chơi Fast 8/Slow-Roll + Anh Hùng), `F_bal` (cân bằng 3 lõi tránh 3 kinh tế thiếu giao tranh), `F_ctx` (cứu máu `HP ≤ 45`, vàng/chuỗi, bão hòa trang bị), `F_pivot` (gợi ý xoay bài `🔄 XOAY BÀI` khi gặp Lõi Anh Hùng/Ấn rộng), cùng tính toán kỳ vọng `+EV` đổi từng ô riêng biệt.
  - **Nhận diện UE 5.7 chính xác 0 nhận diện nhầm**: bắt sự kiện mở/đóng bảng chọn Lõi trực tiếp từ `TFT.log` (`TFTLoadingSubsystem Assets[3] -> Unload`), OCR Tiếng Việt hỗ trợ tiêu đề 2 dòng, phân biệt viền Bạc/Vàng/Kim Cương, phát hiện trạng thái nút Đổi từng ô, và xác minh hình ảnh sau khi bấm chọn/đổi.
  - **Lớp phủ xuyên chuột `AugmentOverlay` & Hộp thoại 2 Tab (`⚡ Lõi`)**: vẽ khung vàng `#1` + thẻ chấm điểm phía trên 3 thẻ Lõi & nhãn khuyên chọn/đổi phía dưới nút Đổi (0px chồng lấn), đồng thời tích hợp hộp thoại **So sánh 3 Lõi** và **Bảng Xếp Hạng Lõi Mùa 19** trên cả Cửa sổ chính lẫn Thanh nổi `F9`.
- **🛡️ Safe Co-Pilot Mode & 🌙 Chế độ Không Làm Phiền (DND Mode — Mặc định BẬT)**:
  - **Safe Co-Pilot**: Khóa cứng 100% mọi thao tác chuột/bàn phím Win32 ở tầng controller + hotkey, chỉ chạy Overlay, HUD, Bể 8 nhà, Gợi ý ghép đồ/Lõi và **Shadow Dry-Run HUD** (vẽ mũi tên kế hoạch với **0 click**).
  - **Không Làm Phiền (DND)**: Khi bạn Alt-Tab hoặc chuyển Desktop ảo (`Win + Tab` — nhận diện chuẩn `DWMWA_CLOAKED`) sang làm việc ngoài TFT, toàn bộ 7 lớp HUD, thanh trượt trên cùng, bảng Sa bàn và âm thanh đều tự ẩn/tắt tức thì (0ms, 0% CPU timer); mọi phím tắt toàn cục (`F4–F12`, `PageDown`) bị chặn ngoài cửa sổ TFT (chỉ giữ công tắc dừng khẩn cấp `F2`/`F3` khi đang chạy); tự động thu nhỏ vào **Khay Hệ Thống (System Tray)** và luôn nhường tay **1.5 giây** mỗi khi phát hiện bạn gõ phím, rê chuột hoặc giữ nút chuột (`GetLastInputInfo`).
- **🤖 Computer-Use Agent Framework (26 thao tác biểu tượng — `hextech/agent/`)**:
  - **Kinh tế & Shop (6)**: `BUY_SHOP` (tối ưu mốc tộc/hệ Set 19, mua cặp 1–2v giữ máu, chốt lên 2★ tức thì, bảo vệ mốc lợi tức 10/20/30/40/50g), `ROLL_SHOP`, `BUY_XP` (pre-level 2-3, chống lãng phí XP lẻ, đẩy Lv9 khi sân đã ổn định), `LOCK_SHOP`, `SELL_BENCH` (bán rác chạm mốc lợi tức, tự giải phóng đồ từ tướng giữ đồ 1★, bảo vệ 3★ & cặp), `SELL_BOARD`.
  - **Sân đấu & Hàng chờ (6)**: `DEPLOY_BENCH_TO_BOARD` (tối ưu sức mạnh chiến đấu dựa trên sao + mốc tộc/hệ + trang bị), `BENCH_FROM_BOARD`, `SWAP_BOARD_UNITS`, `MIRROR_BOARD`, `INSPECT_UNIT`, `CLOSE_INSPECT`.
  - **Trang bị, Tiêu hao & Lò Rèn (7)**: `EQUIP_ITEM`, `CRAFT_BIS_PAIR` (kéo theo thứ tự ô giảm dần chống lệch slot, đủ 39 công thức chuẩn hóa), `USE_MAGNETIC_REMOVER` (hỗ trợ chồng `x5` không dịch ô, chống tràn 10 ô kho đồ, tự trả đồ về khay đồ), `USE_REFORGER`, `USE_DUPLICATOR` (3 bậc Cỡ Bé/Thường/Lớn), `OPEN_ANVIL`, `PICK_ARMORY` (nhận diện tự động cả bố cục 4 ô Gói Trang Bị & 5 ô Lò Rèn, chấm điểm Ấn tộc/hệ & Tạo Tác Ornn).
  - **Lõi, Đi Chợ, Nhặt Đồ, Camera & Set-of-Marks VLM (7)**: `PICK_AUGMENT`, `REROLL_AUGMENT`, `CAROUSEL_MOVE` (nhận diện vị trí Linh Thú + vòng tròn trang bị thật với dẫn góc quỹ đạo elip ngược chiều kim đồng hồ, không click mù), `PICKUP_ORB`, `SCOUT_NEXT_BOARD`, `RETURN_HOME_BOARD`, `SOM_CLICK` (kèm Set-of-Marks grounder & VLM fallback Ollama/Gemini tùy chọn).
  - **Xoay bài tự động (`Auto-Flex Comp Pivot`)**: Tự chuyển sang bài S-Tier rộng khi bị `≥2` nhà tranh trước Stage 3-5 và chưa khóa đồ Carry.
  - Tích hợp **Phase-Gated FSM Planner**, **Closed-Loop Post-Action Verification**, **Anti-Loop Watchdog (khóa 5s sau 3 lỗi)**, nhận diện chuẩn thanh bán tướng tối màu UE 5.7 (`Sell for Xg`), hỗ trợ đa màn hình **Per-Monitor V2 DPI** (`SendInput` tọa độ ảo âm), và bảo vệ đọc OCR 2 khung hình.
- **🎯 Động cơ Xếp Tướng Mùa 19 bậc Thách Đấu (`hextech/engine/positioning.py` — giải `<1ms`)**:
  - Phân tích đe dọa lobby theo trọng số `next_opp_prob` (Sát thủ/Áp sát, Bắn góc, AoE), tối ưu sa bàn 28 ô bằng tiềm năng đơn vị + 2-opt từng cặp trên hình học lưới lục giác odd-r.
  - Hỗ trợ đầy đủ 20 Lõi xếp bài Mùa 19 (`Twin Guardians`, `Solo Plate`, `Strange Duet` ghép cặp tách biệt `adj==1`, `It's Me, Baby` góc `(3,6)`, `Solo Leveling`, `Glass Cannon`, `Hold the Line`, `Boxing Lessons`, `Group Hug`, `Exiles`, `No Scout No Pivot`), hào quang trang bị (`Ionic Spark`, `Evenshroud`, `Gargoyle`, `Hullcrusher`, `Sniper's Focus`, `Randuin`, `Zeke`, `Chalice`), luật riêng từng tướng (`Amumu`, `Janna`, `Twisted Fate`, `Choreographer`), lọc triệt để dữ liệu Set 18 ghi đè, thả tướng trực tiếp vào ô tối ưu (`pick_deploy_hex`) và đổi chỗ theo chu trình nhỏ nhất (`plan_next_swap`).
- **🎠 Động cơ Đi Chợ 8 Hz chính xác cao (`hextech/engine/carousel.py` + `scanners.py`)**:
  - Vòng lặp Đi Chợ độc lập 8 Hz (`0.125s`, cắt riêng `carousel_arena_rect`, quét `<95ms` @ 1920×1200), nhận diện Linh Thú bất biến theo máu xuống tới **1 HP** + 7 Linh Thú địch + vòng bậc tướng `1–5v` + bong bóng đồ Stage 5+ (Ấn, Tạo Tác Ornn, Chảo Vàng).
  - Bộ theo dõi đa khung `CarouselRingTracker` (tự học chiều quay & tốc độ góc `ω`, lọc điểm giả đứng yên, giữ dấu vết khi bị che khuất) kết hợp máy trạng thái lồng 4 tầng `CarouselNavigator` (`CAGED_WAIT` → `CAGED_PROBE` → `FREE_NAV` → `PICKED_DONE`), đón đầu TOF 3 bước & tránh va chạm đồ khác trên quỹ đạo elip.
- **🖱️ Chuột mượt không dịch chuyển tức thời (`hextech/engine/controller.py`)**:
  - Quỹ đạo cubic-Bezier + minimum-jerk easing (chậm → nhanh → chậm) với timer 1ms (`timeBeginPeriod(1)`), chịu trễ 2-tick OS & đa màn hình không báo nhầm giật chuột, kèm dừng khẩn cấp toàn cục (`Pause`).
- **Sa bàn chiến thuật 28 ô (`⬡ Sa bàn`) & Đảo bài (`F10`)**:
  - Quét thanh máu xanh nhận diện tướng trên sân (<3ms), tinh chỉnh lưới `±4px`, đảo vị trí trái ⇄ phải (`col <-> 6 - col`).
- **Tự động hóa & AI cố vấn**:
  - `F2` Autoplay Computer-Use (26 thao tác), `F3` Xả vàng tốc hành, `F4` Tự roll giữ lãi ECO, `F5` Soi 7 nhà, `F6` Cắt ảnh mẫu tướng, `F7`/`F8`/`F11` Kẻ vùng thủ công (các phím input tự động chỉ kích hoạt khi người dùng chủ động tắt Safe Co-Pilot, và không bao giờ tự chạy khi mới mở app).
  - Hỗ trợ cố vấn chiến thuật cục bộ **Qwen3-0.6B** (`llama-cpp-python` / `llama-server` / `Ollama`) kèm tầng chống ảo giác.

## Cài đặt & Chạy

```powershell
# Đã tạo sẵn môi trường ảo tại .venv
.\.venv\Scripts\python.exe main.py
```

## Kiểm thử (Offscreen — Không làm phiền màn hình làm việc)

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe tests\test_core.py
.\.venv\Scripts\python.exe tests\test_match_sim.py
```
