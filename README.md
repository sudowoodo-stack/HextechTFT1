# Hextech TFT (Open Edition — Set 19)

Ứng dụng desktop **PySide6 + OpenCV + MSS + MetaTFT** hỗ trợ chơi Đấu Trường Chân Lý (TFT Standalone UE 5.7 & LMHT Client), xây dựng lại mã nguồn mở sạch (không khóa key/DRM).

## Tính năng chính

- **Giao diện Apple Liquid Glass tối giản (`Hextech TFT - MÙA 19`)**:
  - Công tắc gạt On/Off mượt, thanh `VÀNG • ECO`, chọn Mùa (`19`/`18`), Độ phân giải, Ngưỡng ECO, Nhịp Roll (`0.12s – 0.80s`).
  - Lưới tướng 6 cột theo từng bậc giá (`1, 2, 3, 4, 5, 7`), lọc theo Tộc/Hệ Tiếng Việt, `+ Chọn hệ`, tìm kiếm nhanh, nhập & copy mã **Team Planner**.
- **Đồng bộ dữ liệu trực tiếp (MetaTFT & Riot Client)**:
  - Tải trực tiếp danh sách tướng, 50 Tộc/Hệ Tiếng Việt, 159 trang bị, 373 Lõi công nghệ, 68+ đội hình MetaTFT Mùa 19, sơ đồ xếp bài (`positioning`) & line giữ máu Lv 4–7 (`early_options`).
  - Tự động đọc đội hình soạn trong game (`TFTU.TeamPlannerPreferences` / `TFTTeamPlansPreferences.yaml`) và tự chấp nhận trận (LCU + TFT Standalone).
- **Bảng Overlay trượt mép trên (`F9`)**:
  - Tự trượt mượt 60fps khi rê chuột lên mép trên màn hình, nút Ghim (`📌`), kéo ngang, chuyển bài nhanh (`F12`/`PgDn`), tỉ lệ Roll 5 ô, line giữ máu Lv 4–7, gợi ý 1-click S-Tier.
- **7 lớp phủ HUD xuyên chuột (`WS_EX_TRANSPARENT | WDA_EXCLUDEFROMCAPTURE`)**:
  - Bể tướng còn lại trên 5 ô Shop, thẻ đôi `TỈ LỆ THẮNG XX% | AI COACH` (đọc trực tiếp `TFTEoGStats.json` & `TFT.log`, không đọc RAM), dải thẻ cột phải `[AFK] [TRANH] [WIN XX%] [⚔ 33%]`, Lưới 28 ô + Bóng ma MetaTFT, Gợi ý ghép đồ góc trên-trái, Thông báo nổi Scout 7 nhà, và **Shadow Agent HUD** vẽ mũi tên Bezier kế hoạch trực tiếp lên sân TFT.
- **🛡️ Safe Co-Pilot Mode (Mặc định BẬT — An toàn tài khoản)**:
  - Khóa cứng 100% mọi thao tác chuột/bàn phím Win32 ở tầng controller + hotkey, chỉ chạy Overlay, HUD, Bể 8 nhà, Gợi ý ghép đồ/Lõi và **Shadow Dry-Run HUD** (vẽ mũi tên kế hoạch với **0 click**).
- **🤖 Computer-Use Agent Framework (26 thao tác biểu tượng — `hextech/agent/`)**:
  - **Kinh tế & Shop (6)**: `BUY_SHOP`, `ROLL_SHOP`, `BUY_XP`, `LOCK_SHOP`, `SELL_BENCH`, `SELL_BOARD` (bảo vệ tướng 3★ & tướng đang cầm đồ).
  - **Sân đấu & Hàng chờ (6)**: `DEPLOY_BENCH_TO_BOARD`, `BENCH_FROM_BOARD`, `SWAP_BOARD_UNITS`, `MIRROR_BOARD`, `INSPECT_UNIT`, `CLOSE_INSPECT`.
  - **Trang bị, Tiêu hao & Lò Rèn (7)**: `EQUIP_ITEM`, `CRAFT_BIS_PAIR` (kéo theo thứ tự ô giảm dần chống lệch slot), `USE_MAGNETIC_REMOVER` (kiểm tra chống tràn 10 ô kho đồ), `USE_REFORGER`, `USE_DUPLICATOR` (3 bậc Cỡ Bé/Thường/Lớn), `OPEN_ANVIL`, `PICK_ARMORY`.
  - **Lõi, Đi Chợ, Nhặt Đồ, Camera & Set-of-Marks VLM (7)**: `PICK_AUGMENT`, `REROLL_AUGMENT`, `CAROUSEL_MOVE`, `PICKUP_ORB`, `SCOUT_NEXT_BOARD`, `RETURN_HOME_BOARD`, `SOM_CLICK` (kèm Set-of-Marks grounder & VLM fallback Ollama/Gemini tùy chọn).
  - Tích hợp **Phase-Gated FSM Planner**, **Closed-Loop Post-Action Verification**, **Anti-Loop Watchdog (khóa 5s sau 3 lỗi)**, và tự động nhường tay khi người chơi giữ chuột trái hoặc di chuyển chuột trong **350ms**.
- **Sa bàn chiến thuật 28 ô (`⬡ Sa bàn`) & Đảo bài (`F10`)**:
  - Quét thanh máu xanh nhận diện tướng trên sân (<3ms), tinh chỉnh lưới `±4px`, đảo vị trí trái ⇄ phải (`col <-> 6 - col`).
- **Tự động hóa & AI cố vấn**:
  - `F2` Auto mua tướng, `F3` Xả vàng tốc hành, `F4` Tự roll giữ lãi ECO, `F5` Soi 7 nhà, `F6` Cắt ảnh mẫu tướng, `F7`/`F8`/`F11` Kẻ vùng thủ công (các phím input tự động chỉ kích hoạt khi người dùng chủ động tắt Safe Co-Pilot).
  - Hỗ trợ cố vấn chiến thuật cục bộ **Qwen3-0.6B** (`llama-cpp-python` / `llama-server` / `Ollama`) kèm tầng chống ảo giác.

## Cài đặt & Chạy

```powershell
# Đã tạo sẵn môi trường ảo tại .venv
.\.venv\Scripts\python.exe main.py
```

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe tests\test_core.py
```
