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
- **6 lớp phủ HUD xuyên chuột (`WS_EX_TRANSPARENT | WDA_EXCLUDEFROMCAPTURE`)**:
  - Bể tướng còn lại trên 5 ô Shop, thẻ đôi `TỈ LỆ THẮNG XX% | AI COACH` (đọc trực tiếp `TFTEoGStats.json` & `TFT.log`, không đọc RAM), dải thẻ cột phải `[AFK] [TRANH] [WIN XX%] [⚔ 33%]`, Lưới 28 ô + Bóng ma MetaTFT, Gợi ý ghép đồ góc trên-trái, Thông báo nổi Scout 7 nhà.
- **Sa bàn chiến thuật 28 ô (`⬡ Sa bàn`) & Đảo bài (`F10`)**:
  - Quét thanh máu xanh nhận diện tướng trên sân (<3ms), tinh chỉnh lưới `±4px`, đảo vị trí trái ⇄ phải (`col <-> 6 - col`).
- **Tự động hóa an toàn & AI cố vấn**:
  - `F2` Auto mua tướng, `F3` Xả vàng tốc hành, `F4` Tự roll giữ lãi ECO, `F5` Soi 7 nhà, `F6` Cắt ảnh mẫu tướng, `F7`/`F8`/`F11` Kẻ vùng thủ công.
  - Tự động nhường chuột 100% khi người dùng giữ chuột trái (`VK_LBUTTON`).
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
