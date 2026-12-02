# Data Card — Hillstrom E-Mail Marketing Dataset

## 1. Thông tin chung & Nguồn gốc
- **Tên bộ dữ liệu**: Kevin Hillstrom MineThatData E-Mail Analytics and Data Mining Challenge (2008).
- **Nguồn tải**: `http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`
- **Ngày tải**: 2026-11-26
- **File cục bộ**: `data/raw/hillstrom.csv`
- **SHA-256**: `0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece`
- **Kích thước**: 64.000 dòng × 12 cột.
- **Đơn vị quan sát**: 1 dòng = 1 khách hàng đã mua hàng trong 12 tháng gần nhất trước chiến dịch, được phân ngẫu nhiên vào 1 trong 3 nhánh gửi email và theo dõi kết quả trong 2 tuần sau khi gửi.
- **Giấy phép**: chưa xác định được giấy phép (tệp gốc không kèm tệp/tuyên bố giấy phép tường minh).

> **Lưu ý tuân thủ kế hoạch phân tích ([`analysis_plan.md`](analysis_plan.md))**: Tài liệu này chỉ mô tả cấu trúc cột, tỷ lệ thiếu, phân phối hiệp biến trên **toàn bộ** dữ liệu và số lượng khách mỗi nhánh. Không tính toán hay trình bày bất kỳ thống kê outcome (`visit`, `conversion`, `spend`) nào theo nhánh trước khi kế hoạch được khóa.

## 2. Ý nghĩa 12 cột và tỷ lệ thiếu

| Cột | Vai trò | Kiểu trong `load_hillstrom` | Giá trị thiếu | Ý nghĩa |
|---|---|---|---|---|
| `recency` | Hiệp biến | `category` | 0 (0.00%) | Số tháng kể từ lần mua hàng gần nhất (1–12). |
| `history_segment` | Hiệp biến | `category` | 0 (0.00%) | Phân nhóm mức chi tiêu lịch sử (7 khoảng USD). |
| `history` | Hiệp biến | `float64` | 0 (0.00%) | Tổng chi tiêu lịch sử trong năm qua (USD). |
| `mens` | Hiệp biến | `int8` | 0 (0.00%) | Chỉ báo từng mua sản phẩm nam trong năm qua (`0` / `1`). |
| `womens` | Hiệp biến | `int8` | 0 (0.00%) | Chỉ báo từng mua sản phẩm nữ trong năm qua (`0` / `1`). |
| `zip_code` | Hiệp biến | `category` | 0 (0.00%) | Phân loại khu vực sinh sống (`Rural`, `Surburban`, `Urban`). |
| `newbie` | Hiệp biến | `int8` | 0 (0.00%) | Chỉ báo khách hàng mới trong 12 tháng qua (`0` / `1`). |
| `channel` | Hiệp biến | `category` | 0 (0.00%) | Kênh mua hàng trong năm qua (`Phone`, `Web`, `Multichannel`). |
| `segment` | Nhánh điều trị | `category` | 0 (0.00%) | Nhánh phân bổ ngẫu nhiên (`Mens E-Mail`, `Womens E-Mail`, `No E-Mail`). |
| `visit` | Outcome | `int8` | 0 (0.00%) | Khách có truy cập website trong 2 tuần theo dõi (`0` / `1`). |
| `conversion` | Outcome | `int8` | 0 (0.00%) | Khách có phát sinh đơn hàng trong 2 tuần theo dõi (`0` / `1`). |
| `spend` | Outcome | `float64` | 0 (0.00%) | Giá trị chi tiêu thực tế trong 2 tuần theo dõi (USD). |

## 3. Số lượng khách mỗi nhánh (`segment`)

| Nhánh (`segment`) | Số khách | Tỷ trọng |
|---|---|---|
| `Mens E-Mail` | 21.307 | 33.29% |
| `Womens E-Mail` | 21.387 | 33.42% |
| `No E-Mail` | 21.306 | 33.29% |
| **Tổng** | **64.000** | **100.00%** |

## 4. Phân phối từng hiệp biến trên toàn bộ dữ liệu (N = 64.000)

### 4.1 Biến liên tục / đếm: `history` và `recency`
- **`history` (USD)**:
  - mean = `242.09`, std = `256.16`
  - min = `29.99`, Q25 = `64.66`, median = `158.11`, Q75 = `325.66`, P95 = `747.26`, P99 = `1218.66`, max = `3345.93`
- **`recency` (tháng, 1–12)**:
  - mean = `5.76`, std = `3.51`, min = `1`, Q25 = `2`, median = `6`, Q75 = `9`, max = `12`

| `recency` (tháng) | Số khách | Tỷ trọng |
|---|---|---|
| 1 | 8.952 | 13.99% |
| 2 | 7.537 | 11.78% |
| 3 | 5.904 | 9.23% |
| 4 | 5.077 | 7.93% |
| 5 | 4.510 | 7.05% |
| 6 | 4.605 | 7.20% |
| 7 | 4.078 | 6.37% |
| 8 | 3.495 | 5.46% |
| 9 | 6.441 | 10.06% |
| 10 | 7.565 | 11.82% |
| 11 | 3.504 | 5.48% |
| 12 | 2.332 | 3.64% |

### 4.2 Biến nhị phân: `mens`, `womens`, `newbie`
- **`mens`**: `0` = 28.734 (44.90%), `1` = 35.266 (55.10%).
- **`womens`**: `0` = 28.818 (45.03%), `1` = 35.182 (54.97%). *(Một khách có thể đồng thời có `mens == 1` và `womens == 1`.)*
- **`newbie`**: `0` = 31.856 (49.78%), `1` = 32.144 (50.22%).

### 4.3 Biến phân loại: `history_segment`, `zip_code`, `channel`

| Biến | Giá trị | Số khách | Tỷ trọng |
|---|---|---|---|
| `history_segment` | `1) $0 - $100` | 22.970 | 35.89% |
| `history_segment` | `2) $100 - $200` | 14.254 | 22.27% |
| `history_segment` | `3) $200 - $350` | 12.289 | 19.20% |
| `history_segment` | `4) $350 - $500` | 6.409 | 10.01% |
| `history_segment` | `5) $500 - $750` | 4.911 | 7.67% |
| `history_segment` | `6) $750 - $1,000` | 1.859 | 2.90% |
| `history_segment` | `7) $1,000 +` | 1.308 | 2.04% |
| `zip_code` | `Rural` | 9.563 | 14.94% |
| `zip_code` | `Surburban` | 28.776 | 44.96% |
| `zip_code` | `Urban` | 25.661 | 40.10% |
| `channel` | `Multichannel` | 7.762 | 12.13% |
| `channel` | `Phone` | 28.021 | 43.78% |
| `channel` | `Web` | 28.217 | 44.09% |

## 5. Giới hạn dữ liệu
1. **Bối cảnh thời gian**: dữ liệu thu thập năm 2008; hành vi mở email marketing và mua sắm trực tuyến ngày nay có thể khác biệt đáng kể.
2. **Phạm vi mẫu**: chỉ bao gồm khách hàng đã từng mua trong 12 tháng gần nhất, không đại diện cho khách hàng lạnh (cold users) hoặc khách chưa từng giao dịch.
3. **Thiếu thông tin kinh tế thực tế**: bộ dữ liệu không cung cấp chi phí gửi email, biên lợi nhuận gộp hay giá trị vòng đời khách hàng; các bài toán tối ưu chính sách sau này cần giả định minh họa rõ ràng.
4. **Dư thừa và chính tả nguyên gốc**: `history_segment` là bản rời rạc hóa của `history`; giá trị `Surburban` trong `zip_code` là chính tả gốc từ nguồn dữ liệu và được giữ nguyên.
