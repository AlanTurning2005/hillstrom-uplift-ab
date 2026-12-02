# Kiểm tra tính hợp lệ của thí nghiệm (T-002)

## 1. Kiểm định Sample Ratio Mismatch (SRM)

Kiểm định chi bình phương goodness-of-fit so sánh số khách hàng quan sát được ở ba nhánh với tỷ lệ thiết kế `1/3 : 1/3 : 1/3` (tổng N = 64000, kỳ vọng 21333.33 khách/nhánh, nguồn [`reports/tables/srm.csv`](../reports/tables/srm.csv)):

| Nhánh (`segment`) | Quan sát (`observed`) | Kỳ vọng (`expected`) | Tỷ trọng quan sát (`observed_share`) |
|---|---:|---:|---:|
| `Mens E-Mail` | 21307 | 21333.333333 | 0.332922 (33.29%) |
| `No E-Mail` | 21306 | 21333.333333 | 0.332906 (33.29%) |
| `Womens E-Mail` | 21387 | 21333.333333 | 0.334172 (33.42%) |

- Thống kê kiểm định: $\chi^2 = 0.202531$, bậc tự do $\text{df} = 2$, $p = 0.903693$.
- Với ngưỡng báo động $\alpha = 0.001$: `alarm = False` ($p \gg 0.001$).
- **Kết luận SRM**: Không có bằng chứng Sample Ratio Mismatch; phân bổ số lượng khách hàng giữa ba nhánh phù hợp với thiết kế ngẫu nhiên hóa.

## 2. Cân bằng hiệp biến trước thử nghiệm (SMD)

Đánh giá standardized mean difference (SMD) trên 18 hiệp biến/mức phân loại cho hai cặp so sánh với nhánh đối chứng `No E-Mail` (tổng cộng 36 dòng trong [`reports/tables/balance_smd.csv`](../reports/tables/balance_smd.csv)):

- **Số hiệp biến có $|\text{SMD}| \ge 0.1$**: `0` / 36.
- **$|\text{SMD}|$ lớn nhất toàn bộ**: `0.016360` ($\text{SMD} = -0.016360$), tại `history_segment=2) $100 - $200` ở cặp `Mens E-Mail vs No E-Mail` (`mean_treated = 0.220162`, `mean_control = 0.226978`).
- **$|\text{SMD}|$ lớn nhất ở cặp `Womens E-Mail vs No E-Mail`**: `0.014286` ($\text{SMD} = -0.014286$), tại `history_segment=2) $100 - $200` (`mean_treated = 0.221022`, `mean_control = 0.226978`).
- Hai biến liên tục `recency` và `history` đều cân bằng sát mức 0 ($|\text{SMD}| \le 0.007613$ ở cả hai cặp).

![Baseline Covariate Balance (Love Plot)](../reports/figures/balance_love_plot.png)

## 3. Hiệp biến chuyển cho T-003

- **Không có** (không có hiệp biến nào có $|\text{SMD}| \ge 0.1$ cần đưa vào phân tích điều chỉnh mục 2.4).

## 4. Kết luận chung

Thí nghiệm **hợp lệ để phân tích tiếp**: kiểm định SRM không phát hiện lệch tỷ lệ phân nhánh ($p = 0.903693$) và toàn bộ hiệp biến trước thử nghiệm đều cân bằng tốt giữa các nhánh ($|\text{SMD}|_{\max} = 0.016360 < 0.1$).
