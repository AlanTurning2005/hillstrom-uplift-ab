# Kết quả phân tích A/B (T-003)

Thử nghiệm hợp lệ từ T-002 (không phát hiện SRM, toàn bộ hiệp biến trước thử nghiệm cân bằng tốt). Dưới đây là kết quả ước lượng hiệu ứng trung bình (ATE) theo kế hoạch phân tích đã khóa trước ([`analysis_plan.md`](analysis_plan.md), mục 2).

## 1. Hiệu ứng chính (`visit` — họ chính, hiệu chỉnh Holm FWER = 0.05)

Họ kiểm định chính gồm 2 so sánh `{C1: Womens E-Mail vs No E-Mail, C2: Mens E-Mail vs No E-Mail}` trên outcome `visit`, hiệu chỉnh đa kiểm định theo Holm (nguồn [`reports/tables/ab_effects.csv`](../reports/tables/ab_effects.csv)):

| So sánh | $n_T$ | $n_C$ | Tỷ lệ nhánh gửi | Tỷ lệ `No E-Mail` | Hiệu tuyệt đối $\hat\Delta$ [CI 95%] | Lift tương đối [CI 95%] | $p_{\text{raw}}$ | $p_{\text{Holm}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **C1: Womens vs No** | 21,387 | 21,306 | 15.14% (`0.151400`) | 10.62% (`0.106167`) | **+4.52 pp** (`0.045233`) [`0.038894`, `0.051572`] | **+42.61%** [`35.44%`, `49.77%`] | `1.92e-44` | `1.92e-44` |
| **C2: Mens vs No** | 21,307 | 21,306 | 18.28% (`0.182757`) | 10.62% (`0.106167`) | **+7.66 pp** (`0.076590`) [`0.069954`, `0.083226`] | **+72.14%** [`63.84%`, `80.44%`] | `2.71e-113` | `5.42e-113` |
| *Mô tả: Womens vs Mens* | 21,387 | 21,307 | 15.14% (`0.151400`) | 18.28% (`0.182757`) | **-3.14 pp** (`-0.031356`) [`-0.038428`, `-0.024285`] | — | — | — |

Cả hai chiến dịch email đều làm tăng tỷ lệ truy cập (`visit`) rõ rệt so với không gửi email, sau khi đã kiểm soát FWER bằng Holm ($p_{\text{Holm}} \ll 0.05$). Trong đó, nhóm `Mens E-Mail` có tỷ lệ truy cập cao hơn `Womens E-Mail` khoảng 3.14 điểm phần trăm (mô tả).

## 2. Hiệu ứng phụ (`conversion` và `spend` — họ phụ, hiệu chỉnh BH FDR = 0.05)

Họ phụ gồm 4 kiểm định `{C1, C2} × {conversion, spend}`, hiệu chỉnh theo Benjamini–Hochberg (FDR 0.05; `spend` dùng Welch t-test cho p-value và bootstrap percentile B = 2000 cho CI 95%):

| So sánh | Outcome | Nhánh gửi | `No E-Mail` | Hiệu tuyệt đối $\hat\Delta$ [CI 95%] | Lift tương đối [CI 95%] | $p_{\text{raw}}$ | $p_{\text{BH}}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **C1: Womens vs No** | `conversion` | 0.88% (`0.008837`) | 0.57% (`0.005726`) | **+0.31 pp** (`0.003111`) [`0.001499`, `0.004723`] | **+54.33%** [`19.32%`, `89.34%`] | `1.56e-04` | `2.08e-04` |
| **C2: Mens vs No** | `conversion` | 1.25% (`0.012531`) | 0.57% (`0.005726`) | **+0.68 pp** (`0.006805`) [`0.005000`, `0.008610`] | **+118.84%** [`72.15%`, `165.53%`] | `1.47e-13` | `5.88e-13` |
| **C1: Womens vs No** | `spend` (USD) | `1.077202` | `0.652789` | **+0.424 USD** [`0.151902`, `0.686149`] | — | `1.13e-03` | `1.13e-03` |
| **C2: Mens vs No** | `spend` (USD) | `1.422617` | `0.652789` | **+0.770 USD** [`0.484022`, `1.051727`] | — | `1.16e-07` | `2.33e-07` |

![Hillstrom A/B Treatment Effects (95% CI)](../reports/figures/ab_effects_forest.png)

## 3. Khả năng phát hiện hiệu ứng (MDE, $\alpha = 0.05$ hai phía, power = 80%)

Tính theo cỡ mẫu thực tế của C1 ($n_T = 21,387$, $n_C = 21,306$) và phương sai/tỷ lệ nền của nhánh `No E-Mail` (nguồn [`reports/tables/mde.csv`](../reports/tables/mde.csv)):

- **`visit`** (nền `0.106167`): Thí nghiệm đủ sức phát hiện hiệu ứng $\ge 0.008354$ (**0.84 điểm %**, tương ứng lift tương đối $\ge 7.87\%$).
- **`conversion`** (nền `0.005726`): Thí nghiệm đủ sức phát hiện hiệu ứng $\ge 0.002046$ (**0.20 điểm %**, tương ứng lift tương đối $\ge 35.73\%$).
- **`spend`** (nền `0.652789` USD, phương sai mẫu `134.286372`): Thí nghiệm đủ sức phát hiện hiệu ứng $\ge 0.314248$ **USD/khách** (tương ứng mức tăng tương đối $\ge 48.14\%$).
- **Cỡ mẫu cho hiệu ứng nhỏ ở `conversion`**: Để phát hiện mức tăng `conversion` $\delta = 0.001$ (0.1 điểm %), cần tối thiểu **89,373 khách hàng mỗi nhánh** (khoảng gấp 4.2 lần cỡ nhánh hiện tại).

## 4. Hồi quy điều chỉnh hiệp biến cho `visit` (phân tích phụ, ước lượng Lin + HC2)

Điều chỉnh theo 7 hiệp biến trước thử nghiệm (`recency`, `history`, `mens`, `womens`, `newbie`, `zip_code`, `channel`; bỏ `history_segment`), nguồn [`reports/tables/ab_adjusted_visit.csv`](../reports/tables/ab_adjusted_visit.csv):

| So sánh | $\hat\Delta_{\text{unadj}}$ (`se_unadj`) | CI 95% chưa điều chỉnh | $\hat\tau_{\text{adj}}$ (`se_adj`) | CI 95% sau điều chỉnh | `se_ratio` |
|---|---:|---:|---:|---:|---:|
| **C1: Womens vs No** | `0.045233` (`0.003234`) | [`0.038894`, `0.051572`] | `0.045410` (`0.003188`) | [`0.039161`, `0.051658`] | `0.985676` (-1.43% SE) |
| **C2: Mens vs No** | `0.076590` (`0.003386`) | [`0.069954`, `0.083226`] | `0.076060` (`0.003336`) | [`0.069522`, `0.082597`] | `0.985205` (-1.48% SE) |

Điều chỉnh hiệp biến chỉ làm SE và độ rộng CI hẹp đi khoảng 1.4%–1.5% (`se_ratio` $\approx 0.985$), trong khi ước lượng điểm gần như không đổi. Kết luận chính vẫn giữ nguyên theo ước lượng chưa điều chỉnh ở mục 1.

## 5. Kết luận cho người không chuyên

Gửi email **thực sự làm tăng** cả lượt truy cập website, tỷ lệ mua hàng và doanh thu bình quân trên mỗi khách trong 2 tuần sau chiến dịch:
- Với mỗi **1,000 khách hàng** nhận email nữ (`Womens E-Mail`) thay vì không nhận email, có thêm khoảng **45 lượt truy cập** (khoảng tin cậy 95%: 39–52), thêm khoảng **3.1 đơn mua hàng** (khoảng tin cậy 95%: 1.5–4.7), và tạo ra thêm khoảng **424 USD** doanh thu (khoảng tin cậy 95%: 152–686 USD; đây là doanh thu gộp, chưa trừ chi phí gửi email hay giá vốn nên không phải lợi nhuận).
- Với mỗi **1,000 khách hàng** nhận email nam (`Mens E-Mail`), mức tăng còn cao hơn: thêm khoảng **77 lượt truy cập** (khoảng tin cậy 95%: 70–83), thêm khoảng **6.8 đơn mua hàng** (khoảng tin cậy 95%: 5.0–8.6), và tạo ra thêm khoảng **770 USD** doanh thu (khoảng tin cậy 95%: 484–1,052 USD; đây là doanh thu gộp, chưa trừ chi phí gửi email hay giá vốn nên không phải lợi nhuận).
- Thí nghiệm có đủ cỡ mẫu để phát hiện các thay đổi cỡ 0.84 điểm % cho truy cập, 0.20 điểm % cho chuyển đổi và 0.31 USD/khách cho chi tiêu; nếu muốn đo các hiệu ứng nhỏ hơn nữa trên tỷ lệ mua hàng (như 0.1 điểm %), cần quy mô khoảng 89.4 nghìn khách mỗi nhánh.
