# Thiết lập Đánh giá, Kiểm chứng Thước đo Qini và Các Mốc So sánh (T-005)

## 1. Phép chia cố định Train / Valid / Test

Toàn bộ dữ liệu được chia một lần theo tỷ lệ `60 / 20 / 20`, phân tầng theo `segment × visit` (`seed = 42`) để hai cặp phân tích dùng chung nhóm đối chứng `No E-Mail` trong từng tập (D-007). Tập `test` được khóa đến T-007 và không đọc outcome (`visit_rate` để trống).

- **File chỉ số**: `data/processed/split.csv`
- **SHA-256**: `fe8502aef7726bcfda7d12c68b9882843813035a2536a29eb79a49352a9bceb5`
- **Nguồn bảng**: [`reports/tables/split_summary.csv`](../reports/tables/split_summary.csv)

| Tập (`split`) | Nhánh (`segment`) | Số khách (`n_customers`) | Tỷ trọng trong tập (`share_within_split`) | Tỷ lệ visit (`visit_rate`) |
|---|---|---:|---:|---:|
| `train` | `Mens E-Mail` | 12784 | 0.332917 | 0.182728 |
| `train` | `Womens E-Mail` | 12833 | 0.334193 | 0.151407 |
| `train` | `No E-Mail` | 12783 | 0.332891 | 0.106157 |
| `valid` | `Mens E-Mail` | 4262 | 0.332969 | 0.182778 |
| `valid` | `Womens E-Mail` | 4276 | 0.334062 | 0.151310 |
| `valid` | `No E-Mail` | 4262 | 0.332969 | 0.106288 |
| `test` | `Mens E-Mail` | 4261 | 0.332891 | *(khóa đến T-007)* |
| `test` | `Womens E-Mail` | 4278 | 0.334219 | *(khóa đến T-007)* |
| `test` | `No E-Mail` | 4261 | 0.332891 | *(khóa đến T-007)* |

## 2. Kiểm chứng thước đo Qini trên dữ liệu bán mô phỏng

Sử dụng đặc trưng của tập `train` (không dùng `visit` thật), sinh $\tau(x)$ và $p_0(x)$ đã biết (`seed = 42`, bootstrap `B = 1000`; nguồn [`reports/tables/semisynth_qini.csv`](../reports/tables/semisynth_qini.csv)):

| Điểm xếp hạng (`score_name`) | Qini (`qini`) | CI 95% (`[ci_low, ci_high]`) |
|---|---:|---:|
| `tau_true` ($\tau$ thật) | `0.107684` | [`0.091824`, `0.122026`] |
| `response` ($p_0 + \tau$) | `0.092102` | [`0.075300`, `0.108319`] |
| `tau_noisy` ($\tau + \mathcal{N}(0, 0.05)$) | `0.084553` | [`0.066892`, `0.101405`] |
| `random` (ngẫu nhiên) | `0.001915` | [`-0.015685`, `0.018062`] |
| `tau_reverse` ($-\tau$) | `-0.107790` | [`-0.122286`, `-0.091690`] |

![Semi-Synthetic Qini Verification](../reports/figures/qini_semisynth.png)

Thước đo Qini xếp đúng thứ tự mong đợi (`tau_true > tau_noisy > random > tau_reverse`), với xếp hạng ngẫu nhiên sát `0` (CI chứa `0`) và xếp hạng ngược mang dấu âm đối xứng.

## 3. Các mốc so sánh trên tập Valid

Mỗi mô hình được chấm bằng hệ số Qini chuẩn hóa (`negative_effect=True`) kèm khoảng tin cậy bootstrap phân tầng theo nhánh (`B = 1000`, `seed = 42`; nguồn [`reports/tables/qini_baselines_valid.csv`](../reports/tables/qini_baselines_valid.csv) và [`reports/tables/uplift_decile_valid.csv`](../reports/tables/uplift_decile_valid.csv)):

| Cặp so sánh | Vai trò | Mô hình | Qini (`qini`) | CI 95% (`[ci_low, ci_high]`) | `best_iteration` |
|---|---|---|---:|---:|---:|
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `random` | `0.024502` | [`-0.009451`, `0.057616`] | — |
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `response` | `0.055140` | [`0.022579`, `0.086186`] | `54` |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `random` | `0.003772` | [`-0.027574`, `0.034171`] | — |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `response` | `0.045507` | [`0.009359`, `0.079084`] | `59` |

![Hillstrom Valid-Split Baselines](../reports/figures/qini_baselines_valid.png)

Trên bảng thập phân vị của `response` model (`uplift_decile_valid.csv`), nhóm đầu (`bin = 1`) có tỷ lệ `visit` khi gửi cao nhất (`0.287770` ở cặp chính; `0.316785` ở cặp khám phá D-007) nhưng tỷ lệ nền không gửi cũng cao nhất (`0.169336` và `0.190698`), và uplift không đơn điệu qua các nhóm giữa (ví dụ ở cặp chính, `bin = 4` đạt `0.083520` cao hơn `bin = 2` là `0.054315`, còn `bin = 6` là `0.000241`). Đây là vạch mốc mà các mô hình uplift ở T-006 cần vượt qua trên tập `valid`.

## 4. Tóm tắt cho người không chuyên

Trước khi xây mô hình chọn đúng người dễ bị thuyết phục bởi email, chúng tôi đã khóa riêng một phần dữ liệu để kiểm tra cuối cùng, kiểm tra thước đo chấm điểm xếp đúng thứ tự trên bài kiểm tra bán mô phỏng có sẵn đáp án, và đo được vạch xuất phát mà mô hình dự đoán người hay truy cập (`visit`, `response`) đang đạt trên tập kiểm định.
