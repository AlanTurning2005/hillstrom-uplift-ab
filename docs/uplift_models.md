# Huấn luyện S/T/X-Learner và Chọn Mô hình trên Tập Valid (T-006)

> Quy trình chọn số cây tuân theo **D-011**: mọi mô hình nền LightGBM chọn `n_estimators` bằng **cross-validation 5 phần trong `train`** (dừng sớm 50 vòng, lấy trung vị rồi fit lại trên toàn `train`); tập `valid` chỉ dùng để chấm Qini và chọn mô hình; tập `test` chưa từng được đọc.

## 1. Bảng Qini trên tập `valid` và so sánh ghép cặp với `response_cv`

Bảng tổng hợp từ [`reports/tables/uplift_models_valid.csv`](../reports/tables/uplift_models_valid.csv) (`B = 1000`, `seed = 42`):

| Cặp so sánh | Vai trò | Mô hình | Qini | CI 95% | `tau_mean` | `tau_sd` | `share_neg` | `propensity` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `random` | `0.024502` | [`-0.009451`, `0.057616`] | — | — | — | — |
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `response_es_valid` (T-005) | `0.055140` | [`0.022579`, `0.086186`] | — | — | — | — |
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `response_cv` (D-011) | `0.054339` | [`0.021685`, `0.085409`] | — | — | — | — |
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `s_learner` | `0.071558` | [`0.038798`, `0.104942`] | `0.040342` | `0.030962` | `0.045795` | — |
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `t_learner` | `0.066581` | [`0.035164`, `0.100672`] | `0.044164` | `0.042035` | `0.135043` | — |
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `x_learner` | `0.071561` | [`0.038471`, `0.104765`] | `0.043954` | `0.029450` | `0.019325` | `0.500976` |
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `observed_ate` | — | — | `0.045022` | — | — | — |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `random` | `0.003772` | [`-0.027574`, `0.034171`] | — | — | — | — |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `response_es_valid` (T-005) | `0.045507` | [`0.009359`, `0.079084`] | — | — | — | — |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `response_cv` (D-011) | `0.041884` | [`0.005935`, `0.074303`] | — | — | — | — |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `s_learner` | `0.026949` | [`-0.008400`, `0.061899`] | `0.070351` | `0.022166` | `0.001056` | — |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `t_learner` | `0.007044` | [`-0.027737`, `0.043747`] | `0.076580` | `0.031935` | `0.019357` | — |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `x_learner` | `0.015906` | [`-0.018367`, `0.050264`] | `0.076067` | `0.008203` | `0.000000` | `0.500020` |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `observed_ate` | — | — | `0.076490` | — | — | — |

So sánh hiệu Qini ghép cặp trên cùng tập khách hàng `valid` ([`reports/tables/qini_diff_valid.csv`](../reports/tables/qini_diff_valid.csv), `B = 1000`, `seed = 42`):

| Cặp so sánh | Vai trò | Mô hình | So với `response_cv` (`diff` [CI 95%]) | So với `random` (`diff` [CI 95%]) |
|---|---|---|---|---|
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `s_learner` | `+0.017219` [`-0.016714`, `0.056610`] | `+0.047056` [`0.004105`, `0.093283`] |
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `t_learner` | `+0.012243` [`-0.023175`, `0.051550`] | `+0.042079` [`-0.003824`, `0.090077`] |
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `x_learner` | `+0.017222` [`-0.017846`, `0.054455`] | `+0.047059` [`0.001427`, `0.095486`] |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `s_learner` | `-0.014934` [`-0.044793`, `0.016135`] | `+0.023177` [`-0.024024`, `0.070377`] |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `t_learner` | `-0.034840` [`-0.074810`, `0.001805`] | `+0.003272` [`-0.046506`, `0.050369`] |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `x_learner` | `-0.025977` [`-0.056007`, `0.003502`] | `+0.012134` [`-0.035426`, `0.057867`] |

![Valid Qini Curves of Meta-Learners](../reports/figures/qini_models_valid.png)

**Trả lời trung thực câu hỏi mục tiêu:** Trên cặp chính `Womens E-Mail vs No E-Mail`, cả ba learner đều đạt Qini điểm cao hơn `response_cv` (`0.0666`–`0.0716` so với `0.0543`), trong đó `x_learner` và `s_learner` vượt `random` có ý nghĩa thống kê (CI ghép cặp hoàn toàn > `0`), nhưng hiệu so với `response_cv` (`+0.0172`) có CI chứa `0` (`[-0.0178, +0.0545]`), chưa đủ chắc chắn là vượt trội so với nhiễu mẫu trên `valid`. Trên cặp **khám phá (D-007)** `Mens E-Mail vs No E-Mail`, cả ba learner đều đạt Qini điểm thấp hơn `response_cv` (`0.0070`–`0.0269` so với `0.0419`), phù hợp với việc nhánh Mens có ATE lớn (`0.076490`) nhưng ít dị biệt CATE rõ rệt giữa các nhóm khách hàng.

## 2. Quy tắc chọn mô hình và kết quả lựa chọn

Quy tắc viết trước ([`reports/tables/model_selection.csv`](../reports/tables/model_selection.csv)): chọn learner có Qini điểm cao nhất trên `valid` trong tập ứng viên `{s_learner, t_learner, x_learner}` (`response_cv` và `random` là mốc đối chiếu, không dự thi).

- **Cặp chính (`Womens E-Mail vs No E-Mail`):** chọn `x_learner` (`valid_qini = 0.071561`, gần như hòa `s_learner = 0.071558`; `beats_response_ci = False`).
- **Cặp khám phá (D-007) (`Mens E-Mail vs No E-Mail`):** chọn `s_learner` (`valid_qini = 0.026949`; `beats_response_ci = False`).

## 3. Phân bố $\hat{\tau}(x)$ và giải thích cơ chế

![Distribution of Predicted Uplift on Valid](../reports/figures/tau_hist_valid.png)

Trên cặp chính (`observed_ate = 0.045022`): `s_learner` có `tau_mean = 0.040342` (kéo nhẹ về `0` so với ATE thực do cây điều chuẩn ít tách theo `treatment`, K2), `t_learner` có độ trải rộng lớn nhất (`tau_sd = 0.042035`, `13.50%` dự đoán âm) vì hiệu hai mô hình độc lập cộng dồn sai số ước lượng (K3), còn `x_learner` có `tau_mean = 0.043954` bám sát ATE nhất với `tau_sd = 0.029450` hẹp hơn, có thể do hồi quy làm mượt ở bước 2 (giả thuyết, chưa kiểm chứng riêng); đồng thời vì `propensity = 0.500976` gần 50/50 nên lợi thế của `x_learner` so với `s_learner`/`t_learner` chỉ khiêm tốn như dự đoán trước ở K4.

## 4. Kiểm chứng bán mô phỏng và hồ sơ nhóm Top 10%

Trên dữ liệu bán mô phỏng từ đặc trưng `train` (chia 70/30 độc lập với `SEED + 1`, [`reports/tables/semisynth_learners.csv`](../reports/tables/semisynth_learners.csv)), cả ba learner khôi phục tốt $\tau$ thật (`corr_tau` từ `0.879893` đến `0.924627`, `rmse_tau` từ `0.018993` đến `0.024236`), trong đó `x_learner` đạt RMSE thấp nhất (`0.018993`, Qini `0.106710` gần sát `tau_true = 0.105706`).

So sánh nhóm Top 10% $\hat{\tau}$ của `x_learner` (`n = 854`) với 90% còn lại (`n = 7684`) trên tập `valid` cặp chính ([`reports/tables/uplift_top_profile_valid.csv`](../reports/tables/uplift_top_profile_valid.csv)): nhóm Top 10% gồm `100.0%` khách từng mua hàng nữ (`share_womens = 1.000000` so với `0.500260`), ít mua hàng nam (`0.104215` so với `0.598386`), chi tiêu lịch sử cao hơn (`mean_history = 341.339707` so với `226.795302`), mua gần đây kém hơn đôi chút (`mean_recency = 7.132319` so với `5.670094`), tỷ lệ khách mới cao hơn (`share_newbie = 0.637002` so với `0.486075`), và tập trung nhiều hơn ở `Surburban` (`0.570258` so với `0.439615`) và `Web`/`Multichannel` (`0.488290` / `0.175644`).

## 5. Số cây do CV chọn và đối chiếu D-011

Từ [`reports/tables/cv_iterations.csv`](../reports/tables/cv_iterations.csv) (không mô hình nào chạm trần `2000` cây, `hit_cap = False` toàn bộ):
- Cặp chính (`Womens E-Mail vs No E-Mail`): `response_cv.mu1 = 55`, `s_learner.mu = 85`, `t_learner` (`mu0 = 56`, `mu1 = 55`), `x_learner` (`mu0 = 56`, `mu1 = 55`, `tau0 = 30`, `tau1 = 38`).
- Cặp **khám phá (D-007)** (`Mens E-Mail vs No E-Mail`): `response_cv.mu1 = 46`, `s_learner.mu = 73`, `t_learner` (`mu0 = 56`, `mu1 = 46`), `x_learner` (`mu0 = 56`, `mu1 = 46`, `tau0 = 6`, `tau1 = 15` — số cây rất nhỏ cho thấy tín hiệu CATE yếu).
- So `response_es_valid` (dừng sớm trên `valid` như T-005) với `response_cv` (D-011): `0.055140` giảm nhẹ xuống `0.054339` ở Womens, và `0.045507` xuống `0.041884` ở Mens — cùng chiều với dự kiến, dù mức chênh nằm trong nhiễu mẫu.

## 6. Giới hạn và tóm tắt cho người không chuyên

- **Giới hạn:** (1) Qini của mô hình thắng trên `valid` (`0.071561` ở Womens) vẫn mang thiên lệch lạc quan chọn lọc (*winner's curse*, K5) vì ta lấy cực đại trên 3 mô hình; kết quả cuối cùng sẽ được chấm một lần duy nhất trên `test` ở T-007. (2) Trong X-learner, $D^1$ và $D^0$ được tính trong mẫu từ $\hat{\mu}_0, \hat{\mu}_1$ thay vì *cross-fitting*, có thể làm co nhẹ phần dư huấn luyện bước 2. (3) Mọi nhận định ở cặp `Mens E-Mail vs No E-Mail` chỉ mang tính **khám phá (D-007)**.
- **Cho người không chuyên:** Trên chiến dịch email nữ, các mô hình chuyên tìm "người dễ bị thuyết phục" xếp hạng tốt hơn hẳn gửi ngẫu nhiên và nhỉnh hơn nhẹ so với cách chọn người hay truy cập (`visit`), nhưng mức hơn chưa đủ lớn để chắc chắn vượt qua nhiễu ngẫu nhiên nên cần kiểm tra một lần cuối trên tập `test` ở bước sau.
