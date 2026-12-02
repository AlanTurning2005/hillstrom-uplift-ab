# Kết quả Đánh giá Một lần trên Tập Test (T-007)

> Tập `test` được mở **đúng một lần** (`reports/tables/TEST_OPENED.txt`, sau khi `reports/tables/test_protocol.csv` đã ghi xuống đĩa). Mọi mô hình và lưới ngân sách `k ∈ {10%, 20%, 30%, 50%, 100%}` đều cố định từ T-006 và D-013; không có bước chọn mô hình hay tinh chỉnh nào trên `test`. Theo D-013, báo cáo chỉ trình bày các đại lượng đo được từ dữ liệu (`Qini`, `visit` và `spend` tăng thêm ước lượng bằng IPW), **không** tính lợi nhuận hay giả định chi phí.

## 1. Hệ số Qini trên `test` và mức "co lại" so với `valid`

Tổng hợp từ [`reports/tables/qini_test.csv`](../reports/tables/qini_test.csv), [`reports/tables/qini_diff_test.csv`](../reports/tables/qini_diff_test.csv) và đối chiếu với [`reports/tables/uplift_models_valid.csv`](../reports/tables/uplift_models_valid.csv) (`B = 1000`, `seed = 42`):

| Cặp so sánh | Vai trò | Mô hình | Qini `valid` (T-006) | Qini `test` [CI 95%] | Hiệu ghép cặp `test` vs `response_cv` [CI 95%] | Hiệu ghép cặp `test` vs `random` [CI 95%] |
|---|---|---|---:|---:|---:|---:|
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `x_learner` | `0.071561` | `0.037834` [`0.003248`, `0.071591`] | `+0.003138` [`-0.034958`, `0.041096`] | `+0.039983` [`-0.008747`, `0.086411`] |
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `response_cv` | `0.054339` | `0.034696` [`0.000442`, `0.068501`] | — | — |
| `Womens E-Mail vs No E-Mail` | Chính (`primary`) | `random` | `0.024502` | `-0.002148` [`-0.036577`, `0.033735`] | — | — |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `s_learner` | `0.026949` | `-0.005880` [`-0.040381`, `0.027428`] | `-0.013795` [`-0.043123`, `0.016495`] | `-0.018740` [`-0.067807`, `0.028085`] |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `response_cv` | `0.041884` | `0.007915` [`-0.024506`, `0.039718`] | — | — |
| `Mens E-Mail vs No E-Mail` | **Khám phá (D-007)** | `random` | `0.003772` | `0.012860` [`-0.019831`, `0.045251`] | — | — |

![Test Qini Curves](../reports/figures/qini_test.png)

- **Hiện tượng co lại khi sang `test`:** Trên cặp chính `Womens E-Mail vs No E-Mail`, Qini của `x_learner` giảm gần một nửa từ `0.071561` (`valid`) xuống `0.037834` (`test`), còn `response_cv` giảm từ `0.054339` xuống `0.034696` — phản ánh đúng hiệu ứng *winner's curse* khi chọn mô hình trên `valid` cộng với nhiễu mẫu hữu hạn. Dù vậy, khoảng tin cậy 95% của Qini `x_learner` trên `test` (`[0.003248, 0.071591]`) vẫn nằm hoàn toàn phía trên `0`.
- **Cặp khám phá (D-007) `Mens E-Mail vs No E-Mail`:** Cả `s_learner` (`-0.005880`) lẫn `response_cv` (`0.007915`) đều có CI chứa `0` trên `test`, không phân biệt được với xếp hạng ngẫu nhiên (`0.012860`).

## 2. Visit và Spend tăng thêm theo Top-k% (Cặp chính `Womens E-Mail vs No E-Mail`)

Ước lượng IPW trung bình trên mỗi khách hàng của tập `test` từ [`reports/tables/topk_test.csv`](../reports/tables/topk_test.csv) và hiệu ghép cặp từ [`reports/tables/topk_diff_test.csv`](../reports/tables/topk_diff_test.csv) (`B = 1000`, `seed = 42`):

| `k` | Chiến lược / Mô hình | `visit` tăng thêm [CI 95%] | Capture `visit` | `spend` tăng thêm USD [CI 95%] | Capture `spend` | Hiệu `visit` `x_learner − response_cv` [CI 95%] | Hiệu `visit` `x_learner − random` [CI 95%] |
|---:|---|---:|---:|---:|---:|---:|---:|
| `10%` | `x_learner` | `0.004160` [`-0.001224`, `0.009077`] | `9.16%` | `0.090889` [`-0.031351`, `0.224896`] | `21.17%` | `-0.004886` [`-0.011683`, `0.001899`] | `-0.000379` [`-0.005391`, `0.004287`] |
| `10%` | `response_cv` | `0.009046` [`0.002721`, `0.015133`] | `19.93%` | `0.018616` [`-0.074491`, `0.107565`] | `4.34%` | — | — |
| `10%` | `random_expected` | `0.004539` [`0.003132`, `0.005830`] | `10.00%` | `0.042942` [`-0.011462`, `0.090910`] | `10.00%` | — | — |
| `20%` | `x_learner` | `0.006215` [`-0.000339`, `0.012777`] | `13.69%` | `0.166927` [`0.005174`, `0.334290`] | `38.87%` | `-0.006505` [`-0.015188`, `0.002148`] | `-0.002864` [`-0.008916`, `0.003175`] |
| `20%` | `response_cv` | `0.012720` [`0.004306`, `0.021139`] | `28.02%` | `0.088278` [`-0.098702`, `0.297986`] | `20.56%` | — | — |
| `20%` | `random_expected` | `0.009079` [`0.006265`, `0.011661`] | `20.00%` | `0.085885` [`-0.022925`, `0.181820`] | `20.00%` | — | — |
| `30%` | `x_learner` | `0.017633` [`0.009206`, `0.025833`] | `38.84%` | `0.249471` [`-0.013586`, `0.523751`] | `58.09%` | `-0.001118` [`-0.010740`, `0.008726`] | `+0.004015` [`-0.003181`, `0.010758`] |
| `30%` | `response_cv` | `0.018751` [`0.009160`, `0.028585`] | `41.31%` | `0.051755` [`-0.265972`, `0.363889`] | `12.05%` | — | — |
| `30%` | `random_expected` | `0.013618` [`0.009397`, `0.017491`] | `30.00%` | `0.128827` [`-0.034387`, `0.272730`] | `30.00%` | — | — |
| `50%` | `x_learner` | `0.035319` [`0.024307`, `0.045619`] | `77.80%` | `0.287522` [`-0.000195`, `0.593426`] | `66.96%` | `+0.008718` [`0.000751`, `0.016676`] | `+0.012622` [`0.005121`, `0.019656`] |
| `50%` | `response_cv` | `0.026601` [`0.015132`, `0.038310`] | `58.60%` | `0.107782` [`-0.286235`, `0.458980`] | `25.10%` | — | — |
| `50%` | `random_expected` | `0.022697` [`0.015662`, `0.029152`] | `50.00%` | `0.214712` [`-0.057311`, `0.454549`] | `50.00%` | — | — |
| `100%` | Gửi tất cả (IPW = ATE) | `0.045394` [`0.031324`, `0.058303`] | `100.00%` | `0.429423` [`-0.114623`, `0.909098`] | `100.00%` | `0.000000` [`0`, `0`] | `0.000000` [`0`, `0`] |

*(Đối chiếu `observed_ate` trên `test` cặp chính: `visit = 0.045394` với CI Wald `[0.031220, 0.059568]`, `spend = 0.429423` với CI bootstrap `[-0.114623, 0.909098]`, trùng khít dòng `k = 100%`. Với mọi cặp hiệu `spend` giữa `x_learner` và `response_cv` hoặc `random_expected` trên `test`, toàn bộ CI 95% đều chứa `0` — xem [`topk_diff_test.csv`](../reports/tables/topk_diff_test.csv). Trên `valid` trong [`topk_valid.csv`](../reports/tables/topk_valid.csv), `x_learner` đạt capture `visit` là `36.23%` tại `k = 20%` và `55.90%` tại `k = 30%`, cao hơn đáng kể so với `test` ở `k = 20–30%`.)*

Với cặp **khám phá (D-007)** `Mens E-Mail vs No E-Mail` ([`topk_test.csv`](../reports/tables/topk_test.csv)): `observed_ate` trên `test` là `0.076743` (`visit`, CI `[0.061904, 0.091581]`) và `0.576114` USD (`spend`, CI `[0.068480, 1.155260]`), nhưng `s_learner` không vượt `response_cv` hay `random_expected` ở bất kỳ mức `k` nào (`capture visit` `22.94%` ở `k = 20%`, `29.36%` ở `k = 30%`, `45.57%` ở `k = 50%`).

![Primary Pair Top-k IPW Gains on Test](../reports/figures/topk_test.png)

## 3. Trả lời trực tiếp các câu hỏi mục tiêu

1. **Mô hình uplift có xếp hạng tốt hơn ngẫu nhiên và `response` trên `test` không?**
   - **So với đường chéo ngẫu nhiên:** Trên cặp chính `Womens`, `x_learner` đạt Qini `0.037834` với CI 95% `[0.003248, 0.071591]` hoàn toàn > `0` (xếp hạng tổng thể tốt hơn chọn ngẫu nhiên); tuy nhiên khi so ghép cặp trực tiếp với một mẫu điểm `random` (`-0.002148`), hiệu `+0.039983` có CI `[-0.008747, 0.086411]` hơi chạm `0`. Ở mức ngân sách `k = 50%`, `x_learner` vượt `random_expected` rõ rệt về `visit` (`+0.012622`, CI `[0.005121, 0.019656]`), còn ở `k = 10–30%` thì chưa đủ bằng chứng tách khỏi ngẫu nhiên. Trên cặp **khám phá (D-007)** `Mens`, không có bằng chứng vượt ngẫu nhiên.
   - **So với `response_cv`:** **Không đủ bằng chứng** để kết luận `x_learner` xếp hạng tốt hơn `response_cv` trên toàn tập `test` (hiệu Qini ghép cặp `+0.003138`, CI `[-0.034958, 0.041096]`). Ở ngưỡng hẹp `k = 10%` và `20%`, `response_cv` có điểm ước lượng `visit` cao hơn `x_learner` (`0.009046` vs `0.004160` và `0.012720` vs `0.006215`, tuy CI hiệu chứa `0`); đến `k = 50%`, `x_learner` mới vượt `response_cv` về `visit` (`+0.008718`, CI `[0.000751, 0.016676]`, phù hợp với [`uplift_decile_test.csv`](../reports/tables/uplift_decile_test.csv) khi các decile 3–5 của `x_learner` có uplift cao `0.0827`–`0.1015`).

2. **Nếu chỉ gửi 20–30% khách theo mô hình, thu được bao nhiêu phần hiệu ứng?**
   - Trên cặp chính `Womens` theo `x_learner`:
     - Tại **`k = 20%`**: thu được **`13.69%`** hiệu ứng `visit` (`0.006215`, CI `[-0.000339, 0.012777]`, chưa khác `0` và thấp hơn `28.02%` của `response_cv`) và **`38.87%`** hiệu ứng `spend` (`0.166927` USD, CI `[0.005174, 0.334290]`).
     - Tại **`k = 30%`**: thu được **`38.84%`** hiệu ứng `visit` (`0.017633`, CI `[0.009206, 0.025833]`, xấp xỉ `41.31%` của `response_cv`) và **`58.09%`** hiệu ứng `spend` (`0.249471` USD, CI `[-0.013586, 0.523751]`, CI chứa `0`).
   - *(Tham chiếu thêm tại **`k = 50%`**: `x_learner` thu được **`77.80%`** hiệu ứng `visit` và **`66.96%`** hiệu ứng `spend`.)*

## 4. Giới hạn và Tóm tắt cho người không chuyên

- **Giới hạn:** (1) `spend` rất thưa (phần lớn khách chi `0` USD, cỡ mẫu `test` ít người mua), nên mọi CI của `spend` đều rất rộng và hầu hết chứa `0` (ngay cả gửi tất cả `0.429423` USD cũng có CI `[-0.114623, 0.909098]`) — dữ liệu chưa đủ cỡ mẫu để tách tín hiệu `spend` ở từng lát cắt `k`. (2) Mô hình được huấn luyện để xếp hạng theo `visit`, không tối ưu trực tiếp cho `spend`. (3) Mô hình chỉ được fit trên `train` (60% dữ liệu) theo quy trình chốt trước, chưa fit lại trên `train + valid`. (4) Tập dữ liệu không có thông tin chi phí gửi email hay biên lợi nhuận nên báo cáo không kết luận về lợi nhuận hoặc ngân sách tối ưu (D-013). (5) Mọi kết quả của `Mens E-Mail vs No E-Mail` chỉ mang tính **khám phá (D-007)**, không dùng cho kết luận chính.
- **Tóm tắt cho người không chuyên:** Trên chiến dịch email nữ, mô hình tìm "người dễ bị thuyết phục" vẫn giữ được khả năng xếp hạng tốt hơn ngẫu nhiên trên tập kiểm tra cuối cùng (dù yếu hơn so với lúc thử nghiệm), nhưng không tỏ ra vượt trội hơn hẳn cách chọn "người hay truy cập (`visit`)", và nếu chỉ gửi cho nhóm đầu bảng thì mới gom được: gửi 20% khách → khoảng 14% lượng truy cập tăng thêm; gửi 30% khách → khoảng 39% (trong khi nếu mở rộng tới 50% khách hàng thì thu được khoảng 78% lượng truy cập tăng thêm).
