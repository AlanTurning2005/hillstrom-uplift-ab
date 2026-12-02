# Mô phỏng Peeking và Ngưỡng Pocock (T-004)

Mô phỏng A/A kiểm định hai nhánh giống hệt nhau (cùng tỷ lệ `visit` nền `0.106167`, cỡ mẫu `21,306` khách/nhánh như nhánh `No E-Mail`), lặp `10,000` lần cho mỗi số lần xem $K$ (nguồn [`reports/tables/peeking_fpr.csv`](../reports/tables/peeking_fpr.csv)). Vì giả thuyết không $H_0$ đúng theo cách dựng, mọi lần bác bỏ với ngưỡng $|z| > 1.959964$ ($\alpha = 0.05$) đều là báo động giả.

## 1. Tỷ lệ báo động giả (FPR) khi xem kết quả nhiều lần (`seed = 42`)

| Số lần xem $K$ | FPR | Sai số Monte Carlo (`mc_se`) | Khoảng tin cậy 95% Monte Carlo |
|---:|---:|---:|---:|
| 1 | `0.0519` (5.19%) | `0.002218` | [`0.047552`, `0.056248`] |
| 2 | `0.0812` (8.12%) | `0.002731` | [`0.075847`, `0.086553`] |
| 5 | `0.1375` (13.75%) | `0.003444` | [`0.130750`, `0.144250`] |
| 10 | `0.1979` (19.79%) | `0.003984` | [`0.190091`, `0.205709`] |
| 20 | `0.2443` (24.43%) | `0.004297` | [`0.235879`, `0.252721`] |

![Sequential Peeking Inflates FPR vs Pocock Constant Correction](../reports/figures/peeking_fpr.png)

## 2. Hiệu chỉnh ngưỡng Pocock ($K = 10$) và kiểm chứng độc lập

Từ phân vị 95% của $\max_{k \le 10} |z_k|$ trên mô phỏng `calib_seed = 42`, ta thu được ngưỡng hằng số Pocock (nguồn [`reports/tables/pocock_calibration.csv`](../reports/tables/pocock_calibration.csv)):
- **Ngưỡng $c$**: `2.564183` (giá trị tham chiếu Pocock 1977: `2.555`; tương ứng p danh nghĩa mỗi lần xem `0.010342`).
- **Kiểm chứng trên bộ mô phỏng độc lập (`verify_seed = 43`, `10,000` lần)**: FPR giảm từ `0.1979` xuống còn **`0.0483`** (`4.83%`, `verify_mc_se = 0.002144`, khoảng tin cậy 95% Monte Carlo [`0.044098`, `0.052502`]), trở về đúng mức danh nghĩa `0.05`.

![30 Simulated A/A Z-Trajectories](../reports/figures/peeking_paths.png)

Trên biểu đồ quỹ đạo $z$ ($K = 20$, `seed = 42`), các đường tô đỏ là những ca "dừng oan": thống kê $z$ dao động vượt ngưỡng $\pm 1.96$ ở giữa chừng nhưng đến lần xem cuối lại quay về trong khoảng an toàn. Khi dừng sớm ngay lần đầu thấy $p < 0.05$, ta giữ lại sai lầm đó vĩnh viễn.

## 3. Tóm tắt cho người không chuyên

Nếu bạn xem kết quả mỗi ngày trong 10 ngày và dừng ngay khi thấy "có ý nghĩa thống kê" ($p < 0.05$), cứ khoảng 5 thí nghiệm hoàn toàn vô dụng thì có gần 1 thí nghiệm bị báo nhầm là thành công (`19.79%`, thay vì `5%`). Muốn giữ quyền xem 10 lần mà vẫn kiểm soát rủi ro báo động giả ở mức `5%`, cần nâng chuẩn khắt khe hơn ở mọi lần xem (`|z| > 2.564183`, tương ứng `p < 0.010342`), chấp nhận đánh đổi một phần độ nhạy (power) ở lần xem cuối.
