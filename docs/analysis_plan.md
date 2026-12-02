# Kế hoạch phân tích (chốt trước)

> Kế hoạch này được khóa ngày 2026-11-28, **trước khi** xem bất kỳ outcome nào theo nhánh (phase T-003 là lần đầu).
> Nội dung dưới đây giữ nguyên bản đã khóa. Hai chỗ được sửa sau đó (mục 4: cách chọn số cây; mục 5: bỏ lợi nhuận giả định)
> ghi trong [decisions.md](decisions.md), kèm thời điểm sửa so với lúc xem kết quả.
>
> Các phase: T-001 dữ liệu, T-002 kiểm tra hợp lệ, T-003 A/B, T-004 peeking, T-005 chia dữ liệu và mốc so sánh,
> T-006 uplift models (valid), T-007 đánh giá trên test, T-008 báo cáo.

## 0. Dữ liệu và đơn vị
- Hillstrom MineThatData E-Mail Challenge (2008): khoảng 64.000 khách đã mua trong 12 tháng gần nhất,
  được chia ngẫu nhiên vào 3 nhánh `segment` ∈ {Mens E-Mail, Womens E-Mail, No E-Mail}.
  Outcome đo trong 2 tuần sau khi gửi: `visit` (0/1), `conversion` (0/1), `spend` (USD).
  *Đã kiểm trên file thật ở T-001: 64.000 dòng, 3 nhánh, 12 cột, không thiếu giá trị (xem docs/data_card.md).*
- Đơn vị ngẫu nhiên hóa = đơn vị phân tích = khách hàng. Phân tích theo ITT (theo nhánh được gán).
- Hiệp biến trước thử nghiệm: `recency`, `history`, `history_segment`, `mens`, `womens`, `zip_code`, `newbie`, `channel`.

## 1. Kiểm tra tính hợp lệ (chạy trước mọi kết quả hiệu ứng)
- **SRM**: kiểm định chi bình phương goodness-of-fit, số khách mỗi nhánh so với tỷ lệ kỳ vọng 1/3 : 1/3 : 1/3 (df = 2).
  Ngưỡng báo động: p < 0.001. Nếu báo động: dừng, ghi vào DECISIONS, không phân tích hiệu ứng.
- **Cân bằng**: standardized mean difference (SMD) của từng hiệp biến (biến phân loại tách one-hot) giữa mỗi nhánh email
  và nhánh No E-Mail. Ngưỡng: |SMD| < 0.1. Vượt ngưỡng không dừng phân tích, nhưng phải nêu và đưa biến đó vào
  phân tích điều chỉnh ở mục 2.4.

## 2. Phân tích A/B (hiệu ứng trung bình)
### 2.1 So sánh
- C1: Womens E-Mail vs No E-Mail.
- C2: Mens E-Mail vs No E-Mail.
- (Mô tả, không kiểm định chính thức) Womens vs Mens.

### 2.2 Outcome
- **Chính**: `visit`.
- **Phụ**: `conversion`, `spend`.

### 2.3 Ước lượng và kiểm định
- Outcome nhị phân: hiệu tỷ lệ p_T − p_C, CI 95% kiểu Wald không gộp (unpooled), kiểm định z hai phía.
  Báo cả lift tương đối (p_T − p_C)/p_C, CI theo delta method.
- `spend`: hiệu trung bình, kiểm định Welch t; CI 95% bằng bootstrap percentile (B = 2000, seed 42) vì phân phối lệch, nhiều số 0.
- α = 0.05, hai phía.

### 2.4 Hiệu chỉnh (phân tích phụ)
- Hồi quy OLS `Y ~ T + hiệp biến chuẩn hóa` với sai số chuẩn HC2 (ước lượng Lin / CUPED-style) cho `visit`.
  Mục đích: so độ rộng CI với ước lượng chưa điều chỉnh. Kết luận chính vẫn dựa trên 2.3.

### 2.5 Đa kiểm định
- Họ chính: {C1, C2} × {visit} = 2 kiểm định → Holm, FWER 0.05.
- Họ phụ: {C1, C2} × {conversion, spend} = 4 kiểm định → Benjamini–Hochberg, FDR 0.05. Gắn nhãn "phụ".

### 2.6 Power và MDE
- MDE (tuyệt đối) cho mỗi outcome với α = 0.05 hai phía, power 0.8, n mỗi nhánh thực tế, tỷ lệ nền = nhánh No E-Mail.
- **Không** tính "observed power" từ hiệu ứng quan sát được (vô nghĩa, là hàm một-một của p-value).
- Báo thêm: cần bao nhiêu khách mỗi nhánh để MDE của `conversion` bằng hiệu ứng nhỏ hợp lý (ví dụ 0.1 điểm %).

## 3. Mô phỏng peeking
- Mô phỏng A/A: hai nhánh Bernoulli cùng tỷ lệ p = tỷ lệ `visit` của nhánh No E-Mail, n mỗi nhánh như thực tế,
  chia thành K ∈ {1, 2, 5, 10, 20} lần xem cách đều; dừng khi kiểm định z ở bất kỳ lần xem nào có p < 0.05.
- R = 10.000 lần lặp mỗi K, seed 42. Báo tỷ lệ dương tính giả theo K, kèm CI Monte Carlo.
- Cách sửa: ngưỡng hằng số kiểu Pocock, hiệu chỉnh bằng mô phỏng sao cho FPR tổng ≈ 0.05 với K = 10;
  kiểm chứng bằng một bộ mô phỏng độc lập (seed 43).

## 4. Uplift modeling
- **Cặp nhánh**: Womens E-Mail (T = 1) vs No E-Mail (T = 0). Propensity đã biết, e = n_T/(n_T + n_C) theo dữ liệu thực tế,
  dùng hằng số này, không ước lượng bằng mô hình.
- **Outcome**: `visit`. (`conversion` quá hiếm cho xếp hạng ổn định; chỉ báo mô tả.)
- **Đặc trưng**: `recency`, `history`, `mens`, `womens`, `zip_code`, `newbie`, `channel`.
  Bỏ `history_segment` (là bản rời rạc hóa của `history`).
- **Chia dữ liệu**: train / valid / test = 60 / 20 / 20, phân tầng theo (T, visit), seed 42. Chia một lần, lưu chỉ số.
- **Mô hình**: S-learner, T-learner, X-learner (LightGBM làm base learner, siêu tham số cố định nhỏ;
  chỉ chọn số cây bằng early stopping trên valid).
- **Mốc so sánh**: (a) xếp hạng ngẫu nhiên, (b) mô hình response: P(visit | x, T = 1) học trên nhánh treated.
- **Đánh giá**: đường cong Qini và hệ số Qini (chuẩn hóa theo Qini của mô hình hoàn hảo trong *mẫu*), uplift theo thập phân vị.
  Chọn mô hình trên valid. Báo trên test **một lần** kèm CI bootstrap 95% (B = 1000, seed 42).

## 5. Chính sách có ngân sách
- Giá trị: lợi nhuận tăng thêm của chính sách π = margin × Δspend − cost × (số email gửi).
  Giả định mặc định margin = 0.3, cost = 0.10 USD/email (giả định minh họa, ghi rõ trong báo cáo),
  kèm phân tích độ nhạy cost ∈ {0.05, 0.10, 0.25, 0.50}.
- Ước lượng giá trị chính sách trên dữ liệu RCT bằng IPW với propensity đã biết.
- Chính sách so sánh: không gửi ai, gửi tất cả, ngẫu nhiên k%, top-k% theo response model, top-k% theo uplift model;
  k ∈ {10, 20, 30, 50}. Chọn k và mô hình trên valid; báo trên test một lần.
- Lưu ý ghi trong báo cáo: mô hình xếp hạng theo `visit` nhưng giá trị đo bằng `spend`; nêu đây là giới hạn.

## 6. Quy tắc dùng tập test
- Chỉ T-007 được đọc test. Trước T-007, mọi chỉ số "trên test" là vi phạm.

## 7. Điều sẽ báo cáo dù kết quả xấu
- SRM, bảng SMD, mọi CI (kể cả chứa 0), mọi so sánh với mốc (kể cả thua), MDE của conversion.
