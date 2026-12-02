# Quyết định phân tích

Các quyết định ảnh hưởng tới phân tích, theo thứ tự thời gian. Mỗi mục ghi rõ được đưa ra trước hay sau khi xem kết quả.
Kế hoạch gốc: [analysis_plan.md](analysis_plan.md). Các phase T-00X: xem đầu file kế hoạch.

## D-002 — Dữ liệu: Hillstrom chính, Criteo tùy chọn (2026-11-26)
- Lựa chọn: Hillstrom cho toàn bộ pipeline. Criteo (mẫu con 2–5 triệu dòng qua DuckDB) chỉ làm khi T-007 merge xong trước hết ngày 2026-12-02.
- Lý do: Hillstrom có đặc trưng giải thích được và chạy nhanh; Criteo chỉ bổ sung kiểm tra ở quy mô lớn.
- Hệ quả: với Criteo chỉ so sánh tương đối giữa các phương pháp, không báo cáo uplift tuyệt đối.

## D-006 — Khóa ANALYSIS_PLAN (2026-11-28)
- Khóa kế hoạch, giữ nguyên nội dung bản 2026-11-26 (outcome chính `visit`; uplift cặp Womens vs No E-Mail;
  margin 0.3, cost 0.10 USD/email kèm độ nhạy). Chỉ sửa câu mô tả: lần đầu nhìn outcome là T-003, không phải T-002.
- Khóa trước khi nhìn bất kỳ outcome nào theo nhánh (T-001 chỉ đếm số khách mỗi nhánh).

## D-007 — Thêm Mens vs No E-Mail làm phân tích độ nhạy cho uplift (2026-11-29, **thêm sau khi thấy kết quả T-003**)
- Bối cảnh: T-003 cho thấy Mens E-Mail có ATE lớn hơn Womens E-Mail ở mọi outcome (visit: Womens − Mens = −3.14 điểm %,
  CI [−3.84; −2.43]). ANALYSIS_PLAN mục 4 đã chọn Womens vs No với lý do "hiệu ứng rõ hơn", giả định này sai về ATE.
- Lựa chọn: **giữ Womens vs No E-Mail là phân tích uplift chính** (đã đăng ký trước, không đổi). **Thêm Mens vs No E-Mail**
  làm phân tích độ nhạy, gắn nhãn *exploratory / post-hoc* ở mọi bảng, hình, báo cáo.
- Lý do: tránh forking paths và winner's curse; ATE ở T-003 tính trên toàn bộ dữ liệu, kể cả phần sẽ làm test, nên chọn cặp
  theo ATE là rò rỉ nhẹ; ATE lớn không có nghĩa là heterogeneity (CATE) lớn.
- Hệ quả: T-005 dùng **cùng một phép chia** train/valid/test cho cả hai cặp (chia trên toàn 64.000 khách, phân tầng theo
  segment × visit); T-006 và T-007 chạy cho cả hai cặp. Kết luận chính chỉ dựa trên Womens; Mens chỉ được nêu là
  "khám phá, cần thí nghiệm mới để xác nhận".

## D-011 — Chọn số cây bằng cross-validation trong train, không dùng valid (2026-12-01, **sửa ANALYSIS_PLAN mục 4**)
- Bối cảnh: ANALYSIS_PLAN mục 4 ghi "chỉ chọn số cây bằng early stopping trên valid". Review T-005 đo được rằng dùng valid
  vừa để dừng sớm vừa để chấm Qini làm Qini hơi lạc quan (Womens response 0.0551 so với 0.0484 khi dừng sớm ngoài valid).
  Ở T-006, valid còn dùng thêm một lần để chọn learner.
- Lựa chọn: với **mọi** mô hình LightGBM từ T-006 trở đi (mô hình con của S/T/X-learner và mốc response),
  số cây được chọn bằng **cross-validation 5 phần trong train**: mỗi phần dừng sớm 50 vòng, lấy **trung vị** số cây tốt nhất,
  rồi **fit lại trên toàn bộ train** với đúng số cây đó. Valid chỉ dùng để chấm Qini và chọn learner. Test không đổi (T-007, một lần).
- Lý do: giữ trọn dữ liệu train để học, số cây ổn định hơn so với một mẩu tách 20%, valid sạch cho việc so sánh, mọi mô hình
  cùng một quy trình nên công bằng.
- Thời điểm: đổi **sau review T-005, trước khi thấy bất kỳ kết quả nào của T-006**. Lý do là phương pháp, không nhằm làm
  mô hình nào thắng. ANALYSIS_PLAN vẫn khóa và không sửa file; quyết định này thay thế đúng một câu nói trên.
- Hệ quả: T-006 fit lại mốc response theo quy trình mới và báo **cả hai** con số (cách T-005 và cách D-011).
  Hàm `fit_response_model` của T-005 giữ nguyên để tái lập kết quả cũ. Chi phí: thời gian chạy tăng khoảng 5 lần (vài phút).

## D-013 — Bỏ phần lợi nhuận giả định khỏi T-007 (2026-12-02, **sửa ANALYSIS_PLAN mục 5**)
- Bối cảnh: ANALYSIS_PLAN mục 5 tính lợi nhuận = margin × Δspend − cost × số email, với margin = 0.3 và cost = 0.10 USD là
  giả định minh họa. Hillstrom không có dữ liệu chi phí hay biên lợi nhuận.
- Lựa chọn: T-007 **không** tính lợi nhuận, không giả định cost/margin, không chọn k theo lợi nhuận.
  T-007 chỉ chấm trên test **một lần** các đại lượng đo được từ dữ liệu:
  (1) Qini (visit) của mô hình uplift đã chọn ở T-006 so với response và ngẫu nhiên, kèm CI và hiệu paired;
  (2) visit và spend (doanh thu) tăng thêm khi gửi cho top k% theo từng điểm số, ước lượng bằng IPW, k ∈ {10, 20, 30, 50, 100}%.
- Lý do: kết luận dựa trên số đo thật, không phụ thuộc giả định khó bảo vệ.
- Thời điểm: trước khi mở test. Lưới k được cố định trước; không có bước chọn nào trên test.
- Hệ quả: câu hỏi "nên gửi cho ai" được trả lời bằng "gửi top k% theo mô hình nào thu được bao nhiêu visit/doanh thu tăng thêm".
  Quyết định k cụ thể để cho doanh nghiệp, dựa trên chi phí thật của họ (ghi ở Future work của README).

