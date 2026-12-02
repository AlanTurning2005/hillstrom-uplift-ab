# Báo cáo Một Trang — Thử nghiệm Email Marketing (Hillstrom)

## Câu hỏi

- Từ dữ liệu thử nghiệm ngẫu nhiên trên **64,000 khách hàng** trong 2 tuần (chia đều vào 3 nhóm: nhận email nữ, nhận email nam, không nhận email):
  1. Gửi email **có** làm tăng lượt truy cập website, đơn mua hàng và doanh thu không, và mức tăng nằm trong khoảng nào?
  2. Nếu ngân sách chỉ đủ gửi cho một phần khách hàng (tương tự chiến dịch phát voucher/cashback của ví điện tử), **nên chọn ai** để thu về hiệu quả tăng thêm nhiều nhất?

## 3 phát hiện chính

*(Lưu ý cách đọc: **"khoảng tin cậy 95%"** là khoảng giá trị hợp lý rút từ dữ liệu mẫu — nếu lặp lại thử nghiệm nhiều lần theo cùng cách này, 95% số lần khoảng thu được sẽ chứa tác động thật. Kết luận chính dựa trên cặp email nữ đã chọn trước; nhánh email nam ở phần chọn khách chỉ là phân tích khám phá thêm.)*

1. **Gửi email làm tăng rõ rệt lượt truy cập (cùng đơn hàng và doanh thu trên toàn bộ 64,000 khách).**
   - Cứ **1,000 khách** nhận **email nữ** thay vì không nhận, có thêm khoảng **45 lượt truy cập** (khoảng tin cậy 95%: **39–52**), thêm khoảng **3.1 đơn mua hàng** (khoảng tin cậy 95%: **1.5–4.7**), và thêm khoảng **424 USD doanh thu** (khoảng tin cậy 95%: **152–686 USD**; đây là doanh thu gộp, chưa trừ chi phí gửi email hay giá vốn nên không phải lợi nhuận).
   - Trên toàn bộ dữ liệu, **email nam** *(chỉ dùng làm đối chiếu khám phá ở bước chọn khách)* tăng thêm khoảng **77 lượt truy cập** / 1,000 khách (khoảng tin cậy 95%: **70–83**) và **770 USD doanh thu** / 1,000 khách (khoảng tin cậy 95%: **484–1,052 USD**).

2. **Khi ngân sách hẹp, chưa có bằng chứng mô hình phức tạp chọn khách tốt hơn cách đơn giản.**
   - Trên **20% dữ liệu kiểm tra** giữ kín đến cuối (8,539 khách ở cặp email nữ), mô hình uplift (`X-learner` — mô hình tìm khách chỉ truy cập *nhờ* nhận email) có chỉ số xếp hạng tổng thể Qini đạt **0.038** (chỉ số Qini đo mức xếp đúng người dễ bị thuyết phục lên đầu bảng; > 0 là hơn chọn ngẫu nhiên, khoảng tin cậy 95%: **0.003–0.072**).
   - Tuy nhiên, mô hình này **không vượt được** cách chọn đơn giản "ưu tiên người hay truy cập" (`response`, mức chênh lệch Qini là **+0.003**, khoảng tin cậy 95%: **−0.035 đến +0.041**, chứa 0).
   - Ở mức ngân sách gửi **20% khách**, cách đơn giản thu được **28%** tổng lượt truy cập tăng thêm (**12.7 lượt / 1,000 khách**, khoảng tin cậy 95%: **4.3–21.1**), trong khi mô hình uplift chỉ thu được **14%** (**6.2 lượt / 1,000 khách**, khoảng tin cậy 95%: **−0.3 đến +12.8**). Ở mức **30%**, hai cách gần ngang nhau (**39%** so với **41%**); tới mức **50%**, mô hình uplift mới nhỉnh hơn (**78%** so với **59%**).

3. **Dữ liệu kiểm tra chưa đủ lớn để kết luận về doanh thu theo từng nhóm ngân sách.**
   - Trên 20% dữ liệu kiểm tra (chỉ có 65 người mua ở cặp email nữ), nếu gửi cho **100% khách**, doanh thu tăng thêm ước lượng là **429 USD / 1,000 khách** với khoảng tin cậy 95% từ **−115 đến +909 USD** (chứa 0). Kết quả này không mâu thuẫn với mức **424 USD** trên toàn dữ liệu, mà chỉ vì cỡ mẫu kiểm tra nhỏ hơn 5 lần nên khoảng tin cậy rộng hơn.
   - Ở mọi mức ngân sách 10%–50%, chênh lệch doanh thu giữa mô hình uplift và các cách chọn khác đều có khoảng tin cậy chứa 0, nên chưa thể nói mô hình nào mang lại nhiều doanh thu hơn.

## Khuyến nghị

- **Tiếp tục gửi email** nếu mục tiêu chính là tăng lượt truy cập website, vì hiệu quả tăng lượt truy cập đã rõ ràng và nhất quán.
- **Chưa cần triển khai mô hình uplift phức tạp** khi ngân sách hẹp (10%–30%), vì chưa có bằng chứng mô hình này chọn khách tốt hơn cách xếp hạng đơn giản theo khả năng truy cập.
- **Để quyết định theo doanh thu hoặc chọn tỷ lệ gửi tối ưu**, cần bổ sung dữ liệu chi phí thật và thực hiện thí nghiệm quy mô lớn hơn nhằm giảm độ nhiễu của chỉ tiêu doanh thu.

## Giới hạn

- Dữ liệu thu thập từ năm 2008 và không có thông tin chi phí gửi email hay biên lợi nhuận gộp, nên báo cáo không tính lợi nhuận hay điểm hòa vốn.
- Mô hình xếp hạng dựa trên lượt truy cập (`visit`), không học trực tiếp theo doanh thu (`spend`), trong khi số đơn mua trên tập kiểm tra quá ít.
- Kết quả chọn khách của nhánh email nam chỉ là phân tích khám phá thêm, chưa đủ cơ sở để đưa vào kết luận chính.

## Bước tiếp theo

- Thu thập chi phí gửi thông báo/voucher và biên lợi nhuận thực tế để xác định ngưỡng ngân sách hòa vốn.
- Thử nghiệm lại trên dữ liệu của doanh nghiệp (ví dụ chiến dịch voucher của ví điện tử) với cỡ mẫu lớn hơn cho chỉ tiêu doanh thu, đồng thời huấn luyện mô hình dự đoán trực tiếp giá trị chi tiêu tăng thêm trước khi triển khai rộng.
