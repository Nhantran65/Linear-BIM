# 00 · Hướng dẫn viết và biên tập

## Luận điểm

Một head nhỏ có thể tận dụng cả hai phía của bản ghi khi backbone đã đóng băng. Vì memory lẫn innovation đều chứa epoch hiện tại, cần tách phần này bằng đại số trước khi lượng hóa vai trò của ngữ cảnh. Điểm thuyết phục nhất là có thể kiểm toán **cả quyết định sửa đúng lẫn quyết định làm sai** bằng cùng một phép phân rã.

Tên trong PDF là *Linear-BIM: Bidirectional Innovation Memory with Exact Attribution for Sleep Stage Scoring*. Tên đề xuất ở [bản thảo](12_paper.md) nhấn vào đối tượng giải thích. Dùng tên gốc nếu cần giữ nhận diện hồ sơ. RQ và thứ tự đóng góp trong bộ này là cách trình bày hồi cứu, không có bằng chứng đăng ký trước.

## Dàn ý đề xuất

|Mục|Vai trò của đoạn văn|Điểm phải giữ khi rút ngắn|
|---|---|---|
|Abstract, 130–160 từ|Bắt đầu từ một quyết định bị đảo, nêu cơ chế và phép kiểm độc lập|S1, 4.648 tham số, 76,59 → 80,20, giới hạn ở residual|
|Introduction, 3 đoạn|Nêu ca Wake/N1, đặt cạnh mô hình chuỗi và lightweight, kết thúc bằng C1–C3|Không nhận phát minh exponential memory hay residual learning|
|Methods, 2 tiểu mục|Theo đường đi Fig. 1 đến Eq. 3, sau đó chứng minh Eq. 4–5|Vì sao xóa memory làm mất cả phần hiện tại|
|Experiments|Định nghĩa đơn vị phân tích trước khi báo điểm|Tách S1 với ba giao thức có dùng lại nhãn held-out|
|Results|Bảng 1 → Bảng 2 → Fig. 2 → Bảng 3 → thống kê theo nhóm|Báo cả BFIX, mức giảm S3 ở cuối và tỷ lệ harm|
|Discussion|Giải thích tại sao huấn luyện current-only và xóa context cho kết quả khác nhau|Một họ backbone, offline, phụ thuộc checkpoint, chưa đo thiết bị|
|Conclusion|Trả lời ngắn gọn lợi ích dự đoán và phạm vi kiểm toán|Past-only là hướng thử nghiệm tương lai|

Nếu giới hạn trang chặt, giữ Fig. 1, Fig. 2, Bảng 1 và hàng xóa ngữ cảnh của Bảng 3. Rút Bảng 2 thành một câu có cả kết quả update 200, chuyển phần còn lại sang C. Giữ cảnh báo về chọn checkpoint ngay cạnh số liệu. Chưa dàn theo template hội nghị cụ thể.

## Câu chữ theo bằng chứng

- **Có thể viết** “BIM-Explain partitions the added logit residual into eight source terms.” Nêu Eq. 4 và mức điều chỉnh số học tại B.5. Không gọi đây là giải thích toàn bộ EEG, xác suất softmax hay cơ chế sinh lý.
- **Kết luận dự đoán chính** dựa vào S1 clean. Mức +3,61 pp gộp theo epoch và +3,56 pp trung bình theo người trả lời hai câu khác nhau. Khoảng tin cậy đi với số thứ hai. S1 là bổ sung sau PDF, không mô tả là kết quả có trong bài gốc.
- **Bằng chứng mô tả** gồm S20/S78/S3, ví dụ N1, vai trò từng hướng và liên hệ với chuyển giai đoạn. Không suy ra thắng mọi baseline, hiệu quả lâm sàng hay ý nghĩa thống kê từ số fold tốt hơn.
- **Đối chứng cần giữ** gồm S1 BFIX 80,17% sát B0 80,20%. Trên S78, báo cáo local cho T0 84,11%, nhỉnh hơn B0 84,04%. Không có căn cứ nói học pole luôn cần thiết hay B0 luôn thắng GRU.
- **Khi bị hỏi về novelty**, đưa Eq. 4 trước. Mỗi cặp memory và innovation có thể gom thành một hệ số nhân tín hiệu hiện tại và một hệ số nhân trạng thái bên cạnh. Tính dư thừa này làm phép kiểm toán khả thi và giới hạn cách diễn giải ablation theo tọa độ.
- **Khi bị hỏi về tốc độ**, dùng MAC và số cập nhật IIR riêng. Không chuyển thành độ trễ, mức tiêu thụ điện hoặc tuyên bố chạy online. Dùng 3.112 tham số cho Sleep-EDF, 4.648 cho S1, 6.184 cho S3.

## Trước khi gửi bài

1. Chốt tiêu đề, danh sách tác giả, đơn vị, tài trợ, xung đột lợi ích và yêu cầu ẩn danh. Các thông tin này do nhóm tác giả xác nhận.
2. Kiểm tra metadata trích dẫn, phiên bản và điều kiện sử dụng từng dataset, yêu cầu đạo đức và mã chấp thuận nếu áp dụng. Không tự tuyên bố miễn thẩm định.
3. Chạy lại hai lệnh ở README, kiểm tra số liệu sau khi chuyển sang LaTeX. Đặt đơn vị % ở tiêu đề cột, pp cho hiệu, κ ở thang 0–1. Không lấy hiệu từ hai số đã làm tròn.
4. Kiểm tra dung lượng và kiểu chữ của hình ở kích thước in. Ghi rõ bản code chia sẻ hỗ trợ kiểm tra số học và huấn luyện head trên đầu vào đã chuẩn bị. Không cam kết công bố tín hiệu, trọng số hay pipeline đầy đủ khi chưa có quyền và tệp tương ứng.
