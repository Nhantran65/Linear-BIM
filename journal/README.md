# Linear-BIM sau ICASSP · Kế hoạch bài báo về khoa học giấc ngủ

**Khuyến nghị** nhắm *SLEEP* trước. Dùng Linear-BIM đã có như công cụ đo. Đặt câu hỏi mới về những epoch mà các chuyên gia chấm khác nhau. Trong các epoch này, ngữ cảnh giúp tránh các giai đoạn không ai chọn, hay giúp mô hình phân bổ xác suất sát hơn với mức đồng thuận giữa các giai đoạn đang tranh luận? Liên hệ nào còn giữ được khi kiểm tra bằng EEG ở kênh được giữ riêng?

**Working title** — *When sleep scorers disagree, what does temporal context resolve? A multi-rater study of stage probabilities and NREM physiology.*

Đây là nghiên cứu khả thi và kế hoạch xác nhận. Phần đã chạy dùng dữ liệu phát triển. Chưa có kết quả mô hình trên Dreem, chưa có thử nghiệm xác nhận cơ chế, chưa có bài journal để đo similarity.

![Minh họa phân biệt hai loại sai số và kết quả thực sau calibration](partition.png)

Trong hình A, hai ví dụ đều giả định chuyên gia chia đều N1 và N2. Ở dòng giữa, 40% xác suất nằm ở các lớp còn lại. Ở dòng cuối, toàn bộ xác suất nằm ở N1 và N2 nhưng tỷ lệ 80/20 khác tỷ lệ 50/50. Hình B là dữ liệu thật. So với current-only, gần như toàn bộ mức cải thiện nằm ở thành phần màu xanh.

## Tài liệu để ra quyết định

|Tệp|Nội dung|
|---|---|
|[01 · Khoảng trống và journal](01_literature.md)|Đối thủ gần nhất, điều đã biết, mục tiêu Q1, ba hướng theo thứ tự ưu tiên|
|[02 · Kết quả pilot](02_pilot.md)|Hai người chấm, hiệu chỉnh xác suất, đối chứng, phân rã theo hướng, kết quả âm về EEG|
|[03 · Thiết kế xác nhận](03_protocol.md)|RQ, đóng góp, công thức, dữ liệu, kiểm soát nhiễu, thống kê và tiêu chí dừng|
|[04 · Hình, bố cục và overlap](04_paper_map.md)|Sáu hình, bảng, phụ lục, phân biệt với ICASSP, checklist và thư editor|
|[05 · Chạy lại](05_reproduce.md)|Script, môi trường, nguồn và hạn chế|
|[Nguồn nghiên cứu](results/)|5 hồ sơ tiếng Anh theo research-deep, xem như ghi chú tìm kiếm. Khi có khác biệt ưu tiên các kiểm tra trực tiếp trong 01–05.|

## Quyết định rút ra từ dữ liệu hiện có

1. Có đủ tín hiệu để mở hướng **phân bố phiếu chấm**. Trên ISRUC-S1 có 6.337 epoch bất đồng. Sau calibration, khi so với head current-only, mức giảm log loss trung bình theo người là 0,0528 nat/epoch, khoảng bootstrap 95% [0,0310, 0,0744]. Việc phân bổ trong cặp vẫn chưa cho thấy lợi ích rõ.
2. Không đặt cược vào pole học được, chỉ số xung đột hai hướng hoặc giả thuyết đơn giản về delta trong N2 ổn định. Cả ba đều có đối chứng không thuận lợi.
3. Ưu tiên thí nghiệm mới trên [Dreem](https://github.com/Dreem-Organization/dreem-learning-evaluation) với năm người chấm. Đã kiểm tra nhãn của 25 + 55 bản ghi. Chưa mở PSG Dreem để huấn luyện hay đo hiệu năng. Giữ kết quả mô hình trên tập này kín tới khi khóa protocol.
4. Để đủ chiều sâu neuroscience, kiểm tra marker độc lập với đầu vào mô hình trên cùng epoch và so với smoothing theo nhãn. Nếu chỉ còn hiệu ứng thống kê phiếu chấm, thu hẹp kết luận về đo lường giấc ngủ.

Bản gốc để đối chiếu gồm [bài mở rộng trong repo](../papers/12_paper.md), [bản đồ ICASSP và S1](../papers/01_PAPER_MAP.md) và [kiểm toán PDF](../review_evidence/README.md). Không thay đổi chúng trong đợt nghiên cứu này.
