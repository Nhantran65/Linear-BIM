# Plan B · Đo phân mảnh giấc ngủ qua những đoạn Wake ngắn

**Tên làm việc** — *When smoothing sleep erases wakefulness: event-level fidelity and autonomic correlates of isolated wake epochs.*

**Quyết định đề xuất** — Đầu tư một đợt thử nghiệm trên MGH, chưa huấn luyện mô hình lớn. Nếu hai thuật toán cho accuracy hoặc số lần thức gần nhau nhưng chỉ ra những thời điểm khác nhau, thuật toán nào giữ được những sự kiện có tín hiệu tim đi kèm? Dùng Linear-BIM làm một trong các công cụ so sánh. Kết luận về chất lượng đo vẫn có giá trị nếu một mô hình khác thắng.

|Cần đọc|Nội dung|
|---|---|
|[Xếp hạng và tài liệu](venues.md)|JUFO theo ISSN, thay đổi năm 2027, journal phù hợp và các công trình cạnh tranh|
|[Protocol](protocol.md)|Định nghĩa sự kiện, công thức, liên kết với ECG, thí nghiệm, tiêu chí dừng, 5 hình và overlap|
|[Kết quả S1](pilot.json) · [Hình PDF](wake_events.pdf)|Kết quả tính từ đầu ra outer-test đã lưu. Chưa kiểm định xác nhận.|
|[Kiểm kê MGH](mgh_inventory.json)|24 bản ghi phát triển từ PhysioNet. Chỉ kiểm tra header và annotation.|
|[Snapshot JUFO](jufo.json)|Trích từ danh mục CSC ngày 20/12/2026, có hash và lịch sử.|

## Độc lập với hướng A ở đâu?

Hướng A cần phiếu chuyên gia độc lập trên cùng epoch và kiểm tra spindle trong NREM. Hướng B chỉ dùng một hypnogram, đo sự kiện theo thời gian và dùng ECG làm nguồn dữ liệu giữ riêng. Không cần năm người chấm, không cần quan hệ giữa entropy và bất đồng, không phụ thuộc vào kết quả J1 hay J4. Hai hướng còn chung rủi ro đổi kênh, chất lượng nhãn và transfer. Nếu không đủ ECG sạch thì vẫn có nghiên cứu về độ tin cậy đo sự kiện, nhưng yếu hơn cho journal neurophysiology.

## Pilot đã chạy

![Fate of reference and predicted isolated Wake events](wake_events.png)

Dùng đúng một người chấm của 100 người ISRUC-S1, 86.067 epoch, 85.851 vị trí có hai hàng xóm hợp lệ, 1.599 vị trí có dạng ngủ–Wake–ngủ. Không nối qua người hay mẫu thời gian thiếu. Mỗi subject có ít nhất một sự kiện. Cột F1 gộp tính từ tổng TP/FP/FN. F1 theo người tính riêng rồi trung bình đều. Một Wake 30 giây là **nhãn ở độ phân giải 30 giây**, không xác định người đó thức chính xác 30 giây và không đồng nghĩa với EEG arousal.

|Mô hình|ACC 5 lớp %|Sự kiện dự đoán|Đúng vị trí|Không khớp|F1 gộp %|F1 theo người %|MAE số sự kiện/đêm|
|---|---:|---:|---:|---:|---:|---:|---:|
|Parent|76,59|1.773|775|998|45,97|44,80|5,32|
|Lọc cố định|76,49|308|152|156|15,94|16,20|12,91|
|Lọc chọn trên validation|76,67|1.715|767|948|46,29|45,21|5,20|
|Current-only|78,14|1.834|816|1.018|47,54|45,79|5,41|
|BiGRU|79,44|1.650|755|895|46,48|45,38|4,73|
|Fixed poles|80,17|1.713|821|892|49,58|47,44|4,86|
|Linear-BIM|80,20|1.700|825|875|50,02|47,98|4,75|

**Điểm bất ngờ nhất.** BiGRU có MAE số lượng 4,73 gần như Linear-BIM 4,75, nhưng BIM khớp thêm 70 vị trí. Chênh F1 trung bình theo người là +2,60 điểm [0,78, 4,35]. Chênh MAE chỉ +0,02 [−0,61, 0,66]. Không thể suy ra hai phương pháp tương đương về MAE từ khoảng này.

**Hiệu ứng bị che khi chỉ nhìn accuracy.** Bộ lọc ¼–½–¼ trên logits parent làm ACC giảm 0,10 điểm nhưng F1 gộp giảm 30,03 điểm. Đây là stress test. Khi dò 21 mức lọc trên validation của từng fold, 6/10 fold chọn bỏ lọc. Linear-BIM cao hơn bộ lọc được chọn 2,77 điểm F1 theo người [0,70, 4,83]. Dùng đối chứng được tối ưu để kết luận, giữ bộ lọc cố định làm minh họa.

**Đếm cả các lỗi mới.** So với parent, BIM khôi phục 162 sự kiện đúng và đánh mất 112 sự kiện từng đúng. Loại được 488 dự đoán không khớp nhưng tạo thêm 365. Trong 774 sự kiện tham chiếu chưa khớp của BIM, 336 vẫn có tâm Wake nhưng đoạn dự đoán dài hơn, 438 có tâm ngủ. Không gọi mọi trường hợp không khớp là mất thức. Khi cho phép lệch một epoch, F1 gộp của BIM tăng từ 50,02% lên 51,05%. Kết quả gợi ý sai lệch timestamp nhỏ chỉ giải thích một phần.

**Giới hạn.** Chênh F1 theo người với fixed poles chỉ +0,54 [−0,01, 1,14]. Không bán tính mới bằng pole học được. Khoảng percentile 95% bootstrap 10.000 lần theo người với seed 20261221, có điều kiện trên các run đã fit. Đã xem S1 trước khi chọn hướng, chưa chỉnh nhiều phép thử, chưa có N-of-1 ground truth về thức. Không dùng các CI trên để tuyên bố superiority xác nhận.

## Dữ liệu ngoài đã kiểm tra

[PhysioNet Challenge 2018](https://physionet.org/content/challenge-2018/1.0.0/) cung cấp 994 bản ghi trong thư mục training công khai có nhãn. Lấy trước 24 ID nhỏ nhất theo SHA-256 của chuỗi bim-b-01/ cộng ID, kiểm tra file .hea và .arousal, không tải waveform. Cả 24 có C3-M2, E1-M2, Chin1-Chin2, ECG và AIRFLOW trong header. Tìm được 273 lần W dài một epoch với hai phía là sleep, có ít nhất một sự kiện mỗi đêm trong 24 đêm này. Yêu cầu có mốc sau để xác nhận độ dài đoạn kế tiếp nên có thể bỏ sót vùng cuối. 24 bản ghi này thuộc development. Số đếm chưa nói gì về độ sạch ECG hay hiệu quả Linear-BIM.

## Chạy lại

Từ gốc repo, dùng Python có NumPy và Matplotlib. Script đầu cần frozen files local như [hướng dẫn ở hướng A](../05_reproduce.md). Script thứ hai đọc file nhỏ trên PhysioNet, có thể mất khoảng một phút. Script cuối đọc snapshot lịch sử do người chạy cung cấp hoặc tải bản JUFO hiện tại. Xuất sang tên khác nếu muốn giữ bản đã lưu.

```bash
uv run --no-project --with numpy --with matplotlib python journal/plan_b/pilot.py
uv run --no-project --with wfdb==6.3.0 python journal/plan_b/mgh_inventory.py
python3 journal/plan_b/jufo.py
```

[pilot.py](pilot.py) xác minh hash đầu ra S1, [filters.py](filters.py) đối chiếu cache validation, chỉ dùng scorer 1. [mgh_inventory.py](mgh_inventory.py) ghi ID phát triển để loại khỏi test. [jufo.py](jufo.py) trích danh mục. Các mảng ba số trong pilot.json lần lượt là ước lượng, cận dưới, cận trên. Tệp nguồn tín hiệu và dự đoán cá nhân không được đóng gói.
