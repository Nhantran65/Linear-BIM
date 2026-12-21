# 02 · Những gì đã chạy trên server

**Mọi kết quả dưới đây là exploratory.** Phân tích được chọn trong lúc nghiên cứu, có nhiều phép so sánh, chưa hiệu chỉnh đa kiểm định. CI percentile 95% lấy lại mẫu 10.000 lần ở cấp người, seed 20261221. Chúng mô tả bất định có điều kiện theo các mô hình đã fit. Không bao gồm thay đổi do huấn luyện lại, tương quan do dùng chung train giữa fold hay lấy mẫu lại chuyên gia.

## 1. Ai được chấm hai lần?

Trong 86.067 epoch của 100 người ISRUC-S1, 35.609 epoch có hai nhãn hợp lệ, thuộc 42 người ở fold 0–4. Có 29.272 epoch đồng thuận và 6.337 epoch bất đồng (17,80%). 50.458 epoch thiếu nhãn thứ hai bị loại khỏi phân tích này. Không quy missing thành disagreement. Người chấm thứ nhất cung cấp nhãn cho việc chọn mô hình. Người thứ hai là nguồn tham chiếu bổ sung.

![Pilot trên ISRUC và EEG Sleep-EDF](pilot.png)

|Khớp trên 6.337 epoch bất đồng|Parent|Linear-BIM|Δ trung bình theo người, pp [CI]|
|---|---:|---:|---|
|Scorer 1|45,10%|42,29%|−2,43 [−5,28, 0,49]|
|Scorer 2|39,61%|45,35%|+4,93 [1,82, 8,04]|
|Ít nhất một trong hai|84,71%|87,64%|+2,50 [0,48, 4,74]|

Hai cột tỷ lệ gộp epoch. Cột cuối cho trọng số mỗi người như nhau. Ở 29.272 epoch đồng thuận, tỷ lệ khớp gộp tăng 80,03% → 86,68%. Lợi ích theo nhãn đầu tiên ở toàn bộ S1 không đảm bảo khớp nhãn đầu tốt hơn trên các ca khó.

|Parent ↓ / BIM →|Scorer 1|Scorer 2|Ngoài cặp|
|---|---:|---:|---:|
|Scorer 1|2.113|596|149|
|Scorer 2|380|2.061|69|
|Ngoài cặp|187|217|565|

404 epoch đi từ ngoài vào cặp và 218 epoch đi theo chiều ngược lại. Có 976 epoch đổi qua lại giữa hai người chấm. Vì vậy số lần đổi sang scorer 2 không thể tự nó chứng minh người thứ hai đúng hơn.

## 2. Thử đối chứng có calibration

Với mỗi mô hình và fold, chọn một nhiệt độ dương trên validation bằng NLL đối với scorer 1. Không dùng nhãn test để chọn nhiệt độ. Đánh giá dự đoán test được lưu đối với phân bố 50/50 trên hai nhãn khác nhau. Hai cột cuối dùng công thức tại [03](03_protocol.md). Mức dương nghĩa là BIM có loss thấp hơn đối chứng.

|Đối chứng|NLL gộp|Δ NLL trung bình người [CI]|Δ phần tập nhãn|Δ phần tỷ lệ trong tập|
|---|---:|---|---:|---:|
|Parent U0|1,3759|0,1090 [0,0611, 0,1650]|0,0769|0,0321|
|Lọc logits ¼, ½, ¼|1,3662|0,1037 [0,0555, 0,1604]|0,0699|0,0337|
|Current-only C0 được train riêng|1,3144|0,0528 [0,0310, 0,0744]|0,0528|−0,00002|
|BiGRU T0|1,2795|0,0221 [0,0051, 0,0388]|0,0244|−0,0023|
|BIM cố định pole|1,2511|−0,00120 [−0,00250, −0,000013]|−0,00038|−0,00082|
|BIM học pole|1,2524|tham chiếu|—|—|

**Điểm đáng thử xác nhận** nằm ở đối chứng C0. Phần tập nhãn là 0,0528 [0,0414, 0,0647] nat. Phần phân bổ trong tập là −0,00002 [−0,0176, 0,0179]. CI chứa 0 chưa chứng minh tương đương. Dùng thiết kế kiểm định riêng nếu muốn kết luận mức chênh đủ nhỏ. So với BiGRU, thành phần thứ hai cũng có CI qua 0. BFIX nhỉnh hơn B0 rất ít, không có cơ sở bán câu chuyện pole học được tốt hơn. Xem [kết quả đã hiệu chỉnh](calibrated.json).

**Độ nhạy.** Trước calibration, chênh NLL C0−B0 là 0,0341 theo người. Thành phần tập nhãn là 0,0534 và phần trong tập là −0,0193. So sánh với U0 khi chưa calibration, các cặp cho tín hiệu khác nhau. N2/N3 có 1.627 epoch, Δ NLL gộp +0,3764. N1/N2 có 2.138, +0,0851. W/N1 có 1.286, −0,0149. N2/REM có 318, −0,0695. Lựa chọn NREM dựa trên khám phá này phải được kiểm tra ngoài S1.

## 3. Can thiệp hướng thời gian và hai giả thuyết yếu

- Khi giữ nguyên trọng số và cộng dần hai nhóm nguồn vào logits local, chia đều hai thứ tự thêm nhóm cho thấy past đóng góp +0,1895 nat và future +0,0298 nat đối với NLL trung bình theo người trên epoch bất đồng. Tổng +0,2194 dùng tham chiếu local sau xóa hai hướng, trước calibration. Local này chưa được train độc lập. Không đồng nhất với đối chứng C0. [Kết quả phân rã](partition.json).
- Điểm xung đột $C=(\|P\|+\|F\|-\|P+F\|)/2$ với vector đóng góp trừ trung bình theo lớp có AUC nhận diện bất đồng theo người 0,431. Chuẩn hóa còn 0,453. Entropy BIM đạt 0,745 và entropy parent 0,720. Dự đoán “xung đột càng lớn thì bất đồng càng cao” không được ủng hộ. Không đảo dấu sau khi xem kết quả để biến thành xác nhận. [Đối chứng](controls.json).
- Sleep-EDF-78 có 56.962 epoch ở giữa ba nhãn N2 liên tiếp trong thứ tự cache, 77 người. Đặt $O_t$ bằng một nửa hiệu margin residual N3−N2 giữa trình tự gốc và đảo thứ tự epoch. Do dùng chung pole, chỉ cần đổi hai nhóm memory và hai nhóm innovation. Không đảo mẫu EEG bên trong epoch. Đo thay đổi log tỷ số công suất 0,5–<4 Hz trên 4–<30 Hz từ 10 giây đầu đến 10 giây cuối bằng cửa sổ Hann, 100 Hz. Tính tương quan hạng riêng theo người, kiểm soát recording, thời gian tương đối trong đêm, trung bình log tỷ số của ba đoạn và margin parent hiện tại. Fpz-Cz đạt −0,0048 [−0,0151, 0,0051], Pz-Oz −0,0006 [−0,0084, 0,0074]. Thêm hiệu margin parent hai epoch lân cận vẫn không thấy liên hệ rõ. Hình B có cả đối chứng đơn giản này. [Chi tiết](pilot.json).

S78 có chồng người và dùng held-out để chọn checkpoint. Kênh đo đã vào parent, cache có thể nén khoảng trống khi loại movement/unknown. Kết quả âm chỉ giới hạn trong phép đo này. Không dùng nó để suy luận toàn bộ chuyển tiếp NREM không có sinh lý đặc trưng.

## 4. Kiểm tra dữ liệu ngoài

Kiểm kê trực tiếp [nhãn Dreem ở commit cố định](https://github.com/Dreem-Organization/dreem-learning-evaluation/tree/1e4c142d84634b60898845243b01b81d7eb4acec/scorers). Đếm vị trí, độ dài và số phiếu hợp lệ, không phân tích hiệu quả mô hình.

|Cohort|Bản ghi có 5 file nhãn|Tổng vị trí|Đủ 5 phiếu|Đúng 4 phiếu|≤3 phiếu|
|---|---:|---:|---:|---:|---:|
|DOD-H|25|25.440|24.896|340|204|
|DOD-O|55|60.471|53.115|1.139|6.217|

Tổng 78.011 vị trí đủ năm phiếu. Đây chưa phải số epoch bất đồng, số sau lọc tín hiệu hay số mẫu độc lập. Sự khác biệt về missing phải được báo theo cohort. Dùng [inventory](dod_inventory.json) để đối chiếu sau khi nối PSG.
