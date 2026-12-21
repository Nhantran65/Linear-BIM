# Protocol B · Dự thảo để khóa trước khi xem test

## 1. Một câu hỏi, ba phép kiểm

Khi giảm dao động nhãn của hypnogram, ta đang loại nhiễu phân loại hay xóa mất những đoạn thức ngắn có tín hiệu sinh lý đi kèm?

|RQ|Đóng góp mới dự kiến|Điều bác bỏ|
|---|---|---|
|B1. Hai mô hình khớp tổng số lần thức có khớp thời điểm không?|Phân biệt bỏ sót tâm, kéo dài/gộp, tạo thêm, và khớp đúng theo thời gian.|Nếu MAE số đếm dự báo đầy đủ chất lượng khớp sự kiện, hạ vai trò phân rã này.|
|B2. Lợi ích còn lại bao nhiêu ở cùng mức báo giả?|Đường precision–recall và sensitivity theo số báo giả/giờ. Kiểm tra độ dài 1, 2, 3–5 và ≥6 epoch.|Nếu chỉ thắng bộ lọc cố định nhưng không thắng phương pháp chọn trên validation thì bỏ claim ưu thế mô hình.|
|B3. Các đoạn bị xóa và giữ lại khác nhau về đáp ứng tim hay chỉ phản ánh cấu trúc nhãn?|Đo ECG không đưa vào mô hình, kiểm soát hô hấp, giai đoạn hai bên và thời điểm đêm.|Nếu tín hiệu mất khi ghép theo hô hấp hoặc dịch thời gian vẫn cho cùng hiệu ứng, không kết luận về sự chọn lọc sinh lý.|

## 2. Formulation

Đặt $w_t=1$ khi nhãn Wake, bằng 0 khi có nhãn ngủ hợp lệ. Mỗi chỉ số dưới đây cần ba epoch liên tiếp cùng bản ghi. Tách đoạn khi có unknown, thiếu mẫu hoặc đổi người.

$$
b_t=(1-w_{t-1})w_t(1-w_{t+1}),\qquad
\widehat b_t=(1-\widehat w_{t-1})\widehat w_t(1-\widehat w_{t+1}). \tag{B1}
$$

$N=\sum b_t$, $K=\sum\widehat b_t$, $M=\sum b_t\widehat b_t$. Khi đó $F1=2M/(N+K)$, số bỏ sót $N-M$, số dự đoán không khớp $K-M$. Phân rã sai số đếm:

$$
K-N=(K-M)-(N-M),\quad
N-M=\sum b_t(1-\widehat w_t)+\sum b_t\widehat w_t(1-\widehat b_t). \tag{B2}
$$

Hai lỗi lớn có thể triệt tiêu trong số đếm. Với BIM pilot, 875 dự đoán không khớp trừ 774 lần bỏ lỡ bằng +101, dù tổng số bất đồng sự kiện là 1.649. Thành phần hai của B2 là tâm vẫn Wake nhưng dự đoán lan sang ít nhất một epoch kề. Cần phân loại thêm dự đoán không khớp do xé nhỏ một bout Wake dài. Không đồng nhất tất cả với sự kiện sinh lý giả.

**Phân tích đã khóa đề xuất.** So sánh B0 với đối chứng temporal mạnh nhất trong danh sách định trước, chọn duy nhất bằng validation F1. Tính F1 ghép cặp trung bình theo người có ít nhất một sự kiện tham chiếu. Báo thêm số người không có event và FP/giờ trên họ. Dùng ngưỡng native làm phân tích cơ sở. Phân tích nhạy cho phép lệch ±1 epoch bằng ghép một-một theo thời gian. Với bout dài hơn, ghép một-một tối đa tổng IoU, yêu cầu IoU ≥0,5, báo duration bias và onset error. Chạy riêng binary sleep–wake và phân tầng theo hai stage hai bên.

**So sánh tại cùng ngân sách báo giả.** Dùng điểm liên tục cho từng tâm ứng viên, với $p_t$ là xác suất Wake đã calibration:

$$
S_t=\log p_t+\log(1-p_{t-1})+\log(1-p_{t+1}).\tag{B3}
$$

Đây là điểm xếp hạng, không giả định ba epoch độc lập hay khẳng định xác suất chung. Chọn cực đại cục bộ, giải hòa bằng mốc sớm hơn và không giữ hai tâm sát nhau. Khóa ngưỡng theo validation cho 0,25/0,5/1/2 FP trên giờ ghi hợp lệ. Dùng 1 FP/giờ làm mốc kỹ thuật đề xuất, không phải chuẩn chăm sóc. Trên test báo cả FP/giờ thực đạt, sensitivity và AUPRC cùng prevalence. Đường cong trên test chỉ để mô tả, không chọn ngưỡng rồi báo lại trên chính test. B3 là bài toán phát hiện bổ sung, không thay cho B1 trên hypnogram gốc.

## 3. Dữ liệu và thứ tự chạy

1. **MGH development 24 bản ghi.** Đã kiểm kê [danh sách](mgh_inventory.json). Bản ghi đầu tiên dùng để xem schema tr03-0005 cũng xếp vào development nếu chưa có trong 24. Không xem thêm test trước khi ghi manifest. Xác minh trùng subject, split theo ID người, danh sách kênh, scale, nhãn thay đổi ở mốc 6.000 mẫu tại 200 Hz và đoạn không chấm. Chỉ dùng training release của [PhysioNet](https://physionet.org/content/challenge-2018/1.0.0/). Ghi attribution theo ODC-By. Dự kiến tải 24 waveform trước, tính chi phí thật rồi mới mở rộng.
2. **Xây pipeline mới.** Ưu tiên toàn bộ dữ liệu chính từ MGH để không phụ thuộc S1 và Dreem. Nếu xác nhận 994 người khác nhau, chia 600 train, 144 validation, 250 test ẩn, cố định seed và đưa toàn bộ development vào train. Nếu có trùng phải chia theo người và cập nhật mẫu số. Dùng C3-M2, C4-M1, O1-M2, O2-M1, E1-M2 và chin EMG theo giao kênh thực tế. S1 có montage khác. Train lại encoder và head, không chép nguyên checkpoint S1. Giữ ECG, hô hấp, SpO₂ ngoài model. Không gọi test nội viện là external validation.
3. **Đối chứng.** U0, C0, lọc logits có tune, HMM fit transition trên train, semi-Markov có duration prior tương tự StageGuard, BiGRU, BFIX, B0. Nếu chưa tái lập StageGuard đúng mã và protocol thì ghi rõ surrogate. Cùng encoder, seed, calibration split và ngân sách tìm kiếm. Chọn mô hình theo ACC và theo event-F1 trong hai nhánh định trước, không dùng chung test để chọn. Ba seed, lưu từng run, không coi seed là subject. Lặp trên một backbone epoch-local khác nếu tín hiệu tốt.
4. **Kiểm tra sinh lý trước khi mở rộng.** Phát hiện R-peak có kiểm soát nhiễu, kiểm tra mù một mẫu các cửa sổ ECG. Mốc 0 là đầu epoch Wake. Đặt $H$ bằng trung bình nhịp tim trong [0,30) trừ trung bình trong [−30,0), đơn vị bpm. Báo đường cong [−60,+90] giây và sensitivity khi mốc dịch ±10 giây. Khóa detector, quy tắc loại ngoại tâm thu, mất tín hiệu, cử động và thông số QC trên development. Không tự động gán HR tăng cho thức.
5. **Kiểm định B3.** Trong các Wake tham chiếu, ghép epoch được parent bắt đúng nhưng BIM bỏ tâm với epoch cả hai bắt đúng, trong cùng người, cùng hai stage kề, cùng phần đêm và gần nhau về margin parent. Phân tích riêng nhóm bị kéo dài. Kiểm soát apnea/hypopnea ±30 giây, desaturation, nhịp tim nền và cử động. Ước lượng hiệu H ghép cặp với CI bootstrap theo người. Phân tích thêm trong nhóm không sự kiện hô hấp. Đối chứng âm bằng dịch vòng ECG xa ≥120 giây trong cùng đoạn hợp lệ, và cửa sổ ngủ liên tục cùng stage. Nếu quá ít cặp, không gộp thiếu căn cứ. Việc chỉ xét parent bắt đúng giới hạn suy luận ở nhóm đó.
6. **Tái lập ngoài viện.** [SHHS](https://sleepdata.org/datasets/shhs/) qua thỏa thuận NSRR hoặc cohort độc lập có ECG và staging. Kiểm tra montage, quy tắc chấm và quyền trước khi cam kết. Định trước mapping stage và so sánh phiên bản kênh chung. Nếu train lại trong cohort đích, gọi là tái lập nội bộ thứ hai.

## 4. Điểm dừng và thống kê

- Mốc kỹ thuật đầu tiên là dựng được alignment, kiểm tra R-peak và đo số sự kiện ghép được trên 24 bản ghi development. 273 sự kiện annotation chưa bảo đảm đủ cặp bất đồng mô hình. Ước lượng số người đủ cặp bằng dự đoán out-of-fold trên tập phát triển, không dùng kết quả in-sample.
- Hai endpoint xác nhận đề xuất là chênh F1 từng người B0 so với comparator đã khóa và chênh H ở cặp B3. Bootstrap theo người 10.000 lần. Kiểm định hai phía bằng phương pháp ghép cặp thích hợp, Holm cho hai endpoint. Mô phỏng power trên development theo tần suất cặp, mất ECG, SD và mức khác biệt nhỏ nhất đáng quan tâm trước khi mở test. Với 250 người đủ dữ liệu, xấp xỉ chuẩn 80% power ở α=0,025 cho hiệu chuẩn hóa khoảng 0,195 SD. Với 50 người đủ cặp, con số lên 0,436 SD. Không dùng 250 làm mẫu số nếu chỉ có 50 người ghép được.
- Nếu B0 không hơn đối chứng nhưng có sai lệch sinh lý lặp lại trên nhiều hệ, viết bài về sai lệch của công cụ đo. Nếu chỉ có khác biệt F1 mà thiếu liên hệ sinh lý, nhắm bài phương pháp. Nếu khác biệt biến mất ở cả test độc lập và điều kiện ngang FP, dừng câu chuyện superiority.

## 5. Bố cục hình, bảng và trùng lặp

|Hình mới|Mục đích|
|---|---|
|1|Ba ví dụ thật cùng nhãn sleep–Wake–sleep. Hàng trên hypnogram, hàng dưới ECG. Minh họa giữ, gộp, bỏ tâm. Chọn theo tiêu chí cố định và kiểm quyền tái sử dụng.|
|2|Đồ thị ACC so với event-F1 theo độ lọc. Đánh dấu mức chọn từ validation.|
|3|Bland–Altman số W cô lập theo đêm và ma trận TP, lỗi tạo thêm, bỏ tâm, kéo dài. Cho thấy sai lệch tổng triệt tiêu.|
|4|Sensitivity theo FP/giờ, phân tầng độ dài bout và độ trễ ±1 epoch.|
|5|Đáp ứng HR quanh Wake, hiệu ghép cặp theo người và null dịch thời gian. Tách có/không có sự kiện hô hấp.|

Bảng 1 mô tả quần thể, montage, số người đủ điều kiện và lý do loại. Bảng 2 chứa endpoint khóa trước, CI, FP/giờ thực và effect đã hiệu chỉnh. Phụ lục cho matching, checkpoint, detector ECG, missingness, subgroup và negative controls.

Giữ ICASSP là trích dẫn phương pháp, không dùng lại hình, bảng, kết quả chính hoặc claims về exact attribution. Không chuyển các hình pilot S1 thành bằng chứng chính. Nếu dùng lại toàn bộ 100 người S1 và thêm 994 người mới thực sự độc lập thì tỷ lệ người cũ là 9,14%. Nếu chỉ tính 100 S1 và 250 test mới thì 28,57%. Hai cách tính không thay thế nhau. Đóng băng định nghĩa trước, chỉ báo số thực sau QC. Mục tiêu 30% không bảo đảm qua chính sách prior publication. Khai báo đầy đủ cả hai hướng nếu cùng phát triển, đo trùng văn bản từ bản đã viết và kiểm tra câu hỏi, dữ liệu và hình độc lập.
