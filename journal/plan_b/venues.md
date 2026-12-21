# Ưu tiên JUFO khi chọn tạp chí

## Cách đọc

Đã đọc trực tiếp [dữ liệu Publication Forum trên CSC](https://jufo-rest.csc.fi/v1.1/) từ [massa.json.zip](https://jufo-rest.csc.fi/v1.1/massa.json.zip), snapshot 20/12/2026. Dùng ISSN-L và Jufo_ID để phân biệt tạp chí. Kiểm tra cột Level với mục 2026 trong Jufo_history. [Dữ liệu rút gọn](jufo.json) có SHA-256. Cột newLevel trống ở các dòng này không bảo đảm 2027 giữ nguyên hạng.

[Đại học Turku ngày 15/12/2026](https://www.utu.fi/fi/ajankohtaista/uutinen/julkaisuissa-jatkossa-vain-kaksi-jufo-luokkaa) xác nhận từ đầu 2027 chỉ còn mức 1 và 2. [Biên bản hội đồng JUFO](https://julkaisufoorumi.fi/sites/default/files/2025-10/Meeting%20minutes_%20PANEL%208_0.pdf) mô tả việc bỏ mức 3. Do đó nếu bài ra năm 2027, đặt tiêu chí ưu tiên **mức 2 theo danh mục đúng năm xuất bản**. Không ghi trước “JUFO 3 năm 2027”. Kiểm tra lại [cổng JUFO](https://jfp.csc.fi/jufoportal) khi chốt nơi nộp và khi bài được xuất bản. JUFO phân loại kênh công bố. Q1 là tiêu chuẩn khác, phụ thuộc ngành, hệ và năm.

|Tạp chí và ID chính thức|ISSN-L|JUFO 2026|Điều kiện chọn|
|---|---|---:|---|
|[Clinical Neurophysiology](https://jfp.csc.fi/jufoportal?Jufo_ID=53610)|1388-2457|3|Ưu tiên hiện tại nếu có liên hệ thần kinh–tự chủ hoặc hô hấp độc lập. [SJR Q1 Neurology (clinical) 2025](https://www.scimagojr.com/journalsearch.php?q=14900&tip=sid).|
|[Journal of Neuroscience](https://jfp.csc.fi/jufoportal?Jufo_ID=61154)|0270-6474|3|Chỉ đáng nhắm nếu có phát hiện về chuyển trạng thái não–cơ thể khái quát qua cohort. [SJR Q1 Neuroscience (miscellaneous) 2025](https://www.scimagojr.com/journalsearch.php?clean=0&q=16764&tip=sid).|
|[SLEEP](https://jfp.csc.fi/jufoportal?Jufo_ID=67178)|0161-8105|2|Ưu tiên thực tế nếu bài tập trung đo sleep fragmentation. [SJR Q1 Behavioral Neuroscience 2025](https://www.scimagojr.com/journalsearch.php?clean=0&q=19830&tip=sid).|
|[IEEE Transactions on Biomedical Engineering](https://jfp.csc.fi/jufoportal?Jufo_ID=57521)|0018-9294|2|Chỉ xét nếu có phương pháp đánh giá hoặc thuật toán kỹ thuật mới. Kiểm tra lại Q1 khi chọn.|
|[IEEE Journal of Biomedical and Health Informatics](https://jfp.csc.fi/jufoportal?Jufo_ID=80153)|2168-2194|2|Phương án kỹ thuật khi triển khai qua thiết bị hoặc hệ thống khác nhau. Kiểm tra lại Q1 khi chọn.|
|[Journal of Sleep Research](https://jfp.csc.fi/jufoportal?Jufo_ID=61638)|0962-1105|1|Đúng lĩnh vực nhưng xếp sau nếu ưu tiên JUFO.|
|[Journal of Clinical Sleep Medicine](https://jfp.csc.fi/jufoportal?Jufo_ID=59924)|1550-9389|1|Dự phòng nếu tiêu chí thay đổi.|
|[Sleep Medicine](https://jfp.csc.fi/jufoportal?Jufo_ID=67181)|1389-9457|1|Dự phòng nếu tiêu chí thay đổi.|

[Phạm vi của IFCN](https://ifcn.info/publications/clinical-neurophysiology-journal/overview) bao gồm giấc ngủ và hệ tự chủ, chú trọng sinh lý bệnh ở người. Một bảng F1 đơn lẻ khó đủ. Với [SLEEP](https://academic.oup.com/sleep/pages/author-guidelines), dẫn và khai báo đầy đủ quan hệ với bài trước. Chưa xác nhận bất kỳ editor nào chấp nhận extension hoặc ngưỡng 30%.

## Những bài cạnh tranh cần đọc

1. [StageGuard, Wang và cộng sự, 2026](https://arxiv.org/abs/2607.23284) là đối thủ gần nhất. Đã có transition penalty, semi-Markov decoder và phân tích fragmentation, thời lượng bout, số lần thức. [Bản đầy đủ](https://arxiv.org/pdf/2607.23284) thảo luận rủi ro đối với short bouts. Cần kiểm tra timing từng sự kiện và xác nhận sinh lý khi giữ mức báo giả tương đương. Chỉ thêm FI, WASO hay smooth decoder sẽ trùng hướng.
2. [Đánh giá sleep fragmentation qua PPG và deep learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC8503836/) đã đặt vấn đề ước lượng fragmentation từ staging tự động. Khoảng trống đề xuất là tách sự kiện bị gộp, bị bỏ và được tạo thêm, rồi kiểm tra tính phù hợp của các nhóm đó với ECG giữ riêng.
3. [HR activation during spontaneous arousals](https://pubmed.ncbi.nlm.nih.gov/15465431/) và [EEG characteristics of autonomic arousals](https://pmc.ncbi.nlm.nih.gov/articles/PMC2289770/) tạo cơ sở dùng tim như kênh kiểm tra bổ sung. HR tăng có nhiều nguyên nhân và không xác nhận một nhãn Wake cá nhân.
4. [Automated deep learning-based arousal detection, SLEEP 2026](https://academic.oup.com/sleep/article/49/10/zsag191/8735790) xem xét arousal detection. Nhãn Wake 30 giây và arousal trên thang giây là hai đối tượng khác nhau.
5. [PhysioNet/CinC 2018](https://physionet.org/content/challenge-2018/1.0.0/) cung cấp annotation stage và hô hấp. Challenge loại khỏi chấm một số vùng gần thức và sự kiện hô hấp. Đừng dùng giá trị mask −1 làm nhãn âm hoặc dùng score arousal đích của Challenge để tự xác nhận Wake.

Rà soát này theo câu hỏi, chưa đủ để khẳng định “first”. Kiểm tra lại các bài mới về preservation of wake bouts, event-level staging và cardiorespiratory validation trước khi nộp.
