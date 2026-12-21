# 01 · Khoảng trống nghiên cứu và chọn journal

## 1. Những đóng góp đã có chủ

Đây là rà soát theo câu hỏi, không phải systematic review hay bằng chứng về quyền ưu tiên. Các liên kết dưới đây là nguồn dùng để ra quyết định. Tách kết quả đã công bố khỏi giả thuyết mới.

|Dòng nghiên cứu|Điều làm giảm độ mới|Hệ quả cho thiết kế|
|---|---|---|
|Độ tin cậy của người chấm|[Rosenberg & Van Hout](https://pmc.ncbi.nlm.nih.gov/articles/PMC3525994/) báo mức đồng thuận chung 82,6%, thấp hơn ở N1. [Younes và cộng sự](https://pubmed.ncbi.nlm.nih.gov/37712522/) nghiên cứu epoch chấp nhận được nhiều nhãn.|Dùng “khớp một trong các phiếu” làm tổng kết phụ. Không coi mọi nhãn thiểu số là đúng.|
|Hypnodensity|[Stephansen và cộng sự](https://www.nature.com/articles/s41467-018-07229-3) đã dùng biểu diễn xác suất. [Bakker và cộng sự](https://academic.oup.com/sleep/article/46/2/zsac154/6628222) so sánh xác suất chấm máy và phân bố nhiều chuyên gia.|Đồ thị entropy hoặc thêm soft labels đơn thuần khó tạo đóng góp. Hỏi phần nào của log loss thay đổi khi thêm ngữ cảnh.|
|Học từ nhiều nhãn|[Multi-scored sleep databases](https://academic.oup.com/sleep/article/46/5/zsad028/7034145) và [bình luận trên SLEEP](https://academic.oup.com/sleep/article/46/5/zsad034/7043217) đã đặt vấn đề khai thác nhãn nhiều người.|So sánh cả mô hình được dạy bằng một scorer và soft target nếu có cohort phát triển độc lập. Tránh vừa fit vừa đánh giá bằng cùng người trên cùng đêm.|
|Diễn giải uncertainty|[Huijben và cộng sự](https://pubmed.ncbi.nlm.nih.gov/36595329/) phân biệt phân bố nhãn với thành phần tín hiệu. [Van Gorp và cộng sự](https://pubmed.ncbi.nlm.nih.gov/35675746/) tách các nguồn bất định.|Không dịch entropy thành “não ở trạng thái hỗn hợp”. Kiểm định riêng bằng hình thái EEG và đối chứng lệch thời gian.|
|Ngữ cảnh và chuyển giai đoạn|[YASA](https://pmc.ncbi.nlm.nih.gov/articles/PMC8516415/) dùng thông tin lân cận. [SleepContextNet](https://www.sciencedirect.com/science/article/pii/S0169260722001882) mô hình hóa ngữ cảnh. [TransSleep](https://arxiv.org/abs/2203.12590) khai thác chuyển tiếp.|Giữ đối chứng chỉ dựa trên chuỗi xác suất, BiGRU, past-only và mô hình hiện tại. So sánh xử lý thông tin, không lấy việc có hai chiều làm novelty.|
|Sinh lý NREM|[Purcell và cộng sự](https://www.nature.com/articles/ncomms15930) phân tích spindle ở 11.630 người, kể cả hướng đi vào và ra khỏi N3. [Variability and predictability in human sleep](https://academic.oup.com/braincomms/article/7/6/fcaf469/8361727) mô tả động lực N2–N3 và chuyển REM.|Phân biệt N1/N2 và N2/N3. Đo marker ở cùng một epoch khi hai phần phân bố phiếu thay đổi khác nhau. Ghép theo độ sâu, chu kỳ và hướng chuyển.|
|Độ phân giải thời gian|[McCausland và cộng sự](https://doi.org/10.1016/j.eswa.2024.125490) dùng phân tích thời gian–tần số tại chuyển tiếp. [Nghiên cứu 5 giây](https://pmc.ncbi.nlm.nih.gov/articles/PMC13089430/) đã tối ưu chấm mini-epoch.|Một heatmap ± vài epoch hoặc chia cửa sổ nhỏ chưa đủ mới. Thử đánh lệch marker so với quyết định trên cùng bản ghi.|
|Giải thích mô hình|[Yeh và cộng sự](https://papers.nips.cc/paper/9278-on-the-infidelity-and-sensitivity-of-explanations.pdf) đặt vấn đề kiểm tra fidelity. ICASSP đã phân rã chính xác residual.|Phép cộng logit là công cụ kế thừa. Bài mới đo ảnh hưởng lên phân bố xác suất phi tuyến, so sánh can thiệp với huấn luyện lại và đối chứng ngoài mô hình.|

**Khoảng trống đáng thử** là kiểm tra trên cùng epoch, ở nhiều cohort, ba tầng bằng chứng gồm phiếu do người chấm, ảnh hưởng có thể tính lại của ngữ cảnh và marker điện sinh lý. Phân rã log loss là hệ quả quy tắc xác suất có điều kiện. Giá trị nghiên cứu nằm ở câu hỏi thực nghiệm, cách kiểm tra thiên lệch do số người chấm và kết quả tái lập.

## 2. Xếp hạng ý tưởng

|Ưu tiên|Hướng|Vì sao làm hoặc hoãn|
|---|---|---|
|1|Phân biệt thu hẹp tập ứng viên với phân bổ xác suất trong tập, kiểm tra bằng spindle/slow-wave ở epoch bất đồng|Có pilot, tập độc lập có sẵn nhãn, giả thuyết có thể sai. Cần giải quyết đổi montage, hiệu chỉnh và sai lệch do scorer.|
|2|Mất thông tin nào khi cấm nhìn tương lai? Đường cong độ trễ 0, 30, 60, 120 giây và cả đêm|Dùng như phân tích bổ sung. Huấn luyện riêng từng mức look-ahead. Đo log loss theo loại bất đồng và độ trễ so với marker. Tránh gọi mô hình nhìn trước là dự báo thời gian thực.|
|3|Độ bất ổn giai đoạn và vi thức giấc trên cohort OSA lớn|Chỉ mở khi có nhãn arousal do chuyên gia và thông tin hô hấp đồng bộ. [SHHS](https://sleepdata.org/datasets/shhs/) là phương án xin quyền. DOD-H và DOD-O khác cả thiết bị lẫn quần thể, không đủ để quy kết khác biệt cho OSA.|

Không ưu tiên thêm Mamba/Transformer chỉ để tăng ACC, thêm một bảng S1, hoặc thay đổi số pole. Nếu người đọc bỏ toàn bộ bảng benchmark ICASSP mà câu hỏi và kết luận journal vẫn đứng vững, thiết kế mới đã đi đúng hướng.

## 3. Chọn đích

Dùng **SCImago SJR 2025** làm tiêu chí làm việc. Q1 phụ thuộc năm, category và cơ sở xếp hạng. Nếu đơn vị yêu cầu JCR theo Web of Science, kiểm tra lại JCR đúng năm trước khi chốt. Không suy JCR từ SJR.

|Đích|Bằng chứng và điều kiện gửi|
|---|---|
|**SLEEP**|[SJR 2025, Behavioral Neuroscience, Q1](https://www.scimagojr.com/journalsearch.php?clean=0&q=19830&tip=sid). [Hướng dẫn tác giả](https://academic.oup.com/sleep/pages/author-guidelines). Lựa chọn đầu khi có replication đa người chấm và kết quả sinh lý hoặc đo lường giấc ngủ đủ thuyết phục.|
|**The Journal of Neuroscience**|[SJR 2025, Neuroscience (miscellaneous), Q1](https://www.scimagojr.com/journalsearch.php?clean=0&q=16764&tip=sid). [Editorial về phạm vi phương pháp](https://www.jneurosci.org/content/jneuro/42/4/531.full.pdf). Chỉ nhắm khi marker độc lập, phân tích có đối chứng và lặp lại qua cohort/backbone cho biết thêm về tổ chức thời gian của hoạt động não. Pilot hiện tại chưa đạt mức đó.|
|**Journal of Sleep Research**|[Hồ sơ SJR 2025](https://www.scimagojr.com/journalsearch.php?clean=0&q=16005&tip=sid), [Wiley](https://onlinelibrary.wiley.com/journal/13652869). Dự phòng cho nghiên cứu độ tin cậy và measurement. Kiểm tra đúng category neuroscience được đơn vị chấp nhận trước khi nộp.|
|NeuroImage|[Aims and scope](https://www.sciencedirect.com/journal/neuroimage/about/aims-and-scope). Chỉ cân nhắc nếu có bản đồ điện sinh lý đa vùng và phát hiện về hoạt động não. Không ưu tiên với 1–2 kênh EEG.|

Nếu “Journal NeuroScience” chỉ đích danh *The Journal of Neuroscience*, cần đầu tư thêm cohort có montage dày, chẳng hạn [MASS](https://ceams-carsm.ca/en/MASS/), và kiểm định đăng ký trước trên kênh đo riêng. Cần xác minh quyền truy cập từng subset. Phân tích xác suất trên nhãn ngủ đơn thuần không trả lời câu hỏi sinh học đó.
