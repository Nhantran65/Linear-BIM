# 04 · Cách dựng bài và kiểm soát trùng lặp

## Bố cục đề nghị

**Tên trung tính trước khi có ngoại kiểm** — *When sleep scorers disagree, what does temporal context resolve? A multi-rater study of stage probabilities and NREM physiology.*

**Mở bài bằng một nghịch lý.** Hai chuyên gia chia đều N1 và N2. Một mô hình đổi từ REM sang N1 sẽ tăng độ khớp với một chuyên gia. Một mô hình khác đổi xác suất N1/N2 từ 90/10 thành 55/45 có thể không đổi top-1. Hai thay đổi có ý nghĩa khác nhau nhưng accuracy che mất thay đổi thứ hai. Xác định đâu là tác dụng của ngữ cảnh và liệu nó đi cùng một dấu hiệu sinh lý cụ thể.

|Phần|Nội dung và bằng chứng cần có|
|---|---|
|Abstract|Vấn đề đo lường, 2 endpoint đã khóa, cohort mới, effect và CI ngoại kiểm, giới hạn. Không viết trước kết quả DOD.|
|Introduction|Độ tin cậy scorer → hypnodensity → điều chưa biết về thời gian → ba RQ. Dành một đoạn ngắn dẫn bài ICASSP.|
|Methods|Cohort và QC trước mô hình. Tiếp đến phân bố phiếu, calibration, J1–J4, held-out EEG, kiểm định thống kê.|
|Results|Số người còn lại → phân rã từng cohort → liên hệ marker → độ trễ và failure modes. Tách S1 pilot khỏi xác nhận.|
|Discussion|Nguồn gốc của thay đổi xác suất, khác biệt theo cặp, calibration, bias do conditioning, autocorrelation, transfer, giả thuyết bị bác bỏ.|
|Kết luận|Một câu về đo lường và một câu về bằng chứng sinh lý đúng cấp độ. Không suy clinical utility từ agreement.|

## Sáu hình thiết kế mới

|Hình|Panel cần dựng và trục|Chú thích dự kiến bằng tiếng Anh|RQ|
|---|---|---|---|
|1 · Hai cách sai|A. Hai chuyên gia N1/N2. B. Hai phân bố có cùng top-1 nhưng khác khối lượng ngoài cặp. C. Sơ đồ J1. Ghi rõ ví dụ giả lập.|*A stage prediction can change the probability assigned to unendorsed stages independently of the allocation among endorsed stages.*|1|
|2 · Dòng dữ liệu|A. S1 development, DOD-H/O external. B. Số bản ghi, số phiếu hợp lệ, lý do loại. C. Tần suất 5–0, 4–1, 3–2 và đa lớp theo người.|*Records, valid ratings and disagreement patterns entering each analysis.*|1–3|
|3 · Hiệu ứng chính|A. Forest plot Δset và Δwithin theo cohort, dọc là mô hình đối chứng, ngang nat/epoch, vạch 0. B. Điểm theo người. C. Kết quả với scorer thứ năm bị giữ lại.|*Paired changes in vote-set mass and conditional allocation after validation-only calibration.*|1|
|4 · Sinh lý|A. EEG C3 nguyên dạng, detector, phiếu và D theo thời gian. B. β theo cohort với CI. C. Marker thật và phân bố dịch vòng. D. HMM và BiGRU.|*Association of context-dependent N2 versus N1 evidence with spindles measured on a channel withheld from the classifier.*|2|
|5 · Độ trễ|A. Trục x là 0/30/60/120 giây và full night, y là ΔNLL. B. Tách N1/N2, N2/N3. C. So sánh retrain với phân rã J3.|*Changes in probability estimates as access to future epochs increases.*|3|
|6 · Failure modes|A. Ma trận cặp nhãn, màu theo Δset/within với n. B. Ca khớp người thứ năm và ca thất bại. C. Độ nhạy theo montage, seed, calibration.|*Conditions under which context shifts probability away from the independent scorer’s stage.*|1–3|

Hình 4 chọn epoch bằng quy tắc cố định, ví dụ gần trung vị hiệu ứng trong nhóm, kèm trường hợp trái chiều và cờ QC. Chưa sử dụng tín hiệu cá nhân nếu chưa kiểm tra điều khoản dữ liệu. [Hình pilot J1 dạng vector](partition.pdf) và [hai pilot định lượng](pilot.pdf) minh họa quy cách. Hình pilot không được gắn nhãn “external validation”.

**Bảng và supplement.** Table 1 báo montage, scorer, cách chia và missing theo cohort. Table 2 cho endpoint, effect, CI, p điều chỉnh và số người. Table 3 cho sensitivity, kiểm tra marker và comparator. Appendix A ghép ID và QC. B chứng minh J1–J3. C cấu hình train, ablation, seeds. D kiểm định marker, blinded review và power. E kết quả âm, mọi cặp và lỗi. F khai báo bản trước, bảng thay đổi và provenance.

## Mục tiêu nội bộ tối đa 30%

Đối chiếu với **bản ICASSP thực sự nộp hoặc xuất bản**, cả camera-ready nếu có, đồng thời dùng [bản S1 mở rộng](../papers/12_paper.md) làm mốc bảo thủ. Xác nhận trạng thái ICASSP trước khi liên hệ editor. Bài proceedings toàn văn có thể chịu quy định khác conference abstract. [SLEEP yêu cầu khai báo tài liệu liên quan và dùng iThenticate](https://academic.oup.com/sleep/pages/author-guidelines). Không có căn cứ xem 30% là quyền tự động được đăng lại.

|Thành phần|Đã có|Quy tắc cho bản journal|
|---|---|---|
|Câu hỏi và claim|Cải thiện chấm stage, exact residual, sửa/hại, transition share|3/3 RQ mới phải được giải bằng endpoint mới. Cắt câu trả lời nào chỉ cần bảng ICASSP.|
|Phương pháp|ULW, ba pole, residual, tách tám nguồn|Trích dẫn đầy đủ, tóm tắt trong tối đa 10% thân bài như một công cụ. Chuyển chi tiết sang dẫn nguồn. Định nghĩa mới J1–J4 và detector.|
|Hình, bảng, caption|Kiến trúc, ví dụ Wake/N1, ACC, ablation|0 hình và 0 bảng tái sử dụng. Hình vẽ lại từ cùng kết quả vẫn tính là cũ. Nếu cần tái sử dụng, kiểm tra giấy phép, xin quyền và thay đổi ledger.|
|Kết quả|S20/S78/S3, S1 matched ACC và sensitivity|Không dùng lại kết quả cũ làm primary. S1 mới vẫn đánh dấu dùng lại dữ liệu. Cả hai kiểm định chính dựa trên DOD.|
|Cohort|S1, S78 đã xem|Không gộp pilot với test độc lập để tăng n. Nếu tính cả development S1 và external DOD thì 100/180 người thuộc cohort cũ, vượt 30%. Nếu đếm 42 người hai nhãn so với 80 bản ghi mới thì 42/122 ≈ 34,4%. Đây không phải tỷ lệ văn bản. S78 cũng là dữ liệu cũ nếu đưa vào bài.|
|Văn bản|Mọi phiên bản, cả phụ lục|Mục tiêu bảo thủ dưới 10% token thuộc chuỗi 8 từ trùng nguyên văn, kiểm tra thêm 12 từ. Đối chiếu similarity chính thức khi có manuscript. Không coi hai chỉ số tương đương.|

**Nếu 30% áp dụng cả số người.** Với 100 người đã dùng, cần tối thiểu 234 người mới để $100/(100+N_{new})\le0,30$, tức ít nhất 154 ngoài 80 Dreem nếu các người hoàn toàn khác nhau. Nếu tính cả S78 phải kiểm lại mẫu số. Một phương án là phát triển và đánh giá nghiên cứu mới hoàn toàn trên các cohort mới, chỉ dẫn bài trước cho mô hình. Không thay định nghĩa mẫu số sau khi xem kết quả. **Thiết kế thay thế nếu hạn mức áp cho dữ liệu.** huấn luyện lại từ đầu, tách DOD-O theo người thành train/validation cố định 44/11, khóa DOD-H 25 người làm test ngoài. Chọn kênh chung F3/M2 làm đầu vào và giữ C3/M2 cho marker. Đánh giá thêm out-of-fold trên DOD-O để mô tả nội bộ. Khi đó cohort dùng trong thí nghiệm chính hoàn toàn mới so với ICASSP, nhưng S1 và S78 vẫn phải khai báo là pilot phát triển giả thuyết. Thiết kế này có test nhỏ, không thể tuyên bố cả 80 người đều là ngoại kiểm. Nếu cần power lớn hơn, ưu tiên cohort train mới đủ lớn và giữ nguyên cả hai DOD để kiểm tra. Các cohort một người chấm có thể kiểm tra marker nhưng không bổ sung vào primary nhiều người chấm.

**Checklist kiểm tra cuối.** Tạo sổ từng claim, ID hình/bảng, nguồn dữ liệu, run ID, mã so sánh và phần tái sử dụng. Đánh dấu cũ nếu chỉ thay màu, thay số chữ số hoặc thêm cột. Kiểm riêng tỷ lệ theo claim, theo tài sản, theo người và theo từ. Không tính trung bình gộp các tỷ lệ. Nếu không rõ tiêu chí của nơi nộp, gửi truy vấn kèm bản trước và bảng khác biệt. Chưa upload bản thảo riêng tư lên dịch vụ similarity.

### Draft inquiry for the editor

> We are planning a study of temporal evidence in multi-rater sleep staging. Our related ICASSP work [provide title, citation and current status] introduced a residual classifier and its logit decomposition. The proposed study uses that method to distinguish changes in probability assigned to stages endorsed by raters from changes in allocation within that set. It adds independent multi-rater cohorts, a withheld-channel assessment of NREM physiology and controlled comparisons of temporal access. We will identify all reused cohorts and provide the related manuscript and a detailed comparison. Would this scope be suitable for consideration under the journal’s prior-publication policy?

Chỉ chuyển sang thì quá khứ và khẳng định kết quả sau khi thực sự đã chạy. Không gửi bản trùng trong lúc bản trước đang xét nếu chính sách cấm.
