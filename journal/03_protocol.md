# 03 · Protocol đề xuất để khóa trước khi mở kết quả Dreem

Trạng thái **dự thảo**, chưa đăng ký trước. S1 và S78 đã được thăm dò. Không dùng kết quả DOD để quyết định lựa chọn dưới đây. Thống nhất trước với nhà nghiên cứu giấc ngủ về ngưỡng có ý nghĩa và quy tắc kiểm tra marker.

## RQ, đóng góp và kiểm định

|RQ|Đóng góp thực nghiệm mới|Điều có thể bác bỏ|
|---|---|---|
|RQ1. Does context suppress stages outside the expert vote set, or better reproduce the vote proportions within it?|C1. Phân tách thay đổi trong phân bố dự đoán ở cùng epoch, tái lập với 5 người chấm.|Nếu C0 hoặc smoothing cho kết quả tương tự sau calibration, bỏ tuyên bố về giá trị riêng của ngữ cảnh học được.|
|RQ2. Is the support gain associated with independent NREM markers beyond stage persistence and scorer votes?|C2. Kiểm định liên hệ với marker ở kênh giữ riêng, có đối chứng theo thời gian, mức đồng thuận và độ sâu.|Nếu hiệu ứng tương tự sau dịch marker hoặc biến mất khi khống chế auto-correlation, chỉ kết luận về phân bố phiếu.|
|RQ3. How much of the effect requires future information?|C3. Đường cong độ trễ thực sự khi train lại cùng thông tin được phép quan sát, đối chiếu với can thiệp head cố định.|Nếu past-only tương đương, bỏ tuyên bố hai chiều là cần thiết. Nếu chỉ can thiệp có hiệu ứng, giới hạn kết luận ở trọng số đã fit.|

## Công thức để triển khai

Với $R$ người chấm hợp lệ, $q_c=R^{-1}\sum_r 1(y_r=c)$, $S=\{c:q_c>0\}$, $p=\mathrm{softmax}(z/T)$, đặt $m=\sum_{c\in S}p_c$. Khi $m>0$,

$$
\mathcal L(q,p)=-\sum_c q_c\log p_c
=\underbrace{-\log m}_{L_{set}}+
\underbrace{-\sum_{c\in S}q_c\log(p_c/m)}_{L_{within}}.\tag{J1}
$$

Tính bằng logsumexp để tránh underflow. Nếu tất cả đồng thuận thì $L_{within}=0$. Khi mọi lớp đều có phiếu thì $L_{set}=0$. Tỷ trọng phiếu chứa nhiễu lấy mẫu. $L_{within}=H(q)+D_{KL}(q\Vert p_{|S})$, nên entropy quan sát triệt tiêu trong hiệu ghép cặp. Không dùng tỷ số hai mức thay đổi nếu mẫu số gần 0. Không xem hai thành phần là hai loss huấn luyện độc lập.

$$
G_i^a=|E_i|^{-1}\sum_{t\in E_i}(L^a_{C0,it}-L^a_{B0,it}),\quad
\Delta^a=\frac{1}{N}\sum_i G_i^a,\qquad a\in\{set,within,total\}.\tag{J2}
$$

Trên Dreem, $E_i$ chính là epoch đạt QC có 5 phiếu hợp lệ, đúng hai lớp được chọn (4–1 hoặc 3–2). Phân tích phụ gồm mọi epoch, ≥3 lớp, ≥4 phiếu và rút ngẫu nhiên hai phiếu bằng cách liệt kê đủ 10 cặp. Báo tỷ lệ bị loại theo người. Giữ trọng số bằng nhau theo người, không theo số phiếu hay số epoch. Lặp lại bằng cách định nghĩa tập từ bốn chuyên gia, rồi đo NLL nhãn của chuyên gia thứ năm trên toàn bộ epoch hợp lệ. Xoay đủ năm lượt, tách tỷ lệ người thứ năm chọn ngoài tập. Không ép nhãn ngoài tập vào loss có điều kiện bị vô hạn.

Để chia hiệu ứng theo hai nguồn $P,F$ của mô hình cũ, đặt $V(A)=-L(q,\mathrm{softmax}((z_{local}+\sum_{g\in A}g)/T))$, với $z_{local}$ gồm parent, toàn bộ local và bias. Dùng chung nhiệt độ của B0 cho mọi can thiệp.

$$
\phi_P=\tfrac12[V(P)-V(\varnothing)+V(P,F)-V(F)],\quad
\phi_F=V(P,F)-V(\varnothing)-\phi_P.\tag{J3}
$$

Đây là [Shapley hai nhóm](https://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions) với baseline xóa đóng góp. Tính riêng cho từng thành phần của J1. Dùng test đại số $\phi_P+\phi_F=V(P,F)-V(\varnothing)$ trên mọi epoch. Kết quả không định danh nguyên nhân sinh học.

## E0 · Nguồn và ranh giới train/test

- **Development.** S1 có lưu outputs 7 kênh. Muốn huấn luyện lại với montage mới phải dựng lại tín hiệu từ [NEMAR nm000111](https://nemar.org/dataexplorer/detail?dataset=nm000111) theo [manifest bản v1.0.1](https://data.nemar.org/nm000111/v1.0.1/manifest.json). Cache raw S1 chưa có trong cây Linear-BIM hiện tại. So khớp epoch ID, scaler, đơn vị µV, polarity, các đoạn loại, subject 40 và số lượng trước khi dùng. Không dựa vào 42 người có scorer 2 để tinh chỉnh ngoại kiểm.
- **External.** [Guillot và cộng sự](https://arxiv.org/pdf/1911.03221) mô tả 25 người khỏe và 55 người OSA, mỗi bản ghi có năm chuyên gia. [Bản phát hành tín hiệu](https://zenodo.org/records/15900394) gồm hai ZIP khoảng 58,1 GB nén tổng cộng. [Repo chính](https://github.com/Dreem-Organization/dreem-learning-open) ghi nhận bản ghi DOD-O thừa thiếu consensus. Dùng giao ID với [năm bộ phiếu](https://github.com/Dreem-Organization/dreem-learning-evaluation), kiểm tra timestamp đầu, số mẫu, chiều dài epoch và −1. Loại bản ghi lệch không giải thích được, cấm dịch nhãn để tối đa ACC.
- **Montage khả thi cần kiểm tra.** S1 có O1-A2 và C3-A2. DOD-H có F3/M2 và F3/O1 theo bài gốc, nên thử dựng O1/M2 bằng hiệu hai đạo trình nếu cùng bộ lọc, mốc thời gian, gain và dấu. DOD-O có O1/M2 trực tiếp. Dùng O1 cùng EOG và EMG đã chuẩn hóa nếu tương thích, giữ C3/M2 để đo spindle. Kiểm tra O1 dẫn xuất với O1 đo trực tiếp trên dữ liệu kỹ thuật riêng trước khi khóa. Hai kênh dùng chung reference, có dẫn truyền thể tích. Vì vậy thêm mô hình chỉ EOG/EMG làm sensitivity. Nếu montage không khớp, chuyển sang thiết kế train/test nội cohort theo subject, gọi là tái lập nội bộ, không gọi zero-shot.
- Dữ liệu ngoại kiểm không được dùng để chọn epoch, chọn tham số, fit scaler toàn cohort hoặc temperature. Phân tích riêng DOD-H và DOD-O. Không diễn giải khác biệt giữa hai tập là tác động bệnh vì thiết bị, tuổi và nguồn thu khác nhau.

## E1 · Mô hình và ngân sách

1. Trước tiên chạy một fold kỹ thuật S1 để xác minh dữ liệu. Sau đó chia 100 người S1 thành 5 nhóm cố định theo ID, xoay 80 train/20 validation. Chọn checkpoint trên validation, fit temperature từng mô hình với scorer 1. Mỗi thành viên dự đoán mỗi bản ghi ngoài, trung bình xác suất năm thành viên. Khi tính J3 trên ensemble, can thiệp ở từng thành viên rồi lấy trung bình xác suất trước khi tính loss. Giữ phân tích từng seed riêng.
2. Bộ tối thiểu gồm U0, C0, B0, BFIX, BiGRU, past-only, future-only, bộ lọc ba epoch và HMM. HMM ước lượng transition trên train, smoothing Laplace +1, dùng emission proxy xác suất parent chia prior train và forward–backward theo từng đoạn. Cùng một frozen parent trong mỗi fold. Chọn hyperparameter theo validation cùng ngân sách. U0 và HMM không cần train head.
3. Với 3 seed (32, 113, 2026), 5 split, 1 parent và 6 head cần 15 lượt parent và 90 lượt head. Các điểm look-ahead 1, 2, 4 epoch thêm 45 lượt head. Với mỗi $t$, cắt nhánh tương lai sau $t+k$, đặt state biên bằng 0 và train đúng cửa sổ đó. Không cho normalization hay backbone nhìn quá giới hạn. Lặp C0/B0 với một encoder epoch-local khác, ví dụ CNN 1D độc lập. Không dùng embedding đã chứa bối cảnh làm đối chứng local.
4. Khi đủ điều kiện triển khai, chạy các null gồm đổi thứ tự trong recording, dịch vòng nguyên khối qua nhiều khoảng, thay ngữ cảnh bằng đoạn cùng stage và cùng phần đêm từ người khác, giữ nguyên epoch đích. Các phép sử dụng nhãn thủ công chỉ là phân tích sau dự đoán. Phân biệt xóa sau train với retrain.

## E2 · Marker NREM và ý nghĩa khoa học

**Marker chính đề xuất.** Với bất đồng N1/N2, phát hiện spindle trên C3 giữ riêng. Đóng băng phiên bản detector và tham số sau pilot development. Có thể khởi tạo từ [YASA](https://yasa-sleep.org/generated/yasa.spindles_detect.html). Chạy trên đoạn liên tục không đưa hypnogram vào detector, QC mất kênh, clipping, nhiễu cơ và EOG. Quy ước một sự kiện thuộc epoch chứa tâm. Kiểm tra mù một mẫu gồm cả cửa sổ có và không có event bởi hai người đọc, báo precision, recall và bất đồng. Detector hỏng thì dừng kết luận marker. Không chọn ngưỡng theo tương quan với BIM.

Giả thuyết định hướng cần khóa là spindle hiện diện đi kèm mức tăng log odds N2 so với N1 do ngữ cảnh sau khi đã giữ cố định evidence hiện tại. Định nghĩa $D=\log(p_{B0,N2}/p_{B0,N1})-\log(p_{C0,N2}/p_{C0,N1})$. Trên epoch chỉ có phiếu N1/N2, ước lượng

$$
D_{it}=\alpha_i+\beta\,\mathrm{Spindle}_{it}+f(\mathrm{time}_{it})+\gamma^\top X_{it}+\epsilon_{it}.\tag{J4}
$$

Dùng intercept theo người, thời gian tương đối spline cố định, $X$ gồm tỷ lệ phiếu N2, margin local, mức persistence trong 2 phút trước/sau, chất lượng kênh, năng lượng sigma nền, EOG/EMG. Chuẩn hóa theo train hoặc quy tắc đã khóa. Báo thêm mô hình tối giản không điều chỉnh tỷ lệ phiếu vì conditioning có thể gây thiên lệch. Dịch vòng chuỗi event 1.000 lần trong đoạn cùng người, tránh ±120 giây quanh điểm gốc, giữ cấu trúc cụm và đối chiếu với null ghép theo stage và thời điểm. Kiểm tra ngoài tập bất đồng trên toàn bộ cửa sổ NREM. Đo J4 cho HMM và BiGRU. Marker chấm stage cũng được người chấm nhìn thấy. Đây là tương hợp điện sinh lý quan sát được, không chứng minh nguồn phát hay quan hệ nhân quả.

**Phụ.** Với N2/N3 dùng tỷ phần thời gian có sóng chậm từ detector độc lập, đối chiếu phổ delta, ghép theo chiều chuyển và phần đêm. Xem trajectory ±120 giây quanh marker liên tục, không định vị bằng dự đoán BIM. Bỏ cách diễn giải “sinh lý N2 phổ quát” nếu chỉ thấy đổi ở ranh giới nhãn.

## E3 · Quy tắc thống kê và quyết định

- Định trước một kiểm định chính cho J2 (set, C0−B0) và một cho J4 (β spindle). Báo hiệu, khoảng 95% bootstrap theo người phân tầng cohort, lấy lại toàn bộ epoch mỗi người, 10.000 lần. Kiểm định hai phía với SE cluster theo người có hiệu chỉnh mẫu nhỏ hoặc wild cluster bootstrap, Holm cho hai phép kiểm. Gộp hai cohort bằng trọng số 1/2 mỗi cohort và báo riêng dấu, cỡ hiệu ứng từng cohort. RQ3 và tương tác là secondary, điều chỉnh FDR trong từng họ. Không lấy fold hoặc seed làm người độc lập.
- Power sơ bộ cho trung bình ghép cặp với α hai phía 0,025 và power 80% theo xấp xỉ chuẩn là $d_{min}\approx3.08/\sqrt{N}$. Nếu đủ 25, 55 và 80 người thì lần lượt 0,62, 0,42 và 0,34 SD. Đây là phép kiểm tra quy mô, không phải power chính thức cho J4 hoặc estimand phân tầng. Trước khi chạy, mô phỏng theo người với số epoch thiếu, tần suất event, tương quan trong đêm và trọng số cohort. Nếu quá ít người có cả hai trạng thái spindle, tăng cohort hoặc hạ J4 xuống exploratory trước khi xem hiệu ứng.
- Nếu muốn tuyên bố phần within nhỏ về thực hành, cần xác định biên tương đương độc lập trước và dùng TOST. Không chọn biên từ CI pilot. Kiểm tra thêm NLL tổng, Brier, reliability, tỷ lệ khớp scorer bị giữ lại và sự cố tăng tự tin sai. Nếu set tốt hơn nhưng NLL tổng hoặc scorer độc lập xấu đi, kết luận có đánh đổi.
- **Go cho SLEEP** khi tái lập ngoài mẫu, kiểm soát được calibration và comparator, có diễn giải phù hợp với marker hoặc đóng góp đo lường rõ. **Go cho JNeurosci** chỉ khi liên hệ sinh lý lặp lại trên dữ liệu độc lập và có giải thích thay thế đã bị kiểm tra. **Dừng mở rộng claim** nếu null cùng mức hoặc chỉ S1 cho tín hiệu. Báo kết quả âm và tránh dò lại cửa sổ trên cùng test.
