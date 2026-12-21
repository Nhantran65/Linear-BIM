# 01 · Bản đồ bài báo

## RQ ↔ đóng góp ↔ bằng chứng

|Câu hỏi nghiên cứu bằng tiếng Anh|Đóng góp|Câu trả lời có bằng chứng|Vị trí|
|---|---|---|---|
|RQ1. Can a compact temporal head improve a frozen epoch classifier on unseen subjects?|C1. A bidirectional residual head with three shared poles.|S1 tăng 3,61 pp ACC gộp, 87/100 người tốt hơn. BFIX sát B0.|§2–4.1, Fig. 1, Table 1, A, C.1|
|RQ2. Can the added logit margin be assigned exactly to current, past, future and bias terms?|C2. An eight-term source decomposition and a fixed-weight intervention procedure.|Eq. 4 tách phần hiện tại. Bỏ hai hướng làm margin N1–Wake đổi từ +1,422 thành −0,627 trong ví dụ.|§2, §4.2, Fig. 2, Table 3, B, C.3|
|RQ3. When does context support correct and harmful reversals, and how robust are the gains to checkpoint choice?|C3. Paired evidence across protocols, including failure cases and checkpoint sensitivity.|S1 có 6.236 ca sửa đúng và 3.132 ca làm sai. S3 đảo dấu ở update 200. Tỷ trọng innovation tăng quanh chuyển giai đoạn ở S20/S78.|§4.1–5, Tables 1–3, Fig. C1, C.1–4, D|

## Hình và bảng

|Tài sản|Cách đọc và vị trí|Nguồn|
|---|---|---|
|[Fig. 1 PDF](figures/fig1_model.pdf) · [PNG](figures/fig1_model.png)|Đặt trước Eq. 1. Đường trên giữ nguyên logits. Nhánh dưới giải thích phần cộng thêm.|BIM.features và pure_local_history_decomposition, sơ đồ mới trong build.py|
|[Fig. 2 PDF](figures/fig2_margin.pdf) · [PNG](figures/fig2_margin.png)|§4.2. Ba cột đậm là mức margin, các cột còn lại là thay đổi. Không cộng cả các cột tổng.|paper_v1.figure2, S20 fold 0, entry 0, epoch index 60|
|[Fig. C1 PDF](figures/figC1_subjects.pdf) · [PNG](figures/figC1_subjects.png)|Bổ sung Table 1. Trục ngang xếp theo mức tăng, không phải ID hay thời gian.|supplement.paired_counts|
|Table 1|S1 outer test, 5 dòng chính. Z0 nằm ở C.1.|supplement.s1 và A.2|
|Table 2|Đối chiếu selected với update 200. C.2 có số đúng từng fold.|paper_v1.datasets và supplement.fixed|
|Table 3|Can thiệp sau huấn luyện trên S20. Ba dòng scale bổ sung trong C.3.|paper_v1.analyses.s20.ablation_cm|
|C.4|Chuyển giai đoạn, số outcome, median, CI và τ theo fold.|paper_v1.analyses, supplement.events|

## Công thức

|Eq.|Ký hiệu cần định nghĩa khi xuất hiện|Nguồn và RQ|
|---|---|---|
|1|D là chiều embedding, h=16, λ là decay, τ tính theo epoch|B.1, RQ1|
|2|s=−1 quá khứ, +1 tương lai, trạng thái biên bằng 0|B.1, RQ1|
|3|q có 13 khối × 16, z⁰ đóng băng, W và b khởi tạo 0|B.1, RQ1|
|4|M và I là hai khối trọng số, n là trạng thái cạnh bên|B.2, RQ2|
|5|L gom toàn bộ phần hiện tại, H là 6 phần ngữ cảnh|B.2, RQ2|
|6|u là hiệu hai logit, xóa nhóm trên cả 5 lớp|B.3, RQ2|
|7|R chỉ tính bằng chứng dương theo nguồn, J dùng trị tuyệt đối theo tọa độ|B.3, RQ3|
|8|V bỏ padding, N đếm tham số head|B.4, RQ1|

Eq. 1–5 lặp lại ở B để phụ lục tự đọc được. Khi ghép LaTeX, giữ một nhãn cho mỗi phương trình và dùng tham chiếu ở B. Bản PDF gốc có bốn phương trình và hai bảng. Số thứ tự trong bộ này theo [bản thảo mới](12_paper.md).
