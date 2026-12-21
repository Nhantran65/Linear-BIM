# 05 · Tái lập và provenance

Tạo trên nền Git `78d4281`. Script chạy từ thư mục gốc, đọc dữ liệu ở chế độ read-only, ghi đè kết quả cùng tên trong journal. Các tệp JSON trong thư mục này chỉ chứa thống kê gộp và ghi chú nghiên cứu. Không kèm tín hiệu, dự đoán từng epoch, checkpoint hoặc nhãn từng đêm.

## Kết quả local

Môi trường pilot dùng Python 3.13.11, torch 2.8.0+cpu, NumPy 2.5.4, SciPy 1.16.3, Matplotlib 3.10.7. Cần có package trong src và bản nghiên cứu đầy đủ. Với Python của môi trường đã cài các thư viện trên, dùng lệnh sau.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python journal/pilot.py
python journal/controls.py
python journal/partition.py
python journal/calibrate.py
python journal/figure.py
```

|Script|Đầu vào và kiểm tra|Kết quả|
|---|---|---|
|[pilot.py](pilot.py)|S1 clean và S78. So các mảng nhãn, subject, epoch, logits giữa hai nguồn. Kiểm hash 10 head S78, tính lại residual từ q, sai số tối đa 6,74e−6. EEG từ data/s78/cache/flat/x.npy.|[pilot.json](pilot.json), [pilot.png](pilot.png), [PDF](pilot.pdf)|
|[controls.py](controls.py)|Đối chứng từ frozen_outputs và attributions S1. AUC theo người dùng hạng trung bình khi trùng điểm.|[controls.json](controls.json)|
|[partition.py](partition.py)|J1, J3 với logits nguyên, kiểm tổng bằng đại số trên từng epoch. Phần by_pair theo thứ tự W, N1, N2, N3, REM và [total, set, within].|[partition.json](partition.json)|
|[calibrate.py](calibrate.py)|5 fold có hai scorer. Kiểm SHA-256 cache validation và head, đối chiếu ACC validation và argmax test. Nhiệt độ scalar trong [0,1 đến 10] bằng tối thiểu hóa NLL scorer 1. Smooth lặp giá trị biên khi thiếu hàng xóm, reset ở khoảng trống.|[calibrated.json](calibrated.json), thứ tự [mean, low, high]|
|[figure.py](figure.py)|Chỉ cần calibrated.json, NumPy và Matplotlib.|[partition.png](partition.png), [PDF](partition.pdf)|

Đường dẫn S1 là `artifacts/frozen/sleep_ulw_isruc_s1/reports/isruc-s1-clean-2026-08-30/`. S78 là `artifacts/frozen/s78/`. Có một dòng scope cũ “held-out-selected” trong METHOD_SPEC.md của S1. Dùng report.json, training manifest, tên checkpoint và các tập subject để xác định run. [Mã kiểm tra](../papers/export.py) đối chiếu vai trò 80/10/10. Pilot không chứng thực độc lập lịch sử mở test.

Replay T0 CPU khác logits đã lưu tối đa 0,00303 dù argmax test trùng. C0/B0/BFIX lệch tối đa 5,73e−6. Mọi test score mô hình đã fit dùng logits lưu gốc. Calibration dùng embedding validation và head replay CPU. Đây là sensitivity, không thay thế tái lập trên pipeline gốc. Seed bootstrap không bao gồm sai số ước lượng nhiệt độ. Pilot và calibrated JSON đã cho cùng hash khi chạy lặp trên máy này.

## Kiểm đếm nhãn ngoài

Chỉ cần Python chuẩn và Git. Tạo thư mục tạm mới rồi lấy bản cố định. Không cần tải hai ZIP tín hiệu để kiểm đếm.

```bash
workdir=$(mktemp -d)
git clone https://github.com/Dreem-Organization/dreem-learning-evaluation.git "$workdir/eval"
git -C "$workdir/eval" checkout --detach 1e4c142d84634b60898845243b01b81d7eb4acec
python3 journal/dod_inventory.py "$workdir/eval"
```

[Script inventory](dod_inventory.py) kiểm giao ID, độ dài, miền nhãn của năm người chấm. [Kết quả](dod_inventory.json) chưa xác nhận liên kết tín hiệu–nhãn hay chất lượng EEG. Kho tham chiếu là [Dreem Learning Evaluation](https://github.com/Dreem-Organization/dreem-learning-evaluation).

## Kiểm overlap khi đã có manuscript

```bash
python3 journal/overlap.py journal/manuscript.md Linear_BIM_Paper.pdf papers/12_paper.md
```

Thay đường dẫn đầu bằng bản tương lai. PDF cần pdftotext. [Script](overlap.py) chuẩn hóa Unicode và chữ hoa, đếm vị trí token của bản mới thuộc ít nhất một cụm nguyên văn 8 hoặc 12 từ trong bản cũ. Tính hợp các vị trí một lần, tránh đếm lặp. Đầu vào văn bản bao gồm mọi phần được trích xuất. Chạy riêng văn bản thân bài đã tách và bản đầy đủ. Kiểm tra thứ tự cột, công thức và ngắt dòng PDF. Công cụ không nhận ra paraphrase, dịch, trùng ý, trùng dữ liệu hay hình. Self-test một file với chính nó cho 100%. Chưa có số similarity chính thức của bài tương lai.

## Năm nhánh nghiên cứu

[Outline](outline.yaml) và [schema](fields.yaml) cho một batch 5 chủ đề. Kết quả gồm [disagreement](results/disagreement.json), [physiology](results/physiology.json), [cohorts](results/cohorts.json), [venues](results/venues.json), [controls](results/controls.json). Cả 5 đạt 7/7 trường. Kiểm schema không đảm bảo đúng thông tin. Đã cập nhật DOI Huijben theo PubMed và xác minh coverage S1/DOD bằng script. Ghi chú trong JSON là vật liệu nghiên cứu, chưa phải bibliography cuối. Vẫn cần xác minh chính sách ở ngày nộp, QC tín hiệu và replication.
