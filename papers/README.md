# Linear-BIM · Bộ tài liệu viết bài

**Điểm xuất phát** là [bản đồ bài báo](01_PAPER_MAP.md) và [hướng dẫn viết](00_WRITING_BRIEF.md). Đọc liền mạch bằng [bản thảo tiếng Anh](12_paper.md). Thư mục này phát triển từ PDF Linear-BIM, bổ sung bằng chứng ISRUC-S1 và phân tích độ nhạy theo checkpoint. Giữ nguyên thư mục lịch sử `paper/`.

Câu hỏi chính là khi một bộ phân loại theo từng epoch đổi quyết định sau khi nhận thêm ngữ cảnh, phần nào của thay đổi thực sự đến từ các epoch khác? Linear-BIM cho phép tách phần đó ra. Trên S1, độ chính xác tăng từ 76,59% lên 80,20% với test độc lập theo người. Ngữ cảnh cũng có thể khiến mô hình đổi từ đúng sang sai.

|Cần làm gì|Tệp|
|---|---|
|Chốt luận điểm, đóng góp, giới hạn và bố cục|[00_WRITING_BRIEF](00_WRITING_BRIEF.md)|
|Tra RQ, hình, bảng, công thức và bằng chứng|[01_PAPER_MAP](01_PAPER_MAP.md)|
|Biên tập bài chính, caption và ba bảng|[12_paper](12_paper.md)|
|Mô tả dữ liệu, huấn luyện, đối chứng và thống kê|[Phụ lục A](13_appendix_A.md)|
|Kiểm tra ký hiệu, chứng minh và mã nguồn|[Phụ lục B](09_methods.md)|
|Tra từng lớp, fold, can thiệp, CI và hằng số thời gian|[Phụ lục C](15_appendix_C.md)|
|Xem hình theo người, đối chiếu các phiên bản và tái lập|[Phụ lục D](17_appendix_D.md)|
|Tra nguồn trích dẫn theo số mới|[16_references](16_references.md)|
|Lấy hình cho LaTeX hoặc Markdown|[figures](figures/) gồm PDF vector và PNG|

![Linear-BIM and BIM-Explain](figures/fig1_model.png)

## Kiểm tra từ thư mục gốc

```bash
uv run --no-project --with numpy python scripts/check_review_evidence.py --check-sources
uv run --no-project --with numpy --with scipy --with matplotlib python papers/build.py
```

Lệnh đầu kiểm tra gói số liệu PDF. Lệnh sau sinh lại Phụ lục C và hình từ [paper_v1.json](../review_evidence/paper_v1.json) và [supplement.json](supplement.json). Có thể chạy trực tiếp bằng Python ≥3.10 khi đã cài NumPy, SciPy và Matplotlib. Nếu chỉ chuyển thư mục này cho đồng tác giả, toàn bộ nội dung đọc và hình đã có sẵn. Để chạy lại script, giữ cả `review_evidence/` và `scripts/check_review_evidence.py` theo cấu trúc repo. Xem [Phụ lục D](17_appendix_D.md) để xuất lại từ dữ liệu trên server.
