# Kế hoạch làm báo cáo

**Đề tài:** Tái lập một phần thử nghiệm của I-JEPA trên ImageNet-100: ảnh hưởng của cách che ảnh

**Trọng tâm:** nhóm tự chạy I-JEPA, báo cáo kết quả, so với bài báo gốc và giải thích sự khác biệt.

## 1. Thử nghiệm sẽ làm

Tái lập **Bảng 6** của bài gốc: so ba cách che ảnh khi huấn luyện I-JEPA.

| Lần chạy | Cách che | Vùng cần dự đoán | Phần mô hình được nhìn |
|---|---|---|---|
| 1 | Multi-block (đề xuất của bài báo) | 4 khối, mỗi khối 15–20% ảnh | Khối lớn 85–100%, bỏ phần trùng |
| 2 | Block | 1 khối 60% ảnh | Phần còn lại |
| 3 | Random | 60% số patch chọn ngẫu nhiên | Phần còn lại |

Ba lần chạy giống nhau mọi thứ, chỉ khác cách che.

| | Bài gốc (Bảng 6) | Nhóm |
|---|---|---|
| Dữ liệu | ImageNet-1K | ImageNet-100 |
| Mô hình | ViT-B/16 | ViT-S/16 |
| Số epoch | 300 | 100 |
| Đánh giá | Linear probe, 1% nhãn | Linear probe, 1%, 10% và 100% nhãn |

- Đánh giá thêm một mô hình chưa huấn luyện làm mốc, để biết việc huấn luyện học được bao nhiêu.
- Làm thêm nếu còn GPU: đổi số khối dự đoán thành 1 hoặc 2 (Bảng 10 của bài gốc).
- Chạy thử 1 epoch trước. Nếu quá lâu thì giảm epoch, giảm như nhau cho cả ba.

## 2. Báo cáo viết gì (12–15 trang)

### Đặt vấn đề (khoảng 2 trang)

- Ảnh có nhãn ít, cần học từ ảnh không nhãn.
- I-JEPA dự đoán đặc trưng của vùng bị che thay vì điểm ảnh.
- Bài báo cho rằng cách che ảnh quyết định chất lượng đặc trưng.
- Câu hỏi của nhóm: điều đó còn đúng khi dữ liệu và mô hình nhỏ hơn nhiều không?

### Phương pháp (3–4 trang)

- Cách I-JEPA hoạt động, kèm 5–7 công thức chính.
- Ba cách che, dữ liệu, mô hình, thông số, cách đánh giá.
- Những chỗ nhóm làm khác bài gốc và lý do.

### Kết quả (3–4 trang)

Độ chính xác Top-1 (%):

| Cách che | Bài gốc (1% nhãn) | Nhóm (1% nhãn) | Nhóm (10% nhãn) | Nhóm (100% nhãn) |
|---|---|---|---|---|
| Multi-block | 54,2 | | | |
| Block | 20,2 | | | |
| Random | 17,6 | | | |
| Chưa huấn luyện | Không có | | | |

- **1%** (khoảng 13 ảnh/lớp): đối chiếu với bài gốc.
- **10%** (khoảng 130 ảnh/lớp): kết quả ít nhãn chính của nhóm.
- **100%**: xem đặc trưng đạt được đến đâu khi đủ nhãn.
- Với 1% và 10%, lấy mẫu ảnh có nhãn 3 lần, ghi trung bình ± độ lệch chuẩn.

Kèm biểu đồ loss, độ chính xác theo epoch, thời gian huấn luyện. Chỉ nêu số liệu.

### Bàn luận và kết luận (3 trang)

- Thứ hạng ba cách che của nhóm có giống bài gốc không?
- Khoảng cách giữa chúng lớn hơn hay nhỏ hơn?
- Vì sao khác: ít dữ liệu, mô hình nhỏ, ít epoch, ít lớp phân loại. Chỉ nêu là nguyên nhân khả dĩ nếu chưa kiểm chứng.
- Hạn chế và kết luận 2–3 câu.

Không so trực tiếp con số tuyệt đối vì nhóm phân loại 100 lớp, bài gốc 1.000 lớp.

### Phụ lục (không quá 20 trang)

Công thức chi tiết, bảng thông số, đoạn mã chính, log huấn luyện.

## 3. Thứ tự thực hiện

| Bước | Việc | Viết được phần nào |
|---|---|---|
| 1 | Chuẩn bị dữ liệu, viết mã, chạy thử | Đặt vấn đề, Phương pháp |
| 2 | Huấn luyện ba lần chạy | Cập nhật Phương pháp |
| 3 | Đánh giá, lập bảng và biểu đồ | Kết quả |
| 4 | So sánh, rà soát | Bàn luận, Kết luận, Tóm tắt |
