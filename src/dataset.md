# README — Bộ dữ liệu đóng gói nhị phân `ijepa224`

Thư mục `ijepa224` chứa toàn bộ dữ liệu ImageNet-100 (100 lớp, độ phân giải $224 \times 224$) đã được tiền xử lý, chia tập và đóng gói thành định dạng nhị phân để nạp trực tiếp vào GPU qua `np.memmap`, loại bỏ nghẽn cổ chai I/O khi đọc hàng trăm nghìn tệp ảnh rời rạc trong quá trình huấn luyện.

---

## 1. Công dụng từng tệp và thư mục trong `ijepa224/`

| Tên tệp / thư mục | Loại | Công dụng chi tiết |
| :--- | :--- | :--- |
| **`splits/`** | Thư mục | Chứa 11 tệp `.csv` quản lý danh sách chỉ mục (`idx`), nhãn (`label`) và đường dẫn tương đối cho từng kịch bản huấn luyện và đánh giá. |
| **`aug0.bin` – `aug3.bin`** | Dữ liệu ảnh nhị phân | Lưu nối tiếp chuỗi byte JPEG (chất lượng 90, độ phân giải $224 \times 224$) của 130.000 ảnh huấn luyện qua 4 lần cắt ngẫu nhiên độc lập (`RandomResizedCrop(224, scale=(0.3, 1.0))`, không lật ngang/đổi màu). Trong giai đoạn Pretrain, mỗi epoch sẽ chọn ngẫu nhiên 1 trong 4 kho này để nạp dữ liệu. |
| **`aug0.off.npy` – `aug3.off.npy`** | Mảng chỉ mục byte | Mảng NumPy `int64` (gồm `130.001` phần tử) lưu tọa độ byte bắt đầu và kết thúc của từng ảnh trong tệp `aug*.bin` tương ứng (`mm[off[idx]:off[idx+1]]`), giúp truy xuất ngẫu nhiên tức thì $O(1)$. |
| **`eval_train.bin`** | Dữ liệu ảnh nhị phân | Lưu 130.000 ảnh huấn luyện đã cắt chuẩn trung tâm (`Resize(256)` + `CenterCrop(224)`), dùng để huấn luyện bộ phân loại tuyến tính (Linear Probing). |
| **`eval_train.off.npy`** | Mảng chỉ mục byte | Mảng tọa độ byte đi kèm với `eval_train.bin` (`130.001` phần tử). |
| **`eval_val.bin`** | Dữ liệu ảnh nhị phân | Lưu 5.000 ảnh kiểm thử (`val`) đã cắt chuẩn trung tâm (`Resize(256)` + `CenterCrop(224)`), dùng để đánh giá độ chính xác cuối cùng. |
| **`eval_val.off.npy`** | Mảng chỉ mục byte | Mảng tọa độ byte đi kèm với `eval_val.bin` (`5.001` phần tử). |
| **`meta.json`** | Siêu dữ liệu | Ghi lại toàn bộ cấu hình đóng gói (`K=4` views, `quality=90`, `seed=0`, tổng số ảnh train/val và mô tả phép biến đổi) để đảm bảo tính tái lập thực nghiệm. |
| **`preview.png`** | Ảnh kiểm tra | Lưới ảnh đối chiếu 4 mẫu ngẫu nhiên (gồm ảnh gốc, 4 góc cắt `aug0`–`aug3` và ảnh `eval`) để kiểm tra trực quan chất lượng dữ liệu trước khi huấn luyện. |

---

## 2. Chi tiết 11 tệp chia dữ liệu bên trong `splits/`

* **`train_all.csv`** (130.000 mẫu — 1.300 ảnh/lớp): Toàn bộ tập huấn luyện dùng cho giai đoạn tiền huấn luyện không nhãn (Pretraining).
* **`dev.csv`** (5.000 mẫu — 50 ảnh/lớp): Tập phát triển tách cố định từ tập train để tinh chỉnh siêu tham số (learning rate, weight decay) cho bước đánh giá tuyến tính.
* **`train_100.csv`** (125.000 mẫu — 1.250 ảnh/lớp): Phần dữ liệu huấn luyện có nhãn còn lại sau khi tách `dev.csv`, dùng cho kịch bản Linear Probing 100% nhãn.
* **`train_10_seed1.csv`, `train_10_seed2.csv`, `train_10_seed3.csv`** (13.000 mẫu/tệp — 130 ảnh/lớp): 3 tập con lấy mẫu phân tầng độc lập ở mức **10% nhãn** để tính độ chính xác trung bình và độ lệch chuẩn (`mean ± std`).
* **`train_1_seed1.csv`, `train_1_seed2.csv`, `train_1_seed3.csv`** (1.300 mẫu/tệp — 13 ảnh/lớp): 3 tập con lấy mẫu phân tầng độc lập ở mức **1% nhãn** cho bài toán học ít nhãn (low-shot).
* **`val.csv`** (5.000 mẫu — 50 ảnh/lớp): Tập kiểm thử chuẩn dùng để báo cáo kết quả Top-1 Accuracy cuối cùng.
* **`classes.csv`**: Bảng ánh xạ 100 mã lớp WordNet (`wnid`, ví dụ `n01440764`) sang nhãn số nguyên (`0` đến `99`).

---

## 3. Mã mẫu đọc nhanh một mẫu ảnh trong PyTorch

```python
import io
import numpy as np
import pandas as pd
from PIL import Image

DATA_DIR = "/kaggle/input/ijepa224"
df = pd.read_csv(f"{DATA_DIR}/splits/train_all.csv")

# Ánh xạ tệp nhị phân vào bộ nhớ ảo (không tốn RAM)
offsets = np.load(f"{DATA_DIR}/aug0.off.npy")
memmap_bin = np.memmap(f"{DATA_DIR}/aug0.bin", dtype=np.uint8, mode="r")

# Đọc ảnh ở dòng đầu tiên theo cột idx
row = df.iloc[0]
idx, label = int(row["idx"]), int(row["label"])
img_bytes = memmap_bin[offsets[idx] : offsets[idx + 1]].tobytes()
image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
```