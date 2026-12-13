# Học tự giám sát từ hình ảnh với I-JEPA

## Thông tin học phần và nhóm

- **Học phần:** Hệ thống thông minh
- **Lớp học phần:** 22Nh10
- **Tên đề tài:** Học tự giám sát từ hình ảnh với I-JEPA ( Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture )
- **Thành viên:**
  - Trần Minh Vũ — [@Vuugithub0523](https://github.com/Vuugithub0523)
  - Trương Thế Sơn — [@theson2810](https://github.com/theson2810)

## I-JEPA trên ImageNet-100: hướng dẫn chạy Kaggle

Dự án gồm ba notebook tiền huấn luyện I-JEPA với ba chiến lược che ảnh và một notebook so sánh biểu diễn bằng linear probe. Các notebook có thể chạy độc lập trên Kaggle; chúng tự clone source I-JEPA chính thức khi bật Internet. Thư mục src/ và scripts/ hiện là khung cho phần triển khai tiếp theo, vì vậy **hãy chạy các notebook trong notebooks/, không chạy scripts/train.py**.

## 1. Các notebook

| Notebook | Thí nghiệm |
|---|---|
| [01_ijepa_multiblock.ipynb](notebooks/01_ijepa_multiblock.ipynb) | 4 target block, mỗi block chiếm 15–20% ảnh; context block lớn |
| [02_ijepa_block.ipynb](notebooks/02_ijepa_block.ipynb) | 1 target block liền kề, chiếm khoảng 60%; context là phần bù |
| [03_ijepa_random.ipynb](notebooks/03_ijepa_random.ipynb) | Chọn ngẫu nhiên 60% patch làm target; context là 40% còn lại |
| [04_compare_results.ipynb](notebooks/04_compare_results.ipynb) | Linear probe với 1%, 10%, 100% nhãn; so sánh ba encoder và encoder chưa pretrain |

Cấu hình theo bảng thực nghiệm gần nhất: ImageNet-100, ViT-S/16, ảnh 224×224, 120 epoch, GPU T4 x2. Mỗi GPU xử lý batch 32 và tích lũy 8 bước, tương đương batch hiệu dụng 512. Hai tỷ lệ ít nhãn (1%, 10%) được đánh giá với ba seed; 100% dùng một seed.

Trong tiền huấn luyện, transform và tạo mask được giữ thành hai bước riêng như source Meta:

1. Dataset Kaggle mới đã tạo sẵn bốn crop ngẫu nhiên 224×224 cho mỗi ảnh train (tương ứng `RandomResizedCrop(224, scale=(0.3, 1.0))`). Khi train, notebook chọn một crop từ `aug0.bin`–`aug3.bin`, rồi áp dụng `RandomHorizontalFlip` → `ToTensor` → `Normalize`. Không crop lần hai; Color Jitter, color distortion và Gaussian Blur đều tắt.
2. MaskCollator được truyền trực tiếp vào DataLoader qua collate_fn=collator.

Các thông số nền nằm trong [configs/common.yaml](configs/common.yaml); ba file cấu hình nhánh chỉ rõ mask và thư mục kết quả. Mỗi notebook có cell cấu hình riêng để có thể import và chạy độc lập.

## 2. Đưa notebook lên Kaggle

Tải bốn file .ipynb trong notebooks/ về máy. Trên Kaggle, mở **Code** và tạo notebook mới, sau đó dùng **Upload/Import Notebook** để tải từng file lên. Tạo bốn Kaggle Notebook riêng để ba nhánh có Output và checkpoint tách biệt; notebook thứ tư dùng để tổng hợp.

Không bắt buộc tải toàn bộ thư mục ijepa-project lên Kaggle để chạy notebook. Nếu muốn lưu README, cấu hình YAML và tiện ích dữ liệu cùng một chỗ, nén thư mục thành ZIP, vào **Datasets → New Dataset**, tải ZIP lên dưới dạng Dataset riêng (nên để Private), rồi gắn Dataset đó làm Input. Kaggle hỗ trợ tạo Dataset từ file/thư mục trên máy hoặc từ ZIP. [Tài liệu Kaggle Datasets](https://www.kaggle.com/docs/datasets)

## 3. Gắn ImageNet-100 đã đóng gói 224×224

Gắn dataset mới [trnminhv/imagenet100-224](https://www.kaggle.com/datasets/trnminhv/imagenet100-224):

1. Mở notebook huấn luyện trên Kaggle.
2. Trong **Input**, chọn **Add Input**.
3. Tìm `trnminhv/imagenet100-224` và thêm Dataset.
4. Chạy cell kiểm tra dataset. Notebook sẽ tự tìm thư mục `ijepa224/`; nếu có nhiều bản dataset, đặt `DATASET_ROOT` thành đường dẫn trực tiếp tới `ijepa224` trong cell đó.
5. Xác nhận cấu trúc có dạng:

   ```text
   ijepa224/
   ├── aug0.bin ... aug3.bin
   ├── aug0.off.npy ... aug3.off.npy
   ├── eval_train.bin / eval_train.off.npy
   ├── eval_val.bin / eval_val.off.npy
   └── splits/
       ├── train_all.csv
       ├── dev.csv
       ├── train_1_seed1.csv ... train_1_seed3.csv
       ├── train_10_seed1.csv ... train_10_seed3.csv
       ├── train_100.csv
       ├── val.csv
       └── classes.csv
   ```

`aug*.bin` chứa các crop ngẫu nhiên dùng cho pretraining; `eval_train.bin` và `eval_val.bin` chứa crop đánh giá cố định. CSV lưu `idx` và `label`; `idx` tra vị trí ảnh trong kho nhị phân. Notebook kiểm tra các file, offset, manifest và số lớp trước khi train. Kaggle gắn Dataset vào `/kaggle/input` ở chế độ chỉ đọc. [Tài liệu Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

Để tạo hoặc cập nhật dataset Kaggle của nhóm: vào **Datasets → New Dataset**, tải thư mục `ijepa224` hoặc ZIP chứa thư mục này, giữ nguyên tên và cấu trúc file, đặt quyền truy cập phù hợp rồi bấm **Create**. Quay lại notebook, chọn **Input → Add Input** và gắn dataset vừa tạo. Không đổi tên các `.bin`, `.off.npy` hay CSV split.

## 4. Cấu hình và chạy từng nhánh

Lặp lại các bước sau cho Multi-block, Block và Random:

1. Mở **Settings / Session options**.
2. Chọn **GPU T4 x2**.
3. Bật **Internet** để notebook clone facebookresearch/ijepa.
4. Gắn ImageNet-100 như mục 3.
5. Để nguyên `RUN_MODE = "smoke"` ở cell cấu hình và chạy từ đầu đến cuối. Mỗi notebook chạy 5 bước optimizer với batch 32/GPU, ghi riêng vào `outputs/smoke/<nhánh>/`, và phải có loss hữu hạn cùng checkpoint smoke.
6. Dùng `time_ms` và `mem` trong log để kiểm tra tốc độ/bộ nhớ. Với batch 32 trên 2 GPU, số vòng mỗi epoch là `floor(130000 / (32 × 2)) = 2031`; nhân số vòng này với thời gian trung bình mỗi bước để ước tính một epoch. Notebook in thêm ước tính tổng cho 3 nhánh và so với `GPU_HOURS_AVAILABLE` (đặt theo quota còn lại thực tế). Nếu vượt quota, giảm cùng số epoch cho cả ba nhánh. Đây là ước tính từ 5 bước; nên hiệu chỉnh sau khi đo dài hơn. Sau đó đổi `RUN_MODE = "full"` trong notebook tương ứng và chạy lại.

Mỗi nhánh ghi kết quả riêng dưới /kaggle/working/ijepa-project/outputs/:

```text
outputs/
└── ijepa_imagenet100_<nhánh>/  # multiblock, block hoặc random
    ├── config.json
    ├── checkpoints/
    │   ├── checkpoint_latest.pth
    │   └── encoder_final.pth
    ├── logs/
    │   ├── runtime.log
    │   └── epoch_metrics.csv
    ├── metrics/training_summary.json
    └── plots/pretraining_curves.png
```

checkpoint_latest.pth được cập nhật sau mỗi epoch để resume. encoder_final.pth chỉ xuất hiện khi hoàn tất đủ epoch. Kaggle hiện giới hạn phiên notebook CPU/GPU tối đa 12 giờ; vì vậy một nhánh có thể cần nhiều phiên. [Giới hạn và Output Kaggle](https://www.kaggle.com/docs/notebooks)
Các checkpoint `encoder_ep010.pth`, `encoder_ep020.pth`, ... lưu target encoder theo mỗi 10 epoch để vẽ đường đánh giá theo tiến trình. Checkpoint `checkpoint_latest.pth` dùng để resume; khi tiếp tục, kiểm tra log có thông báo nạp checkpoint và epoch đã hoàn tất.

## 5. Lưu Output và resume

Để giữ file trong /kaggle/working, lưu một **Version** của notebook sau khi đã có checkpoint. Kaggle cho phép dùng Output notebook làm Input của notebook khác.

Khi tiếp tục một nhánh ở phiên mới:

1. Mở lại đúng notebook nhánh đó, gắn `imagenet100-224` và Output phiên trước làm Input.
2. Tìm checkpoint được gắn:

   ```python
   from pathlib import Path
   for p in Path("/kaggle/input").rglob("checkpoint_latest.pth"):
       print(p)
   ```

3. Trong cell cấu hình, đặt `RUN_CONFIG["resume_checkpoint"]` thành đường dẫn checkpoint vừa tìm và giữ `RUN_MODE = "full"`.
4. Chạy notebook lại từ đầu. Giữ nguyên nhánh mask, batch, số GPU và lịch huấn luyện khi resume.

Không dùng checkpoint Multi-block để resume Block hoặc Random. Nếu phiên dừng giữa epoch, notebook tiếp tục từ checkpoint của epoch hoàn tất gần nhất.

## 6. Chạy Linear Probe và so sánh

Sau khi có Output từ cả ba notebook huấn luyện:

1. Mở [04_compare_results.ipynb](notebooks/04_compare_results.ipynb) trên Kaggle.
2. Gắn `imagenet100-224` và Output của cả ba notebook bằng **Input → Add Input**.
3. Chọn GPU (một GPU đủ cho phần đánh giá) và bật Internet để lấy source I-JEPA.
4. Chạy notebook. Nó tự tìm config.json cùng encoder trong các Output. Nếu có nhiều phiên bản cho một nhánh, đặt thư mục đúng trong MANUAL_RUN_DIRS.

Notebook dùng `train_all.csv` để trích đặc trưng từ `eval_train.bin`, chọn learning rate và weight decay trên `dev.csv`, rồi train linear probe bằng các split `train_1_seed*.csv`, `train_10_seed*.csv` và `train_100.csv`. Kết quả Top-1/Top-5 được báo cáo trên `val.csv`/`eval_val.bin`. Với encoder đã train, notebook đọc checkpoint mỗi 10 epoch để tạo đường accuracy theo epoch; encoder khởi tạo ngẫu nhiên là baseline.

Notebook ghi kết quả vào:

```text
/kaggle/working/ijepa-project/outputs/comparison/
├── logs/linear_probe_runs.csv
├── metrics/
│   ├── linear_probe_summary.csv
│   ├── linear_probe_summary.json
│   ├── checkpoint_accuracy.csv
│   └── comparison_summary.json
└── plots/
    ├── linear_probe_top1.png
    ├── linear_probe_top5.png
    ├── checkpoint_accuracy.png
    └── pretraining_loss_comparison.png
```

Ở 1% và 10%, notebook dùng đúng ba split seed có sẵn và báo cáo trung bình cùng độ lệch chuẩn. Mốc 100% dùng `train_100.csv`. Encoder chưa pretrain được thêm làm baseline. Hãy so thứ hạng trong cùng điều kiện; không diễn giải kết quả tuyệt đối như phép so trực tiếp với ImageNet-1K/ViT-B trong bài báo.

## 7. Tiện ích chuẩn bị dữ liệu

Thư mục [dataset/](dataset/) chứa [notebook xử lý dữ liệu](dataset/dataset_process.ipynb)
và các CSV split trong [dataset/splits/](dataset/splits/). Notebook quét các shard
ImageNet-100, tạo các split và đóng gói các ảnh thành dữ liệu nhị phân 224×224.
Dataset đã xử lý và dùng để chạy các notebook Kaggle được lưu tại
[trnminhv/imagenet100-224](https://www.kaggle.com/datasets/trnminhv/imagenet100-224).

## Tài liệu tham khảo

- [Bài báo I-JEPA, arXiv:2301.08243](https://arxiv.org/abs/2301.08243)
- [Mã nguồn I-JEPA chính thức](https://github.com/facebookresearch/ijepa)
- [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)
- [Kaggle Datasets](https://www.kaggle.com/docs/datasets)
