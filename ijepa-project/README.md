# I-JEPA trên ImageNet-100: hướng dẫn chạy Kaggle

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

1. Dataset áp dụng RandomResizedCrop → RandomHorizontalFlip → ToTensor → Normalize. Color Jitter, color distortion và Gaussian Blur đều tắt.
2. MaskCollator được truyền trực tiếp vào DataLoader qua collate_fn=collator.

Các thông số nền nằm trong [configs/common.yaml](configs/common.yaml); ba file cấu hình nhánh chỉ rõ mask và thư mục kết quả. Mỗi notebook có cell cấu hình riêng để có thể import và chạy độc lập.

## 2. Đưa notebook lên Kaggle

Tải bốn file .ipynb trong notebooks/ về máy. Trên Kaggle, mở **Code** và tạo notebook mới, sau đó dùng **Upload/Import Notebook** để tải từng file lên. Tạo bốn Kaggle Notebook riêng để ba nhánh có Output và checkpoint tách biệt; notebook thứ tư dùng để tổng hợp.

Không bắt buộc tải toàn bộ thư mục ijepa-project lên Kaggle để chạy notebook. Nếu muốn lưu README, cấu hình YAML và tiện ích dữ liệu cùng một chỗ, nén thư mục thành ZIP, vào **Datasets → New Dataset**, tải ZIP lên dưới dạng Dataset riêng (nên để Private), rồi gắn Dataset đó làm Input. Kaggle hỗ trợ tạo Dataset từ file/thư mục trên máy hoặc từ ZIP. [Tài liệu Kaggle Datasets](https://www.kaggle.com/docs/datasets)

## 3. Gắn ImageNet-100

Dataset đã có trên Kaggle tại [ambityga/imagenet100](https://www.kaggle.com/datasets/ambityga/imagenet100), vì vậy thông thường không cần tải ảnh lên lần nữa:

1. Mở notebook huấn luyện trên Kaggle.
2. Trong **Input**, chọn **Add Input**.
3. Tìm ambityga/imagenet100 và thêm Dataset.
4. Xác nhận có một thư mục cha chứa các split:

   ```text
   train.X1/
   train.X2/
   train.X3/
   train.X4/
   val.X/
   Labels.json
   ```

Notebook tự tìm thư mục chứa các split ở /kaggle/input. Nếu tìm thấy 0 hoặc nhiều hơn 1 thư mục phù hợp, mở cell **Tìm và kiểm tra ImageNet-100**, đặt DATASET_ROOT thành đường dẫn cha trực tiếp chứa các split rồi chạy lại cell đó. Kaggle gắn Dataset vào Input và cho phép thêm nhiều nguồn bằng Add Input. [Tài liệu Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

Nếu bạn có bản dataset cục bộ chưa có trên Kaggle, vào **Datasets → New Dataset**, tải thư mục hoặc ZIP lên và giữ nguyên cấu trúc split. Sau khi tạo Dataset, quay lại notebook và gắn Dataset mới qua **Input → Add Input**.

## 4. Cấu hình và chạy từng nhánh

Lặp lại các bước sau cho Multi-block, Block và Random:

1. Mở **Settings / Session options**.
2. Chọn **GPU T4 x2**.
3. Bật **Internet** để notebook clone facebookresearch/ijepa.
4. Gắn ImageNet-100 như mục 3.
5. Chạy cell từ đầu đến cuối. Cell kiểm tra dữ liệu phải nhận đúng 100 lớp và thấy cả train lẫn validation.
6. Chạy thử bằng cách đổi epochs từ 120 xuống 1 trong cell cấu hình. Khi đã xác nhận có loss và checkpoint, đặt lại 120 để chạy thực nghiệm.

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

## 5. Lưu Output và resume

Để giữ file trong /kaggle/working, lưu một **Version** của notebook sau khi đã có checkpoint. Kaggle cho phép dùng Output notebook làm Input của notebook khác.

Khi tiếp tục một nhánh ở phiên mới:

1. Mở lại đúng notebook nhánh đó, gắn ImageNet-100 và Output phiên trước làm Input.
2. Tìm checkpoint được gắn:

   ```python
   from pathlib import Path
   for p in Path("/kaggle/input").rglob("checkpoint_latest.pth"):
       print(p)
   ```

3. Trong cell cấu hình, đặt RUN_CONFIG["resume_checkpoint"] thành đường dẫn checkpoint vừa tìm.
4. Chạy notebook lại từ đầu. Giữ nguyên nhánh mask, batch, số GPU và lịch huấn luyện khi resume.

Không dùng checkpoint Multi-block để resume Block hoặc Random. Nếu phiên dừng giữa epoch, notebook tiếp tục từ checkpoint của epoch hoàn tất gần nhất.

## 6. Chạy Linear Probe và so sánh

Sau khi có Output từ cả ba notebook huấn luyện:

1. Mở [04_compare_results.ipynb](notebooks/04_compare_results.ipynb) trên Kaggle.
2. Gắn ImageNet-100 và Output của cả ba notebook bằng **Input → Add Input**.
3. Chọn GPU (một GPU đủ cho phần đánh giá) và bật Internet để lấy source I-JEPA.
4. Chạy notebook. Nó tự tìm config.json cùng encoder trong các Output. Nếu có nhiều phiên bản cho một nhánh, đặt thư mục đúng trong MANUAL_RUN_DIRS.

Notebook đánh giá Top-1/Top-5 trên validation và ghi kết quả vào:

```text
/kaggle/working/ijepa-project/outputs/comparison/
├── logs/linear_probe_runs.csv
├── metrics/
│   ├── linear_probe_summary.csv
│   ├── linear_probe_summary.json
│   └── comparison_summary.json
└── plots/
    ├── linear_probe_top1.png
    ├── linear_probe_top5.png
    └── pretraining_loss_comparison.png
```

Ở 1% và 10%, notebook lấy mẫu phân tầng theo lớp với ba seed và báo cáo trung bình cùng độ lệch chuẩn. Mốc 100% dùng toàn bộ nhãn train. Encoder chưa pretrain được thêm làm baseline. Hãy so thứ hạng trong cùng điều kiện; không diễn giải kết quả tuyệt đối như phép so trực tiếp với ImageNet-1K/ViT-B trong bài báo.

## 7. Tiện ích chuẩn bị dữ liệu

[data/prepare_data.py](data/prepare_data.py) là tiện ích tùy chọn để lập danh sách CSV cho train/validation và các mức nhãn. Notebook hiện tự lập chỉ mục ảnh và tự lấy mẫu nhãn bên trong, nên không cần chạy tiện ích này để train hoặc linear probe.

## Tài liệu tham khảo

- [Bài báo I-JEPA, arXiv:2301.08243](https://arxiv.org/abs/2301.08243)
- [Mã nguồn I-JEPA chính thức](https://github.com/facebookresearch/ijepa)
- [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)
- [Kaggle Datasets](https://www.kaggle.com/docs/datasets)
