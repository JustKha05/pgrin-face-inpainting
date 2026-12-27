# PGRIN Face Inpainting

Đồ án phục hồi vùng khuôn mặt bị che khuất bằng PGRINet, kết hợp Transformer, mô hình sinh xác suất và GAN. Dự án đánh giá **4 cấu hình (E1–E4) trên 3 thiết lập, tổng cộng 12 lần chạy** để khảo sát ảnh hưởng của Hole Loss và giai đoạn Fine đối với chất lượng phục hồi và độ đa dạng của ảnh sinh.

**Kết quả trên test V2 batch 2.** E2 đạt Hole PSNR trung bình cao nhất (**16.631 dB**) và Hole MAE thấp nhất (**0.11106**) trong bốn cấu hình. [Xem bảng kết quả](#5-kết-quả-thực-nghiệm)

## 1. Mô hình

```mermaid
flowchart LR
    A[Ảnh bị che và mask] --> B[Transformer Encoder]
    B --> C[Phân phối latent]
    C --> D[Coarse Generator]
    D --> E[Ảnh coarse]
    E --> F[Fine Encoder và Generator]
    F --> G[Ảnh fine]
```

Encoder dự đoán phân phối latent để có thể sinh nhiều kết quả từ cùng một ảnh bị che. Generator sử dụng skip connections đa tỉ lệ, còn PatchGAN Discriminator đánh giá tính chân thực. Vùng quan sát được giữ lại trong ảnh ghép đầu ra. Ở các thử nghiệm Fine, coarse đã huấn luyện được đóng băng, Fine model khởi tạo mới và sử dụng trung bình latent có điều kiện trên từng đầu ra coarse.

## 2. Cải tiến so với repo gốc

- Tiền xử lý mask nhị phân 0/1 và 0/255, nội suy nearest-neighbor, crop và flip đồng bộ ảnh/mask.
- Kiểm tra dataset, SHA-256, chia train/validation/test và giữ ảnh trùng byte trong cùng một tập.
- Sửa inference của coarse và fine, chuẩn hóa đầu vào VGG19, chỉ bổ sung nhiễu Encoder trong lúc train.
- Bổ sung Hole Loss tùy chọn, seed, giới hạn số bước huấn luyện, quản lý checkpoint riêng giữa coarse và fine.
- Đánh giá PSNR, SSIM, LPIPS, Hole PSNR, Hole MAE, Pairwise LPIPS và Best-of-K Hole PSNR.

Hole Loss tập trung vào sai số pixel của vùng bị che. Với mask vùng che $H$, ảnh gốc $I$ và kết quả sinh $\hat I$:

$$
L_{\mathrm{hole}} = \frac{\sum H\odot |I-\hat I|}{\max(\sum H,1)}
$$

Trong E2 và E4, trọng số `lambda_hole=1`. Loss này được kết hợp với L1 toàn ảnh, KL, perceptual, style và adversarial loss. Ý tưởng loss trên vùng che có cơ sở từ [Liu et al., ECCV 2018, mục 3.3](https://openaccess.thecvf.com/content_ECCV_2018/papers/Guilin_Liu_Image_Inpainting_for_ECCV_2018_paper.pdf#page=6).

## 3. Dữ liệu và thiết lập

Sử dụng dữ liệu chính thức của [PGRINet](https://github.com/sys706/PGRINet), gồm ảnh gốc và mask kính. Toàn bộ 37.133 cặp đã được giải mã và kiểm tra hợp lệ. Kích thước ban đầu là 300 × 300, huấn luyện ở 256 × 256.

| Tập dữ liệu | Số ảnh |
|---|---:|
| Train | 29.707 |
| Validation | 3.713 |
| Test | 3.713 |

35 nhóm ảnh trùng byte thuộc cùng một split, không có tên ảnh giao nhau giữa các tập. Identity leakage chưa được kiểm chứng do thiếu ánh xạ đầy đủ từ tên ảnh sang danh tính; kết quả dưới đây được đánh giá với giả định không có identity leakage. V1 chỉ dùng mask kính. Danh sách split và báo cáo audit được cung cấp trong [`splits/`](splits/). Ảnh và mask gốc cần được tải theo điều kiện sử dụng của nguồn dữ liệu.

Các thí nghiệm chạy trên Kaggle GPU Tesla T4, seed 42, learning rate coarse `1e-4` và fine `5e-5`. Validation dùng 100 ảnh để so sánh cấu hình. Bảng kết quả bên dưới dùng toàn bộ 3.713 ảnh test của V2 batch 2.

## 4. Bốn cấu hình và ba thiết lập

Mỗi cấu hình E1–E4 được chạy một lần trong từng thiết lập. **4 × 3 = 12 lần chạy.** E3 và E4 dùng lại checkpoint Coarse của E1 và E2 tương ứng trong cùng thiết lập.

- **V1 · batch 1** dùng mask kính, 37.133 cặp ảnh–mask.
- **V2 · batch 1** dùng kính, mũ, khẩu trang và mask bất quy tắc trên cùng ảnh gốc và cùng cách chia tập như V1. Tổng cộng 148.532 cặp, gồm 118.828 train, 14.852 validation và 14.852 test.
- **V2 · batch 2** dùng cùng dữ liệu và số bước như V2 batch 1, với số lượt mẫu gấp đôi.

[Kiểm tra dữ liệu V2](results/V2/audit/multimask_audit.json) · [Notebook V2 batch 1](kaggle_run/dataset_v2/) · [Notebook V2 batch 2](kaggle_run/dataset_v2/batch2/)

| ID | Cấu hình | Coarse steps | Fine steps | Hole Loss | Nội dung thay đổi |
|---|---|---:|---:|---:|---|
| E1 | Coarse baseline | 10.000 | 0 | 0 | Thiết lập baseline trên pipeline đã sửa lỗi. |
| E2 | Coarse + Hole Loss | 10.000 | 0 | 1 | So với E1, thêm L1 chuẩn hóa riêng vùng che để tăng trọng số phục hồi. |
| E3 | E1 + Fine | 10.000 | 5.000 | 0 | Đóng băng E1, bổ sung Fine tất định có điều kiện theo coarse. So sánh Fine với chính coarse E1. |
| E4 | E2 + Fine + Hole Loss | 10.000 | 5.000 | 1 | So với E3, sử dụng coarse E2 và Hole Loss trong Fine. So sánh Fine với chính coarse E2. |

E1 và E2 có cùng ngân sách huấn luyện coarse; E3 và E4 có thêm cùng 5.000 bước Fine. Khi đối chiếu mô hình coarse và fine, cần tính đến phần ngân sách huấn luyện bổ sung này.

## 5. Kết quả thực nghiệm

### Kết quả test V2 · batch 2

Cả bốn cấu hình được đánh giá trên **3.713 ảnh gốc × 4 loại mask = 14.852 cặp**, với 5 mẫu mỗi cặp. E1 và E2 dùng đầu ra Coarse, E3 và E4 dùng đầu ra Fine. Điểm tổng hợp là trung bình đều bốn loại mask. E4 được ghép từ hai phiên đánh giá (8.219 và 6.633 cặp), với chuỗi số ngẫu nhiên khởi tạo lại ở phiên thứ hai.

| ID | PSNR ↑ (dB) | Hole PSNR ↑ (dB) | Hole MAE ↓ | SSIM ↑ | LPIPS ↓ | Pairwise LPIPS | Best-of-5 Hole PSNR ↑ (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [E1](results/V2/batch2/test/E1/) | 20.767 | 16.332 | 0.11619 | **0.80109** | 0.15467 | 0.01137 | 16.378 |
| [E2](results/V2/batch2/test/E2/) | **21.066** | **16.631** | **0.11106** | 0.80101 | **0.15229** | 0.01287 | **16.674** |
| [E3](results/V2/batch2/test/E3/) | 20.442 | 16.007 | 0.12132 | 0.79343 | 0.16064 | 0.01152 | 16.056 |
| [E4](results/V2/batch2/test/E4/) | 20.839 | 16.404 | 0.11466 | 0.79690 | 0.15761 | 0.01237 | 16.450 |

| Hole PSNR (dB) | Kính | Mũ | Khẩu trang | Bất quy tắc | Trung bình |
|---|---:|---:|---:|---:|---:|
| E1 | 18.747 | 14.606 | 13.924 | 18.053 | 16.332 |
| E2 | 18.956 | 15.083 | 14.279 | 18.208 | 16.631 |
| E3 | 18.037 | 14.694 | 13.805 | 17.495 | 16.007 |
| E4 | 18.461 | 15.222 | 14.114 | 17.819 | 16.404 |

**E2** đạt Hole PSNR trung bình cao nhất trên test, hơn E1 **0,299 dB**. E4 dẫn đầu ở lớp mũ. Khi so sánh trên cùng mẫu đầu vào, Fine làm giảm Hole PSNR trung bình **0,325 dB** ở E3 và **0,227 dB** ở E4.

[CSV test tổng hợp](results/V2/batch2/test/summary.csv) · [CSV theo loại mask](results/V2/batch2/test/summary_by_mask.csv) · [Notebook test V2 batch 1](kaggle_run/dataset_v2/pgrin_v2_e1_e4_test_bs1.ipynb)

### Minh họa trên tập test V2 · E2 batch 2

Mỗi hàng trình bày ảnh gốc, ảnh bị che và ảnh phục hồi. Với mỗi loại mask, lấy ba ảnh test khác nhau có Hole PSNR cao nhất trong CSV Kaggle, sinh lại năm mẫu mỗi ảnh trên CPU với seed 42 rồi chọn mẫu đạt điểm cao nhất trong 15 kết quả. Điểm trên hình là điểm của mẫu sinh lại. Bảng trên tính trung bình trên toàn bộ tập test.

![E2 batch 2 trên bốn loại mask của tập test](results/V2/batch2/test/qualitative/best_examples.png)

[ID ảnh và điểm từng mẫu được chọn](results/V2/batch2/test/qualitative/selected_examples.csv) · [Mã tạo hình với --batch2 --test](render_v2_examples.py)

### Ý nghĩa các chỉ số đánh giá

| Chỉ số | Phạm vi | Ý nghĩa và cách đọc |
|---|---|---|
| **PSNR** (Peak Signal-to-Noise Ratio) ↑ | Toàn ảnh | Độ chính xác theo pixel, tính từ sai số bình phương trung bình (MSE). Đơn vị dB, càng cao thì ảnh phục hồi càng gần ảnh gốc về giá trị pixel. |
| **Hole PSNR** ↑ | Vùng bị che | PSNR chỉ tính trên các pixel thuộc mask. Giúp đo trực tiếp chất lượng phục hồi phần khuôn mặt bị mất. |
| **Hole MAE** (Mean Absolute Error) ↓ | Vùng bị che | Sai số tuyệt đối trung bình giữa ảnh phục hồi và ảnh gốc tại vùng che, với pixel chuẩn hóa về [0,1]. Càng thấp càng chính xác. |
| **SSIM** (Structural Similarity Index) ↑ | Toàn ảnh | Đo mức tương đồng về cấu trúc, độ sáng và độ tương phản. Giá trị gần 1 thể hiện mức tương đồng cao. |
| **LPIPS** (Learned Perceptual Image Patch Similarity) ↓ | Toàn ảnh | Khoảng cách cảm nhận giữa ảnh phục hồi và ảnh gốc trong không gian đặc trưng của mạng đã học. Sử dụng backbone AlexNet, giá trị thấp hơn thể hiện ảnh gần ground truth hơn về cảm nhận thị giác. |
| **Pairwise LPIPS** | Các mẫu sinh từ cùng đầu vào | Trung bình LPIPS giữa các cặp kết quả sinh từ những latent khác nhau. Giá trị cao hơn thể hiện sự khác biệt giữa các mẫu lớn hơn; cần đọc cùng metrics chất lượng để đánh giá khả năng sinh đa nghiệm. |
| **Best-of-5 Hole PSNR** ↑ | Vùng bị che | Chọn Hole PSNR cao nhất trong 5 kết quả của mỗi ảnh rồi lấy trung bình trên toàn bộ ảnh đánh giá. Thể hiện khả năng đạt một nghiệm gần ground truth khi sinh nhiều lần. |
| **Mask coverage** | Vùng bị che | Tỷ lệ pixel bị che trên toàn ảnh, lưu trong cột `coverage` của `metrics.csv`. Dùng để phân tích hiệu quả theo mức độ che. |

PSNR và Hole PSNR báo cáo trung bình theo từng ảnh và từng mẫu sinh, với `MAX=1` sau khi chuẩn hóa pixel. Hole MAE sử dụng số pixel vùng che làm mẫu số. Vì mô hình ghép lại vùng quan sát từ ảnh gốc, metrics toàn ảnh có thể đánh giá cao chất lượng tổng thể dù vùng cần phục hồi còn sai lệch. Hole PSNR và Hole MAE cung cấp đánh giá trực tiếp hơn về vùng cần phục hồi. Với 5 mẫu/ảnh, Pairwise LPIPS được tính từ 10 cặp mẫu khác nhau.

Tham khảo phương pháp [SSIM – Wang et al., 2004](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf) và [LPIPS – Zhang et al., CVPR 2018](https://arxiv.org/abs/1801.03924). Cách tính cụ thể của thực nghiệm E1–E4 nằm trong [`evaluate.py`](evaluate.py).

### Đối chiếu với PGRINet gốc

| Chỉ số | Bằng chứng từ mã nguồn công khai của PGRINet |
|---|---|
| PSNR | Có trong [`util/evaluation.py`](https://github.com/sys706/PGRINet/blob/main/util/evaluation.py), cùng L1/MAE toàn ảnh và Total Variation (TV). |
| SSIM, LPIPS | Được triển khai bổ sung trong pipeline đánh giá của nhóm. Chưa xác minh chúng được báo cáo trong bài báo PGRINet gốc. |
| Hole PSNR, Hole MAE, Pairwise LPIPS, Best-of-5 Hole PSNR | Được bổ sung trong pipeline đánh giá của nhóm để phân tích vùng che và sự đa dạng của mẫu sinh. |
| FID, Inception Score (IS) | Repo gốc có các script tương ứng trong [`evaluations/`](https://github.com/sys706/PGRINet/tree/main/evaluations). FID đo khoảng cách phân phối đặc trưng ảnh thật và ảnh sinh (thấp hơn tốt hơn), IS đánh giá phân phối dự đoán của mô hình phân loại. Hai chỉ số này chưa được tính trong E1–E4. |

Phần tóm tắt công khai của [bài báo PGRINet, Shi et al. (2026)](https://doi.org/10.1016/j.patcog.2026.113670) xác nhận mục tiêu đánh giá chất lượng phục hồi và tính đa dạng. Toàn văn và các bảng thực nghiệm chưa truy cập được để xác minh danh sách metrics chính xác của tác giả. Do đó, bảng trên phân biệt những chỉ số xác nhận từ code gốc và những chỉ số bổ sung đã kiểm chứng trong phiên bản của nhóm.

## 6. Checkpoint và demo

Các checkpoint cuối được lưu theo thực nghiệm. Mỗi bộ gồm Encoder, Generator và Discriminator tại `latest_net_E.pth`, `latest_net_G.pth`, `latest_net_D.pth`. [Manifest SHA-256](checkpoints/manifest.json) ghi kích thước và hash để xác minh trọng số.

Bảng dưới dùng đường dẫn V1. Với V2, thay `checkpoints/` bằng `checkpoints/V2/` cho batch 1 hoặc `checkpoints/V2/batch2/` cho batch 2. [SHA-256 V2 batch 1](checkpoints/V2/manifest.json) · [SHA-256 V2 batch 2](checkpoints/V2/batch2/manifest.json)

| Cấu hình | Coarse checkpoint | Fine checkpoint |
|---|---|---|
| E1 | `checkpoints/E1/baseline/` | — |
| E2 | `checkpoints/E2/baseline/` | — |
| E3 | `checkpoints/E1/baseline/` | `checkpoints/E3/refine/` |
| E4 | `checkpoints/E2/baseline/` | `checkpoints/E4/refine/` |

Checkpoint được quản lý bằng Git LFS. Sau khi clone, chạy `git lfs pull` để tải trọng số thực. Các checkpoint trung gian vẫn có thể truy xuất từ bản lưu output của Kaggle.

### Cài đặt và chuẩn bị dữ liệu

Sử dụng Python và PyTorch/torchvision tương thích với GPU của môi trường. `requirements.txt` chứa các phiên bản từ dự án gốc; notebook Kaggle đã chạy thành công trên môi trường PyTorch có sẵn của Kaggle và cài bổ sung các package cần thiết. Ví dụ môi trường chạy đánh giá hoặc demo:

```bash
pip install torch torchvision
pip install numpy pillow einops dominate imageio opencv-python tqdm lpips scikit-image matplotlib pandas gdown
```

Tải ảnh và mask kính từ [README gốc PGRINet](https://github.com/sys706/PGRINet#datasets), giải nén vào `datasets/images/` và `datasets/mask_eyeglasses/`. Tên file ảnh và mask cần khớp; mask sử dụng 1 (hoặc 255) cho vùng che. Có thể tạo danh sách ba ảnh mẫu từ tập test:

```bash
python -c "import numpy as np; np.save('demo_names.npy', np.load('splits/test_names.npy', allow_pickle=False)[:3])"
```

Chạy demo E2 từ thư mục gốc của repo:

```bash
python test_coarse.py --img_file datasets/images --mask_file datasets/mask_eyeglasses --trainData demo_names.npy --checkpoints_dir checkpoints/E2 --name baseline --gpu_ids 0 --display_id 0 --nThreads 0 --no_shuffle --nsampling 5 --results_dir demo_outputs/E2
```

Chạy demo E4 sử dụng coarse E2 và Fine E4:

```bash
python test_fine.py --img_file datasets/images --mask_file datasets/mask_eyeglasses --trainData demo_names.npy --checkpoints_dir checkpoints/E2 --name baseline --checkpoints_dir_fine checkpoints/E4 --name_fine refine --fine_mean --gpu_ids 0 --display_id 0 --nThreads 0 --no_shuffle --nsampling 5 --results_dir demo_outputs/E4
```

### Notebook Kaggle

- [E1](kaggle_run/pgrin_e1.ipynb), [E2](kaggle_run/pgrin_e2.ipynb), [E3](kaggle_run/pgrin_e3.ipynb), [E4](kaggle_run/pgrin_e4.ipynb).
- E3 cần output E1, E4 cần output E2. Thêm notebook output tương ứng trong Kaggle Add Input.
- `evaluate.py` hỗ trợ đánh giá coarse/fine và xuất CSV, `audit_data.py` kiểm tra dữ liệu và tạo split.

