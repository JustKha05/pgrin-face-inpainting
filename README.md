# PGRIN Face Inpainting

Đồ án phục hồi vùng khuôn mặt bị che khuất bằng PGRINet, kết hợp Transformer, mô hình sinh xác suất và GAN. Dự án đánh giá **4 cấu hình (E1–E4) với 3 batch size, tổng cộng 12 lần huấn luyện** để khảo sát ảnh hưởng của Hole Loss và giai đoạn Fine đối với chất lượng phục hồi và độ đa dạng của ảnh sinh.

**Kết quả trên test batch 4.** E2 đạt Hole PSNR trung bình cao nhất (**17.171 dB**) và Hole MAE thấp nhất (**0.10449**) trong 12 lần chạy. [Xem bảng kết quả](#5-kết-quả-thực-nghiệm)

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

Bộ dữ liệu gồm **37.133 ảnh gốc** và **148.532 cặp ảnh–mask**. Mỗi ảnh có bốn loại che khuất. Ảnh và mask kính, mũ, khẩu trang lấy từ [PGRINet](https://github.com/sys706/PGRINet#datasets). Notebook tạo mask bất quy tắc theo tên ảnh và seed 42 để tái lập cùng một vùng che.

| Tập | Ảnh gốc | Kính | Mũ | Khẩu trang | Bất quy tắc | Tổng cặp |
|---|---|---|---|---|---|---|
| Train | 29.707 | 29.707 | 29.707 | 29.707 | 29.707 | 118.828 |
| Validation | 3.713 | 3.713 | 3.713 | 3.713 | 3.713 | 14.852 |
| Test | 3.713 | 3.713 | 3.713 | 3.713 | 3.713 | 14.852 |

Chia theo ảnh gốc với tỷ lệ xấp xỉ 80/10/10. Bốn mask của mỗi ảnh luôn thuộc cùng một tập. Kiểm tra không phát hiện ID hoặc ảnh trùng pixel xuyên tập, kể cả khi lật ngang. Cả 35 nhóm ảnh trùng byte đều nằm trọn trong một tập. Chưa xác minh sự tách biệt theo danh tính. [Báo cáo kiểm tra và danh sách chia tập](results/V2/audit/)

Ảnh và mask được đổi kích thước từ 300 × 300 xuống 256 × 256. Mask dùng nội suy nearest-neighbor. Khi huấn luyện, ảnh và mask được lật ngang đồng bộ. Khi đánh giá, giữ nguyên hướng ảnh.

## 4. Bốn cấu hình và ba batch size

Mỗi cấu hình E1–E4 được huấn luyện với batch 1, 2 và 4. E3 dùng Coarse E1 và E4 dùng Coarse E2 cùng batch size. Mỗi lần chạy trên Kaggle dùng seed 42, learning rate Coarse `1e-4` và Fine `5e-5`. Cả hai giai đoạn dùng NSGAN với BCELoss. Với cùng số bước, batch 4 xử lý gấp đôi số lượt ảnh–mask so với batch 2 và gấp bốn lần batch 1. Batch 4 dùng một GPU cho Coarse, hai GPU cho Fine và chia test thành hai phần với seed 42 và 43.

| ID | Cấu hình | Coarse steps | Fine steps | Hole Loss | Nội dung thay đổi |
|---|---|---:|---:|---:|---|
| E1 | Coarse baseline | 10.000 | 0 | 0 | Thiết lập baseline trên pipeline đã sửa lỗi. |
| E2 | Coarse + Hole Loss | 10.000 | 0 | 1 | So với E1, thêm L1 chuẩn hóa riêng vùng che để tăng trọng số phục hồi. |
| E3 | E1 + Fine | 10.000 | 5.000 | 0 | Đóng băng E1, bổ sung Fine tất định có điều kiện theo coarse. So sánh Fine với chính coarse E1. |
| E4 | E2 + Fine + Hole Loss | 10.000 | 5.000 | 1 | So với E3, sử dụng coarse E2 và Hole Loss trong Fine. So sánh Fine với chính coarse E2. |

E1 và E2 có cùng ngân sách huấn luyện coarse; E3 và E4 có thêm cùng 5.000 bước Fine. Khi đối chiếu mô hình coarse và fine, cần tính đến phần ngân sách huấn luyện bổ sung này.

## 5. Kết quả thực nghiệm

### Kết quả test · batch 1, 2 và 4

Cả bốn cấu hình được đánh giá trên **3.713 ảnh gốc × 4 loại mask = 14.852 cặp**, với 5 mẫu mỗi cặp. E1 và E2 dùng đầu ra Coarse, E3 và E4 dùng đầu ra Fine. Điểm tổng hợp là trung bình đều bốn loại mask. E4 được ghép từ hai phiên cho mỗi batch (8.356 + 6.496 cặp ở batch 1 và 8.219 + 6.633 cặp ở batch 2). Chuỗi số ngẫu nhiên được khởi tạo lại ở phiên thứ hai.

| Batch | ID | PSNR ↑ (dB) | Hole PSNR ↑ (dB) | Hole MAE ↓ | SSIM ↑ | LPIPS ↓ | Pairwise LPIPS | Best-of-5 Hole PSNR ↑ (dB) |
|---|---|---|---|---|---|---|---|---|
| 1 | E1 | 20.294 | 15.859 | 0.12317 | 0.78763 | **0.17077** | 0.02044 | 15.927 |
| 1 | E2 | **20.719** | **16.284** | **0.11657** | **0.78978** | 0.17293 | 0.02216 | **16.352** |
| 1 | E3 | 20.003 | 15.568 | 0.12966 | 0.78394 | 0.17760 | 0.01755 | 15.635 |
| 1 | [E4](results/V2/test/E4/) | 20.232 | 15.797 | 0.12529 | 0.78474 | 0.18073 | 0.01932 | 15.864 |
| 2 | [E1](results/V2/batch2/test/E1/) | 20.767 | 16.332 | 0.11619 | **0.80109** | 0.15467 | 0.01137 | 16.378 |
| 2 | [E2](results/V2/batch2/test/E2/) | **21.066** | **16.631** | **0.11106** | 0.80101 | **0.15229** | 0.01287 | **16.674** |
| 2 | [E3](results/V2/batch2/test/E3/) | 20.442 | 16.007 | 0.12132 | 0.79343 | 0.16064 | 0.01152 | 16.056 |
| 2 | [E4](results/V2/batch2/test/E4/) | 20.839 | 16.404 | 0.11466 | 0.79690 | 0.15761 | 0.01237 | 16.450 |
| 4 | [E1](results/V2/batch4/test/E1/) | 21.309 | 16.874 | 0.10738 | 0.80632 | **0.13945** | 0.00751 | 16.916 |
| 4 | [E2](results/V2/batch4/test/E2/) | **21.606** | **17.171** | **0.10449** | **0.80788** | 0.13995 | 0.00975 | **17.209** |
| 4 | [E3](results/V2/batch4/test/E3/) | 21.000 | 16.565 | 0.11210 | 0.80218 | 0.14557 | 0.00761 | 16.609 |
| 4 | [E4](results/V2/batch4/test/E4/) | 21.354 | 16.920 | 0.10677 | 0.80588 | 0.14515 | 0.00979 | 16.962 |

| Batch | Hole PSNR (dB) | Kính | Mũ | Khẩu trang | Bất quy tắc | Trung bình |
|---|---|---:|---:|---:|---:|---:|
| 1 | E1 | 17.251 | 14.713 | 14.060 | 17.411 | 15.859 |
| 1 | E2 | 17.905 | 14.990 | 14.329 | 17.914 | 16.284 |
| 1 | E3 | 16.920 | 14.505 | 13.863 | 16.984 | 15.568 |
| 1 | E4 | 17.189 | 14.726 | 14.157 | 17.117 | 15.797 |
| 2 | E1 | 18.747 | 14.606 | 13.924 | 18.053 | 16.332 |
| 2 | E2 | 18.956 | 15.083 | 14.279 | 18.208 | 16.631 |
| 2 | E3 | 18.037 | 14.694 | 13.805 | 17.495 | 16.007 |
| 2 | E4 | 18.461 | 15.222 | 14.114 | 17.819 | 16.404 |
| 4 | E1 | 19.188 | 15.186 | 14.441 | 18.683 | 16.874 |
| 4 | E2 | 19.401 | 15.600 | 14.828 | 18.855 | 17.171 |
| 4 | E3 | 18.609 | 15.192 | 14.352 | 18.109 | 16.565 |
| 4 | E4 | 19.004 | 15.573 | 14.729 | 18.373 | 16.920 |

**E2** dẫn đầu về Hole PSNR ở cả ba batch. Từ batch 1 đến batch 4, E2 tăng từ 16,284 lên 17,171 dB. Khi so sánh trên cùng mẫu ở batch 4, Fine giảm 0,309 dB ở E3 và 0,251 dB ở E4. Batch 4 dùng nhiều lượt mẫu hơn nên mức tăng chưa thể quy riêng cho batch size.

[CSV batch 1](results/V2/test/summary.csv) · [CSV batch 2](results/V2/batch2/test/summary.csv) · [CSV batch 4](results/V2/batch4/test/summary.csv) · [Điểm theo mask batch 4](results/V2/batch4/test/summary_by_mask.csv)

### Minh họa trên tập test · E2 batch 2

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

Tham khảo phương pháp [SSIM – Wang et al., 2004](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf) và [LPIPS – Zhang et al., CVPR 2018](https://arxiv.org/abs/1801.03924). Cách tính cụ thể của thực nghiệm E1–E4 nằm trong mã đánh giá đi kèm [notebook test](kaggle_run/dataset_v2/batch2/pgrin_v2_e1_e4_test_bs2.ipynb).

### Đối chiếu với PGRINet gốc

| Chỉ số | Bằng chứng từ mã nguồn công khai của PGRINet |
|---|---|
| PSNR | Có trong [`util/evaluation.py`](https://github.com/sys706/PGRINet/blob/main/util/evaluation.py), cùng L1/MAE toàn ảnh và Total Variation (TV). |
| SSIM, LPIPS | Được triển khai bổ sung trong pipeline đánh giá của nhóm. Chưa xác minh chúng được báo cáo trong bài báo PGRINet gốc. |
| Hole PSNR, Hole MAE, Pairwise LPIPS, Best-of-5 Hole PSNR | Được bổ sung trong pipeline đánh giá của nhóm để phân tích vùng che và sự đa dạng của mẫu sinh. |
| FID, Inception Score (IS) | Repo gốc có các script tương ứng trong [`evaluations/`](https://github.com/sys706/PGRINet/tree/main/evaluations). FID đo khoảng cách phân phối đặc trưng ảnh thật và ảnh sinh (thấp hơn tốt hơn), IS đánh giá phân phối dự đoán của mô hình phân loại. Hai chỉ số này chưa được tính trong E1–E4. |

Phần tóm tắt công khai của [bài báo PGRINet, Shi et al. (2026)](https://doi.org/10.1016/j.patcog.2026.113670) xác nhận mục tiêu đánh giá chất lượng phục hồi và tính đa dạng. Toàn văn và các bảng thực nghiệm chưa truy cập được để xác minh danh sách metrics chính xác của tác giả. Do đó, bảng trên phân biệt những chỉ số xác nhận từ code gốc và những chỉ số bổ sung đã kiểm chứng trong phiên bản của nhóm.

## 6. Checkpoint và demo

Mỗi bộ trọng số gồm Encoder, Generator và Discriminator. Sau khi clone repo, chạy `git lfs pull` để tải trọng số. Chọn thư mục theo batch size và kiểm tra SHA-256 trong manifest.

- [Batch 1](checkpoints/V2/) · [Manifest](checkpoints/V2/manifest.json)
- [Batch 2](checkpoints/V2/batch2/) · [Manifest](checkpoints/V2/batch2/manifest.json)

- [Batch 4](checkpoints/V2/batch4/) · [Manifest](checkpoints/V2/batch4/manifest.json)

| Cấu hình | Coarse | Fine |
|---|---|---|
| E1 | `E1/baseline/` | — |
| E2 | `E2/baseline/` | — |
| E3 | `E1/baseline/` | `E3/refine/` |
| E4 | `E2/baseline/` | `E4/refine/` |

### Demo trên Kaggle

Import [notebook demo E2 batch 4](kaggle_run/dataset_v2/batch4/pgrin_v2_e2_demo_bs4.ipynb). Thêm trọng số E2 batch 4 và dataset chứa ảnh cùng mask qua **Add Input**. Điền `IMAGE_PATH` và `MASK_PATH` ở cell đầu. Mask trắng đánh dấu vùng cần phục hồi, mask đen đánh dấu vùng giữ lại. Kiểm tra ảnh xem trước rồi chạy các cell còn lại để xuất `restored.png`.

### Notebook Kaggle

Bật GPU và Internet để tải dữ liệu, huấn luyện hoặc đánh giá. Khi chạy E3 hoặc E4, thêm output Coarse tương ứng qua **Add Input → Notebook**.

| Batch | Huấn luyện | Đánh giá test |
|---|---|---|
| 1 | [E1](kaggle_run/dataset_v2/pgrin_v2_e1.ipynb), [E2](kaggle_run/dataset_v2/pgrin_v2_e2.ipynb), [E3](kaggle_run/dataset_v2/pgrin_v2_e3.ipynb), [E4](kaggle_run/dataset_v2/pgrin_v2_e4.ipynb) | [E1–E4](kaggle_run/dataset_v2/pgrin_v2_e1_e4_test_bs1.ipynb) |
| 2 | [E1](kaggle_run/dataset_v2/batch2/pgrin_v2_e1_bs2.ipynb), [E2](kaggle_run/dataset_v2/batch2/pgrin_v2_e2_bs2.ipynb), [E3](kaggle_run/dataset_v2/batch2/pgrin_v2_e3_bs2.ipynb), [E4](kaggle_run/dataset_v2/batch2/pgrin_v2_e4_bs2.ipynb) | [E1–E4](kaggle_run/dataset_v2/batch2/pgrin_v2_e1_e4_test_bs2.ipynb) |
| 4 | [E1](kaggle_run/dataset_v2/batch4/pgrin_v2_e1_bs4_train_test.ipynb), [E2](kaggle_run/dataset_v2/batch4/pgrin_v2_e2_bs4_train_test.ipynb), [E3](kaggle_run/dataset_v2/batch4/pgrin_v2_e3_bs4_train_test_2gpu.ipynb), [E4](kaggle_run/dataset_v2/batch4/pgrin_v2_e4_bs4_train_test_2gpu.ipynb) | Tích hợp trong từng notebook. E4 cần output E2 và E3 để ghép bảng. |
