# PGRIN Face Inpainting

Đồ án phục hồi vùng khuôn mặt bị che khuất bằng PGRINet, kết hợp Transformer, mô hình sinh xác suất và GAN. Dự án thực hiện bốn thí nghiệm ablation để khảo sát ảnh hưởng của Hole Loss và giai đoạn Fine đối với chất lượng phục hồi và độ đa dạng của ảnh sinh.

**Kết quả nổi bật:** Coarse + Hole Loss (E2) đạt PSNR 26.711 dB, Hole PSNR 19.380 dB và SSIM 0.9149 trên tập validation. Fine stage ở cấu hình 5.000 bước hiện chưa mang lại cải thiện so với coarse tương ứng.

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

35 nhóm ảnh trùng byte thuộc cùng một split, không có tên ảnh giao nhau giữa các tập. Identity leakage chưa được kiểm chứng do thiếu ánh xạ đầy đủ từ tên ảnh sang danh tính; kết quả dưới đây được đánh giá với giả định không có identity leakage. Dataset hiện có một loại mask. Danh sách split và báo cáo audit được cung cấp trong [`splits/`](splits/). Ảnh và mask gốc cần được tải theo điều kiện sử dụng của nguồn dữ liệu.

Các thí nghiệm chạy trên Kaggle GPU Tesla T4, batch size 1, seed 42, learning rate coarse `1e-4` và fine `5e-5`. Mỗi phiên đánh giá sử dụng cùng 100 ảnh validation với 5 lần lấy mẫu cho mỗi ảnh. Kết quả là metrics validation sơ bộ; tập test 3.713 ảnh được dành cho đánh giá cuối cùng.

## 4. Bốn thực nghiệm

| ID | Cấu hình | Coarse steps | Fine steps | Hole Loss | Nội dung thay đổi |
|---|---|---:|---:|---:|---|
| [E1](results/E1/) | Coarse baseline | 10.000 | 0 | 0 | Thiết lập baseline trên pipeline đã sửa lỗi. |
| [E2](results/E2/) | Coarse + Hole Loss | 10.000 | 0 | 1 | So với E1, thêm L1 chuẩn hóa riêng vùng che để tăng trọng số phục hồi. |
| [E3](results/E3/) | E1 + Fine | 10.000 | 5.000 | 0 | Đóng băng E1, bổ sung Fine tất định có điều kiện theo coarse. So sánh Fine với chính coarse E1. |
| [E4](results/E4/) | E2 + Fine + Hole Loss | 10.000 | 5.000 | 1 | So với E3, sử dụng coarse E2 và Hole Loss trong Fine. So sánh Fine với chính coarse E2. |

E1 và E2 có cùng ngân sách huấn luyện coarse; E3 và E4 có thêm cùng 5.000 bước Fine. Khi đối chiếu mô hình coarse và fine, cần tính đến phần ngân sách huấn luyện bổ sung này.

## 5. Kết quả định lượng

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

### Kết quả thực nghiệm

| Metric | E1 | E2 | E3 | E4 |
|---|---:|---:|---:|---:|
| PSNR ↑ (dB) | 26.0182 | **26.7110** | 25.5875 | 26.3896 |
| Hole PSNR ↑ (dB) | 18.6872 | **19.3800** | 18.2564 | 19.0586 |
| Hole MAE ↓ | 0.084573 | **0.077788** | 0.094351 | 0.085643 |
| SSIM ↑ | 0.909947 | **0.914916** | 0.905868 | 0.910969 |
| LPIPS ↓ | 0.062303 | **0.060732** | 0.074746 | 0.073667 |
| Pairwise LPIPS (đa dạng) | 0.002998 | 0.002023 | 0.002491 | 0.001679 |
| Best-of-5 Hole PSNR ↑ (dB) | 18.7403 | **19.4219** | 18.2996 | 19.1013 |

- **E1 → E2:** Hole PSNR tăng 0.693 dB, Hole MAE giảm khoảng 8.0% và LPIPS giảm khoảng 2.5%. Hole Loss cải thiện năm metrics chất lượng đã đo; Pairwise LPIPS giảm khoảng 32.5%.
- **E1 → E3:** Fine giảm Hole PSNR khoảng 0.430 dB theo đánh giá coarse–fine cùng một lần lấy mẫu. Fine chưa đem lại cải thiện ở 5.000 bước.
- **E3 → E4:** Hole PSNR tăng 0.802 dB và Hole MAE giảm khoảng 9.2%. E4 cải thiện năm metrics chất lượng so với E3, nhưng Hole PSNR giảm 0.323 dB khi so sánh Fine với coarse E2 tương ứng.
- **Kết luận:** E2 đạt chất lượng phục hồi tốt nhất trong bốn cấu hình đã thử. Các giá trị Pairwise LPIPS thấp cho thấy đa dạng sinh còn hạn chế; chưa đủ bằng chứng để kết luận posterior collapse. Fine hiện tại có thể làm mất chi tiết tốt từ coarse. Cần đánh giá thêm trên test và nghiên cứu residual refinement.

[Bảng CSV tổng hợp](results/summary.csv) được tính trực tiếp từ dữ liệu đánh giá đã xuất. Mỗi folder E1–E4 gồm `metrics.csv` (500 mẫu của mỗi stage), `diversity.csv`, cấu hình, loss log, log Kaggle và ảnh minh họa. E3/E4 có thêm so sánh theo cặp coarse–fine. FID chưa được tính trong bốn thí nghiệm này.

### Kết quả Fine stage của E3 và E4

Các giá trị Coarse và Fine dưới đây được đo theo cặp trong cùng lần đánh giá, trên 100 ảnh validation với 5 mẫu sinh mỗi ảnh. Mỗi Fine model được huấn luyện 5.000 bước trên checkpoint coarse đã đóng băng.

| Metric | E3 Coarse | E3 Fine | E3 Δ Fine − Coarse | E4 Coarse | E4 Fine | E4 Δ Fine − Coarse |
|---|---:|---:|---:|---:|---:|---:|
| PSNR ↑ (dB) | 26.017704 | 25.587480 | -0.430224 | 26.712285 | 26.389649 | -0.322636 |
| Hole PSNR ↑ (dB) | 18.686659 | 18.256435 | -0.430224 | 19.381240 | 19.058604 | -0.322636 |
| Hole MAE ↓ | 0.084569 | 0.094351 | +0.009783 | 0.077785 | 0.085643 | +0.007857 |
| SSIM ↑ | 0.909977 | 0.905868 | -0.004110 | 0.914950 | 0.910969 | -0.003981 |
| LPIPS ↓ | 0.062326 | 0.074746 | +0.012419 | 0.060742 | 0.073667 | +0.012925 |
| Pairwise LPIPS (đa dạng) | 0.003022 | 0.002491 | -0.000531 | 0.002047 | 0.001679 | -0.000368 |
| Best-of-5 Hole PSNR ↑ (dB) | 18.735696 | 18.299628 | -0.436068 | 19.429823 | 19.101319 | -0.328504 |

**E3:** Fine làm Hole MAE tăng khoảng 11.6% và LPIPS tăng khoảng 19.9% so với coarse E1 tương ứng. Thực nghiệm này cho thấy Fine khởi tạo mới chưa cải thiện chất lượng ở 5.000 bước. [CSV so sánh coarse–fine E3](results/E3/comparison_coarse_fine.csv) · [Metrics từng mẫu](results/E3/evaluation/metrics.csv) · [Diversity](results/E3/evaluation/diversity.csv).

**E4:** Hole Loss giúp E4 có Hole PSNR cao hơn E3 khoảng 0.802 dB và Hole MAE thấp hơn khoảng 9.2%. Tuy nhiên, khi so sánh Fine với coarse E2 trong cùng thực nghiệm, Hole MAE tăng khoảng 10.1% và LPIPS tăng khoảng 21.3%. E4 vẫn chưa vượt qua chất lượng coarse E2. [CSV so sánh coarse–fine E4](results/E4/comparison_coarse_fine.csv) · [Metrics từng mẫu](results/E4/evaluation/metrics.csv) · [Diversity](results/E4/evaluation/diversity.csv).

[Bảng so sánh E1–E4 xuất từ notebook E4](results/E4/comparison_e1_e2_e3_e4.csv).

### Minh họa định tính

| E1 — Coarse baseline | E2 — Coarse + Hole Loss |
|---|---|
| ![E1 preview](results/E1/preview.png) | ![E2 preview](results/E2/preview.png) |

| E3 — E1 + Fine | E4 — E2 + Fine + Hole Loss |
|---|---|
| ![E3 preview](results/E3/preview.png) | ![E4 preview](results/E4/preview.png) |

### Dataset V2 — Bốn loại che khuất

V2 giữ nguyên split ảnh gốc của V1 và áp dụng bốn loại mask cho mỗi ảnh gồm kính, mũ, khẩu trang và bất quy tắc. Tổng cộng có 148.532 cặp, chia thành 118.828 train, 14.852 validation và 14.852 test. Các giá trị dưới đây là trung bình có trọng số bằng nhau giữa bốn loại mask trên validation, với 100 ảnh mỗi loại và 5 mẫu sinh mỗi cặp.

| Thực nghiệm | Cấu hình V2 | Coarse steps | Fine steps |
|---|---|---:|---:|
| [E1](results/V2/E1/) | Coarse baseline | 10.000 | 0 |
| [E2](results/V2/E2/) | Coarse + Hole Loss | 10.000 | 0 |
| [E3](results/V2/E3/) | Coarse E1 đóng băng + Fine | 10.000 | 5.000 |
| [E4](results/V2/E4/) | Coarse E2 đóng băng + Fine có Hole Loss | 10.000 | 5.000 |

| Metric | V2 E1 | V2 E2 | V2 E3 | V2 E4 |
|---|---:|---:|---:|---:|
| PSNR ↑ (dB) | 20.4926 | **20.8563** | 20.0744 | 20.2848 |
| Hole PSNR ↑ (dB) | 16.0087 | **16.3724** | 15.5905 | 15.8009 |
| Hole MAE ↓ | 0.121390 | **0.115965** | 0.129518 | 0.125631 |
| SSIM ↑ | 0.787784 | **0.789659** | 0.783065 | 0.783336 |
| LPIPS ↓ | **0.173557** | 0.175897 | 0.181720 | 0.185053 |
| Pairwise LPIPS (đa dạng) | 0.020782 | 0.022535 | 0.017844 | 0.019732 |
| Best-of-5 Hole PSNR ↑ (dB) | 16.0771 | **16.4400** | 15.6567 | 15.8671 |

E2 tăng Hole PSNR trung bình 0.364 dB so với E1 và cải thiện chỉ số này ở cả bốn loại mask. E1 có LPIPS toàn ảnh thấp nhất. Trong đánh giá theo cặp, Fine sau 5.000 bước làm giảm Hole PSNR ở cả bốn loại mask, với mức giảm trung bình 0.419 dB ở E3 và 0.565 dB ở E4. Kết quả này áp dụng cho cấu hình Fine đã thử trên validation.

[CSV tổng hợp V2](results/V2/summary.csv) · [Audit dữ liệu](results/V2/audit/multimask_audit.json) · [Checkpoint V2 và SHA-256](checkpoints/V2/manifest.json) · [Notebook Kaggle V2](kaggle_run/dataset_v2/). Khôi phục E3 bằng Coarse E1 và Fine E3, khôi phục E4 bằng Coarse E2 và Fine E4 trong `checkpoints/V2/`.

#### Minh họa định tính theo loại mask

Hình dưới trình bày một ví dụ phục hồi trên validation cho mỗi loại mask, theo thứ tự ảnh gốc, ảnh bị che và ảnh phục hồi. Dùng checkpoint V2 E2 vì E2 đạt Hole PSNR trung bình cao nhất trong bốn thực nghiệm.

![Bốn ví dụ phục hồi V2 E2 cho kính, mũ, khẩu trang và mask bất quy tắc](results/V2/qualitative/best_examples.png)

Với mỗi loại mask, lấy ba ảnh khác nhau có Hole PSNR tốt nhất trong log Kaggle E2. Chạy lại mỗi ảnh với năm mẫu sinh trên CPU (seed 42), rồi chọn mẫu có Hole PSNR cao nhất trong 15 kết quả. Việc chọn mẫu dùng ảnh gốc để tính điểm, nên các ví dụ minh họa này chỉ phản ánh những ca được chọn trên validation. Điểm trên hình được tính từ ảnh sinh lại.

[Điểm và ID ảnh đã chọn](results/V2/qualitative/selected_examples.csv) · [Mã tái tạo hình](render_v2_examples.py)

#### Dataset V2 với batch size 2

Giữ nguyên các tập train, validation và test. Coarse chạy 10.000 bước, Fine chạy 5.000 bước, tương ứng 20.000 và 10.000 lượt cặp ảnh–mask. Mỗi lớp được đánh giá trên 100 ảnh validation với 5 mẫu sinh mỗi ảnh. Bảng dùng đầu ra Coarse cho E1 và E2, đầu ra Fine cho E3 và E4.

| Thực nghiệm | PSNR ↑ (dB) | Hole PSNR ↑ (dB) | Hole MAE ↓ | SSIM ↑ | LPIPS ↓ | Pairwise LPIPS | Best-of-5 Hole PSNR ↑ (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [E1](results/V2/batch2/E1/) | 21.0537 | 16.5698 | 0.113076 | **0.801339** | 0.157208 | 0.011495 | 16.6153 |
| [E2](results/V2/batch2/E2/) | **21.3551** | **16.8712** | **0.108376** | 0.801140 | **0.154891** | 0.013126 | **16.9151** |
| [E3](results/V2/batch2/E3/) | 20.5755 | 16.0917 | 0.120350 | 0.792142 | 0.165091 | 0.011649 | 16.1413 |
| [E4](results/V2/batch2/E4/) | 20.9815 | 16.4976 | 0.114472 | 0.795547 | 0.162237 | 0.012606 | 16.5443 |

| Hole PSNR (dB) | Kính | Mũ | Khẩu trang | Bất quy tắc | Trung bình batch 1 | Trung bình batch 2 | Chênh lệch |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 18.726 | 15.076 | 14.281 | 18.196 | 16.009 | 16.570 | +0.561 |
| E2 | 18.989 | 15.445 | 14.651 | 18.400 | 16.372 | 16.871 | +0.499 |
| E3 | 17.990 | 14.949 | 13.939 | 17.489 | 15.591 | 16.092 | +0.501 |
| E4 | 18.484 | 15.362 | 14.250 | 17.894 | 15.801 | 16.498 | +0.697 |

E2 đạt Hole PSNR cao nhất ở cả bốn lớp. Riêng lớp kính, E2 tăng từ 17.903 lên 18.989 dB. Khi giữ số bước cố định, batch 2 xử lý gấp đôi số mẫu, nên mức tăng phản ánh cả hai thay đổi. So với Coarse trong cùng lần đánh giá, Fine làm giảm Hole PSNR trung bình 0.479 dB ở E3 và 0.373 dB ở E4.

[CSV tổng hợp](results/V2/batch2/summary.csv) · [Checkpoint và SHA-256](checkpoints/V2/batch2/manifest.json) · [Notebook Kaggle](kaggle_run/dataset_v2/batch2/)

#### Minh họa V2 E2 batch 2

Mỗi hàng gồm ảnh gốc, ảnh bị che và kết quả phục hồi. Dùng cùng cách chọn mẫu như V2 batch 1 ở trên. Điểm trên hình là Hole PSNR của mẫu tốt nhất trong 15 kết quả sinh lại trên CPU cho mỗi loại mask.

![V2 E2 batch 2 trên bốn loại mask](results/V2/batch2/qualitative/best_examples.png)

[ID và điểm mẫu đã chọn](results/V2/batch2/qualitative/selected_examples.csv) · [Mã tái tạo với tùy chọn --batch2](render_v2_examples.py)

Ảnh xem trước từ Kaggle cho từng thực nghiệm có tại [E1](results/V2/batch2/E1/preview.png), [E2](results/V2/batch2/E2/preview.png), [E3](results/V2/batch2/E3/preview.png) và [E4](results/V2/batch2/E4/preview.png).

## 6. Checkpoint và demo

Các final checkpoint được lưu theo thực nghiệm. Mỗi bộ gồm Encoder, Generator và Discriminator tại `latest_net_E.pth`, `latest_net_G.pth`, `latest_net_D.pth`. [Manifest SHA-256](checkpoints/manifest.json) ghi kích thước và hash để xác minh trọng số.

| Thực nghiệm | Coarse checkpoint | Fine checkpoint |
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

