# Nhật ký thay đổi PGRIN

- Ngày cập nhật: 23/12/2026.
- Repo đối chiếu: [hai663/PGRIN](https://github.com/hai663/PGRIN), commit `44541fe` (`Update README.md`).
- Nguồn dữ liệu: [PGRINet chính thức](https://github.com/sys706/PGRINet).
- Mã nguồn làm việc: `XLAVUD/PGRIN`.

## 1. Dữ liệu và tiền xử lý

| File | Trước khi sửa | Sau khi sửa | Mục đích |
|---|---|---|---|
| `dataloader/data_loader.py` | Đọc ảnh và mask độc lập. Resize mask bằng phép nội suy mặc định. Cờ `no_flip` kích hoạt lật ảnh. | Chuẩn hóa mask mã hóa 0/1 hoặc 0/255 thành mask nhị phân, dùng nearest-neighbor, crop và lật đồng bộ ảnh với mask. Dùng đúng nghĩa cờ `no_flip`, bỏ phép xoay độc lập và kiểm tra ảnh bị cắt cụt. | Giữ vị trí vùng che chính xác sau tiền xử lý. |
| `audit_data.py` (mới) | Chưa có công cụ kiểm tra toàn bộ cặp dữ liệu và chia tập. | Đối chiếu tên ảnh/mask, kiểm tra giải mã, tỉ lệ kích thước, độ phủ mask, hash SHA-256 và tạo các tập train/validation/test. | Phát hiện dữ liệu lỗi và giữ nhóm ảnh giống hệt trong cùng tập. |

### Kết quả kiểm tra dữ liệu thực tế

| Hạng mục | Kết quả |
|---|---:|
| Ảnh gốc | 37.133 |
| Mask kính | 37.133 |
| Cặp hợp lệ | 37.133 |
| Thiếu/thừa mask | 0 |
| File lỗi | 0 |
| Kích thước ảnh và mask gốc | 300 × 300 |
| Độ phủ mask nhỏ nhất | 7,67% |
| Độ phủ mask trung vị | 19,15% |
| Độ phủ mask lớn nhất | 30,43% |
| Nhóm ảnh trùng nội dung | 35 |
| Train / Validation / Test | 29.707 / 3.713 / 3.713 |

Mask chính thức lưu giá trị pixel 0 và 1. Quy ước đầu vào là 1 ở vùng che, sau đó mô hình đảo mask để có 1 ở vùng quan sát. Các tập đã chia không trùng tên ảnh. Việc chia theo danh tính nhân vật chưa được kiểm chứng do thiếu nhãn danh tính đầy đủ.

Kết quả chi tiết nằm tại `PGRIN/datasets/audit/data_audit.json` và ảnh kiểm tra tại `PGRIN/datasets/data_preview.jpg`.

## 2. Mô hình và hàm mất mát

| File | Thay đổi đã thực hiện | Mục đích |
|---|---|---|
| `model/DFace_model.py` | Viết lại `test()` theo `forward()` hiện tại, sử dụng `torch.no_grad()` và lưu từng kết quả sinh. | Sửa sai lệch tham số gọi Encoder/Generator khi inference. |
| `model/DFace_Fine_model.py` | Hoàn thiện `test()` để chạy đủ coarse và fine, sinh ảnh đầu ra và lưu kết quả. Thêm tùy chọn `--fine_mean` để dùng trung bình phân phối latent của fine. | Kiểm tra được pipeline hai giai đoạn và thử nghiệm fine tất định có điều kiện theo từng ảnh coarse. |
| `model/DFace_model.py`, `model/DFace_Fine_model.py` | Thêm `--lambda_hole` và L1 Loss chuẩn hóa theo số pixel vùng che; chuyển các hàm loss về thiết bị của Generator. Bỏ gọi `.cuda()` dư thừa sau khi khởi tạo mạng. | Thực nghiệm tăng trọng số vùng cần phục hồi và giảm phụ thuộc GPU cứng. |
| `model/DFace_network.py` | Chỉ cộng nhiễu Gaussian trong chế độ huấn luyện; giới hạn độ lệch chuẩn latent tối thiểu `1e-6`. | Giảm nhiễu ngoài latent khi inference và hạn chế lỗi số học. |
| `model/loss.py` | Dùng weights VGG19 ImageNet theo API torchvision mới, chuyển ảnh từ [-1,1] sang [0,1] rồi chuẩn hóa theo mean/std ImageNet. Đưa các module loss và nhãn GAN lên thiết bị thông qua `.to()`. | Đảm bảo đầu vào VGG phù hợp với pretrained weights và giảm phụ thuộc CUDA cứng. |
| `model/__init__.py` | Sao chép options riêng khi khởi tạo coarse model cho fine; coarse chạy chế độ eval. | Tránh sửa trạng thái `isTrain` chung giữa hai mô hình. |

### Hole Loss

Với H là mask vùng che, I là ảnh gốc và G là ảnh Generator sinh ra:

```text
L_hole = sum(abs(I - G) * H) / max(sum(H), 1)
L_app = lambda_l1 * L1(I, G) + lambda_hole * L_hole
```

Giá trị mặc định của `lambda_hole` là 0 để có thể chạy baseline. Thực nghiệm E2 có thể sử dụng `--lambda_hole 1`, giữ các tham số còn lại giống E1 để đo ảnh hưởng của Hole Loss.

## 3. Hạ tầng huấn luyện và checkpoint

| File | Thay đổi đã thực hiện | Mục đích |
|---|---|---|
| `model/base_model.py` | Tạo thư mục checkpoint tự động, lưu state dict CPU qua file tạm rồi thay thế checkpoint, nạp với `map_location='cpu'`, hỗ trợ tiền tố `module.` của DataParallel và yêu cầu kiến trúc khớp khi load. Fine dùng `which_iter_fine` riêng. | Lưu/nạp nhất quán giữa các thiết bị và các giai đoạn; phát hiện checkpoint không tương thích. |
| `options/base_options.py` | Thêm `--seed` (42 mặc định), đặt seed cho Python, NumPy và Torch; thêm `--fine_mean`. | Hỗ trợ tái lập thí nghiệm và cấu hình fine. |
| `options/train_options.py` | Thêm `--max_steps` (0 mặc định). | Giới hạn số lượt cập nhật cho smoke test và thực nghiệm trên Kaggle. |
| `train_coarse.py` | Loại bỏ khởi tạo dataset, model và visualizer hai lần. Đếm số ảnh trực tiếp từ dataset. Dừng tại `max_steps` và lưu latest checkpoint, lưu latest cuối mỗi epoch. | Giảm khởi tạo dư thừa, kiểm tra nhanh pipeline. |
| `train_fine.py` | Đếm số ảnh chính xác, hỗ trợ `max_steps`, lưu latest khi kết thúc bước giới hạn hoặc epoch. | Đồng bộ quy trình huấn luyện hai giai đoạn. |

Checkpoint hiện lưu trọng số E/G/D. Trạng thái optimizer, scheduler và RNG để resume chính xác chưa được lưu. Seed hỗ trợ tái lập ở mức cấu hình, chưa bảo đảm kết quả bit-for-bit trên GPU.

## 4. Đánh giá định lượng

Thêm file `evaluate.py` để chạy coarse hoặc fine trên tập validation/test, lấy nhiều mẫu latent cho mỗi ảnh và xuất dữ liệu CSV.

| Metric đã triển khai | Hướng tốt | Ý nghĩa |
|---|---|---|
| PSNR | Cao | Sai số pixel toàn ảnh đầu ra. |
| SSIM | Cao | Tương đồng cấu trúc toàn ảnh. |
| LPIPS | Thấp | Tương đồng cảm nhận toàn ảnh. |
| Hole PSNR | Cao | Sai số pixel chỉ tại vùng cần phục hồi. |
| Hole MAE | Thấp | Sai số tuyệt đối chỉ tại vùng cần phục hồi. |
| Pairwise LPIPS | Phụ thuộc chất lượng | Mức độ đa dạng giữa các kết quả sinh từ cùng đầu vào. |
| Mask coverage | Thống kê | Tỉ lệ pixel thuộc vùng bị che. |

Các notebook tính thêm trung bình Best-of-K Hole PSNR từ file `metrics.csv`. Khi đánh giá fine, `evaluate.py` ghi cả ảnh coarse ứng với cùng lần lấy mẫu, giúp so sánh theo cặp. File `diversity.csv` lưu Pairwise LPIPS theo ảnh.

## 5. Các file mới phục vụ Kaggle

| File | Chức năng |
|---|---|
| `audit_data.py` | Kiểm tra dữ liệu và tạo danh sách split `.npy`. |
| `evaluate.py` | Đánh giá coarse/fine, metric vùng che và độ đa dạng. |
| `build_kaggle.py` | Đóng gói mã nguồn cục bộ vào notebook hai giai đoạn. |
| `kaggle_run/pgrin.ipynb` | Smoke test cho coarse và fine, 20 bước mỗi giai đoạn, Hole Loss = 1. |
| `kaggle_run/pgrin_e1.ipynb` | Notebook E1 riêng, Hole Loss = 0, bao gồm download/audit, train, đánh giá validation và ảnh minh họa. |
| `kaggle_run/pgrin_e2.ipynb` | Notebook E2 riêng, 10.000 bước từ đầu, Hole Loss = 1, cùng tập validation và số mẫu như E1. Tự xuất bảng `comparison_e1_e2.csv`. |
| `kaggle_run/pgrin_e3.ipynb` | Notebook E3 dùng checkpoint E1 10.000 bước làm coarse cố định, fine dùng latent mean và Hole Loss = 0. Smoke test 20 bước, pilot 5.000 bước; xuất so sánh coarse/fine theo cặp. |
| `kaggle_run/pgrin_e4.ipynb` | Notebook E4 dùng checkpoint E2 10.000 bước làm coarse cố định, Fine có Hole Loss = 1; pilot 5.000 bước để đối chiếu với E3. Tự xuất bảng so sánh E1–E4. |
| `kaggle_run/kernel-metadata.json` | Metadata notebook hai giai đoạn cho Kaggle CLI. |

### Cấu hình E1 hiện tại

| Tham số | Smoke test | Pilot đề xuất |
|---|---:|---:|
| Giai đoạn | Coarse | Coarse |
| Kích thước ảnh | 256 × 256 | 256 × 256 |
| Batch size | 1 | 1 |
| Learning rate | 0,0001 | 0,0001 |
| Seed | 42 | 42 |
| Hole Loss weight | 0 | 0 |
| Số bước huấn luyện | 20 | 1.000 |
| Số ảnh validation | 10 | 100 |
| Số mẫu sinh mỗi ảnh | 2 | 5 |

## 6. Các hướng cải tiến đề xuất còn chờ thực nghiệm

- Bổ sung mask khẩu trang, mũ, mask bất quy tắc và đánh giá theo từng mức độ che.
- Bổ sung FID vào pipeline đánh giá mới, chọn số lượng ảnh đủ lớn và nhất quán giữa các cấu hình.
- Thực nghiệm Valid Loss, discriminator trên ảnh đã ghép, mask-aware attention và lọc skip connection.
- Thực nghiệm fine theo residual refinement. Fine hiện tại vẫn sử dụng kiến trúc E–G–D hiện có của repo.
- Lưu trạng thái đầy đủ để resume huấn luyện trên Kaggle và chọn checkpoint bằng validation định kỳ.
- Kiểm tra tách dữ liệu theo danh tính, tăng số bước huấn luyện, báo cáo độ hội tụ và ablation E1–E5.

## 7. Trạng thái xác minh

- Đã tải và kiểm tra giải mã toàn bộ 37.133 cặp ảnh/mask; đã tạo các tập dữ liệu và kiểm tra chúng không giao nhau theo tên ảnh.
- Đã kiểm tra cú pháp Python và cấu trúc notebook E1.
- Đã xác nhận E1 và E2 chạy đủ 10.000 bước coarse, E3 và E4 chạy đủ 5.000 bước Fine trên coarse đã huấn luyện. Cả bốn được đánh giá trên 100 ảnh validation với 5 mẫu/ảnh. Chưa có đánh giá cuối cùng trên toàn tập test.
- Các thay đổi mã nguồn hiện ở workspace cục bộ, chưa được commit hoặc push lên repo GitHub.

### Kết quả E1 – 1.000 bước (23/12/2026)

| Metric trên validation | Giá trị |
|---|---:|
| PSNR | 23,1551 dB |
| SSIM | 0,8780 |
| LPIPS | 0,1290 |
| Hole PSNR | 15,8240 dB |
| Hole MAE | 0,1267 |
| Pairwise LPIPS | 0,0254 |
| Best-of-K Hole PSNR (K=5) | 15,9732 dB |

Log xác nhận 37.133 cặp dữ liệu hợp lệ, cấu hình seed 42, batch size 1, learning rate 0,0001 và `lambda_hole=0`. Toàn bộ notebook chạy khoảng 15 phút 12 giây; phần huấn luyện mất khoảng 8 phút 20 giây. Đây là kết quả validation sơ bộ để thiết lập baseline và kiểm chứng pipeline, cần huấn luyện dài hơn để đánh giá hội tụ. Log không chứa lỗi thực thi; chưa kiểm tra trực tiếp ảnh preview và nội dung các file checkpoint xuất ra Kaggle.

### Kết quả E1 – 10.000 bước (23/12/2026)

Log `download (1).txt` xác nhận coarse baseline chạy đủ 10.000 bước với `lambda_hole=0`, train 29.707 ảnh, validation 100 ảnh và 5 mẫu/ảnh. Checkpoint cuối đã được lưu. Thời gian toàn bộ notebook khoảng 84 phút, huấn luyện khoảng 78 phút. Không thấy lỗi thực thi trong log.

| Metric trên validation | 1.000 bước | 10.000 bước |
|---|---:|---:|
| PSNR | 23,1551 | 26,0182 |
| SSIM | 0,8780 | 0,9099 |
| LPIPS | 0,1290 | 0,0623 |
| Hole PSNR | 15,8240 | 18,6872 |
| Hole MAE | 0,1267 | 0,0846 |
| Pairwise LPIPS | 0,0254 | 0,0030 |
| Best-of-K Hole PSNR | 15,9732 | 18,7403 |

Chất lượng tái tạo cải thiện ở cả năm metric chất lượng. Pairwise LPIPS giảm khoảng 88,2%, trong khi mức tăng Best-of-K Hole PSNR so với trung bình giảm từ 0,1491 dB xuống 0,0531 dB. Kết quả này cho thấy mức độ đa dạng giảm đáng kể và cần kiểm tra thêm từng ảnh sinh từ nhiều latent; chưa đủ để kết luận posterior collapse. Kết quả được đánh giá trên validation với giả định các ảnh giữa tập không bị rò rỉ danh tính, theo giả thiết thực nghiệm của người dùng. Chưa có xác nhận độc lập về identity leakage.

### Kết quả E2 – Coarse + Hole Loss, 10.000 bước (23/12/2026)

Log `download (2).txt` xác nhận E2 đã sử dụng `lambda_hole=1`, train 29.707 ảnh, 10.000 bước và đánh giá 100 ảnh validation với 5 mẫu/ảnh. Checkpoint cuối đã lưu thành công. Notebook hoàn thành khoảng 83 phút; không thấy lỗi thực thi.

| Metric trên validation | E1 | E2 | E2 − E1 |
|---|---:|---:|---:|
| PSNR | 26,018203 | 26,711021 | +0,692818 |
| Hole PSNR | 18,687158 | 19,379975 | +0,692817 |
| Hole MAE | 0,084573 | 0,077788 | -0,006785 |
| SSIM | 0,909947 | 0,914916 | +0,004969 |
| LPIPS | 0,062303 | 0,060732 | -0,001571 |
| Pairwise LPIPS | 0,002998 | 0,002023 | -0,000975 |
| Best-of-K Hole PSNR | 18,740264 | 19,421923 | +0,681659 |

Hole MAE giảm khoảng 8,0%, LPIPS giảm khoảng 2,5% và Pairwise LPIPS giảm khoảng 32,5%. E2 đạt chất lượng tái tạo tốt hơn trên cả năm metric chất lượng, đổi lại độ đa dạng giảm. `app_g` giữa E1 và E2 có định nghĩa khác nhau do E2 bao gồm Hole Loss, vì vậy không dùng giá trị này để so sánh trực tiếp. Tiếp theo chạy E3 sử dụng nguyên checkpoint E1 để xác định riêng hiệu quả fine stage. Notebook E3 đã kiểm tra cú pháp và cấu trúc; chưa xác nhận huấn luyện fine trên GPU.

### Kết quả E3 – E1 coarse + Fine, 5.000 bước Fine (23/12/2026)

Log `download (3).txt` xác nhận Fine chạy đủ 5.000 bước với `lambda_hole=0`, `fine_mean=True`, 100 ảnh validation và 5 mẫu/ảnh. Tổng thời gian notebook khoảng 58 phút 48 giây. Không thấy lỗi thực thi.

| Metric | Coarse cùng lần đánh giá | Fine | Fine − Coarse |
|---|---:|---:|---:|
| PSNR | 26,017704 | 25,587480 | -0,430224 |
| Hole PSNR | 18,686659 | 18,256435 | -0,430224 |
| Hole MAE | 0,084569 | 0,094351 | +0,009783 |
| SSIM | 0,909977 | 0,905868 | -0,004110 |
| LPIPS | 0,062326 | 0,074746 | +0,012419 |
| Pairwise LPIPS | 0,003022 | 0,002491 | -0,000531 |
| Best-of-K Hole PSNR | 18,735696 | 18,299628 | -0,436068 |

Fine tại 5.000 bước chưa cải thiện chất lượng so với coarse từ E1. Hole MAE tăng khoảng 11,6%, LPIPS tăng khoảng 19,9% và Pairwise LPIPS giảm khoảng 17,6%. Đây là kết quả của cấu hình và ngân sách huấn luyện đã thử; chưa kết luận rằng Fine luôn làm giảm chất lượng. Fine vẫn sử dụng chung kiến trúc E–G–D và khởi tạo mới, nên cần theo dõi hội tụ hoặc thử residual refinement trong nghiên cứu tiếp theo. E4 sử dụng checkpoint E2 và cùng số bước Fine 5.000 để giữ điều kiện so sánh E3–E4; nghiệm thu GPU E4 còn chờ thực thi.

### Kết quả E4 – E2 coarse + Fine + Hole Loss, 5.000 bước Fine (23/12/2026)

Log `download (4).txt` xác nhận checkpoint E2 và cả ba tập dữ liệu trùng với bản lưu đã kiểm tra. Fine chạy đủ 5.000 bước với `lambda_hole=1`, `fine_mean=True`, 100 ảnh validation và 5 mẫu/ảnh. Tổng thời gian notebook khoảng 56 phút 4 giây. Không thấy lỗi thực thi.

| Metric | Coarse cùng lần đánh giá | Fine | Fine − Coarse |
|---|---:|---:|---:|
| PSNR | 26,712285 | 26,389649 | -0,322636 |
| Hole PSNR | 19,381240 | 19,058604 | -0,322636 |
| Hole MAE | 0,077785 | 0,085643 | +0,007857 |
| SSIM | 0,914950 | 0,910969 | -0,003981 |
| LPIPS | 0,060742 | 0,073667 | +0,012925 |
| Pairwise LPIPS | 0,002047 | 0,001679 | -0,000368 |
| Best-of-K Hole PSNR | 19,429823 | 19,101319 | -0,328504 |

### Tổng hợp bốn thực nghiệm trên validation

| Metric | E1 – Coarse | E2 – Coarse + Hole Loss | E3 – Coarse + Fine | E4 – Coarse + Hole Loss + Fine |
|---|---:|---:|---:|---:|
| PSNR | 26,018203 | **26,711021** | 25,587480 | 26,389649 |
| Hole PSNR | 18,687158 | **19,379975** | 18,256435 | 19,058604 |
| Hole MAE | 0,084573 | **0,077788** | 0,094351 | 0,085643 |
| SSIM | 0,909947 | **0,914916** | 0,905868 | 0,910969 |
| LPIPS | 0,062303 | **0,060732** | 0,074746 | 0,073667 |
| Pairwise LPIPS | 0,002998 | 0,002023 | 0,002491 | 0,001679 |
| Best-of-K Hole PSNR | 18,740264 | **19,421923** | 18,299628 | 19,101319 |

E2 đạt kết quả tốt nhất trên các metric chất lượng phục hồi đã đo. E4 tốt hơn E3 trên năm metric chất lượng, nhưng cả hai cấu hình Fine đều giảm chất lượng so với coarse tương ứng ở mức 5.000 bước Fine đã thử. Pairwise LPIPS của E4 tiếp tục giảm, cho thấy độ đa dạng thấp hơn. Kết quả chỉ áp dụng cho cấu hình đã huấn luyện và tập validation đã chọn. Bước đánh giá cuối cần dùng tập test độc lập, với giả định về identity leakage đã nêu trước đó.
