import os
import numpy as np

# Folder chứa ảnh gốc
img_dir = r"C:\Users\ASUS\Desktop\PGRINet-main\PGRINet-main\datasets\images"

# File .npy đầu ra
output_file = r"C:\Users\ASUS\Desktop\PGRINet-main\PGRINet-main\datasets\train_names.npy"

# Các định dạng ảnh được hỗ trợ
IMG_EXTENSIONS = (
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
)

# Lấy toàn bộ tên ảnh
image_names = sorted([
    name for name in os.listdir(img_dir)
    if name.lower().endswith(IMG_EXTENSIONS)
])

# Lưu danh sách vào file .npy
np.save(output_file, np.array(image_names))

print(f"Total images: {len(image_names)}")
print(f"Saved train list to: {output_file}")
