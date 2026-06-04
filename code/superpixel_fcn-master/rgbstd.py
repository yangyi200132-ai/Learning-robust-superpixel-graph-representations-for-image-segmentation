import os
import cv2
import numpy as np

folder = "/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/trainuavorder1200720/seq1/Images"

sum_ = np.zeros(3)
sum_sq = np.zeros(3)
pixel_count = 0

for fname in os.listdir(folder):
    if not fname.endswith(".png"):
        continue

    path = os.path.join(folder, fname)
    img = cv2.imread(path)

    if img is None:
        continue

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 转RGB
    img = img / 255.0  # 归一化到0~1（推荐）

    h, w, c = img.shape
    pixel_count += h * w

    sum_ += img.sum(axis=(0, 1))
    sum_sq += (img ** 2).sum(axis=(0, 1))

# 计算均值和标准差
mean = sum_ / pixel_count
std = np.sqrt(sum_sq / pixel_count - mean ** 2)

print("Mean (RGB):", mean)
print("Std (RGB):", std)