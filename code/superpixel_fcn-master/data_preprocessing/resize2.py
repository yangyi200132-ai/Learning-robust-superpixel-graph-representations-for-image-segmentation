import imageio.v2 as imageio
import cv2
import os

# 输入路径
img_path = "/home/yang/superpixel_fcn-master/2张测试/image1990/ISIC_0015260.jpg"

# 输出路径
save_path = "/home/yang/superpixel_fcn-master/2张测试/image1990/ISIC_0015260resieze.jpg"

# 读图
img = imageio.imread(img_path)[:, :, :3]
H, W = img.shape[:2]

# 计算最接近的16倍数
H_new = int(round(H / 16.0) * 16)
W_new = int(round(W / 16.0) * 16)

print(f"Original: {W}x{H}")
print(f"Resized : {W_new}x{H_new}")

# resize
img_resized = cv2.resize(img, (W_new, H_new), interpolation=cv2.INTER_CUBIC)

# 保存
imageio.imwrite(save_path, img_resized.astype("uint8"))

print(f"Saved to: {save_path}")