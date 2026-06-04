
import random

# 路径
input_path = "/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/train.txt"
train_out_path = "/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/train.txt"
val_out_path = "/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/val.txt"

# 读取所有样本名
with open(input_path, 'r') as f:
    lines = [line.strip() for line in f if line.strip()]

# 打乱
random.shuffle(lines)

# 划分
val_num = 270
val_list = lines[:val_num]
train_list = lines[val_num:]

# 写入验证集
with open(val_out_path, 'w') as f:
    for item in val_list:
        f.write(item + '\n')

# 写入训练集（覆盖原 train.txt）
with open(train_out_path, 'w') as f:
    for item in train_list:
        f.write(item + '\n')

print(f"总数: {len(lines)}")
print(f"训练集: {len(train_list)}")
print(f"验证集: {len(val_list)}")