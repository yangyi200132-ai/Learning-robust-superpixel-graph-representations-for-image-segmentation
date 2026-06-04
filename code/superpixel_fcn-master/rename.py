from pathlib import Path

#folder = Path("/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/trainuav1200720/seq1/Images")

folder = Path("/home/yang/SuperpixelGCN-Segmentation-main/bin/uavid/Labels")
# 只获取 PNG 文件，并按文件名字母顺序排序（保持你现在看到的顺序）

files = sorted(folder.glob("*.png"))

print("PNG数量:", len(files))
print("前5个:", [p.name for p in files[:5]])

# 第一步：改成临时名（防止覆盖）
temp_files = []
for i, p in enumerate(files):
    tmp = folder / f"__tmp_{i}.png"
    p.rename(tmp)
    temp_files.append(tmp)

# 第二步：按顺序改为 0.png ~ ...
for i, p in enumerate(temp_files):
    new_name = folder / f"{i}.png"
    p.rename(new_name)

print("重命名完成 ✅")