from pathlib import Path
from PIL import Image

W, H = 1008, 752
#W, H = 2048, 2048
img_dir = Path("")#use your image and gt path

# resize jpg/rgb images
for p in img_dir.glob("*.png"):
    img = Image.open(p).convert("RGB")
    img = img.resize((W, H), Image.BILINEAR)
    img.save(p)


print("ok")

