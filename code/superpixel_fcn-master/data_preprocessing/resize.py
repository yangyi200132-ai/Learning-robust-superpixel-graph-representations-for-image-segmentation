# import os, cv2, glob

# IMG_DIR  = "/home/yang/SuperpixelGCN-Segmentation-main/data/uavid/train/seq1/Images"
# MASK_DIR = "/home/yang/SuperpixelGCN-Segmentation-main/data/uavid/train_id/seq1/TrainId"

# OUT_IMG  = "/home/yang/SuperpixelGCN-Segmentation-main/data/uavid_resized/train/seq1/Images"
# OUT_MASK = "/home/yang/SuperpixelGCN-Segmentation-main/data/uavid_resized/train_id/seq1/TrainId"

# os.makedirs(OUT_IMG, exist_ok=True)
# os.makedirs(OUT_MASK, exist_ok=True)

# W, H = 1022, 767

# img_paths = glob.glob(f"{IMG_DIR}/*.jpg")

# for img_path in img_paths:

#     name = os.path.splitext(os.path.basename(img_path))[0]

#     mask_path = f"{MASK_DIR}/{name}_segmentation.png"

#     img  = cv2.imread(img_path)
#     mask = cv2.imread(mask_path, 0)

#     img  = cv2.resize(img,  (W,H), interpolation=cv2.INTER_LINEAR)
#     mask = cv2.resize(mask, (W,H), interpolation=cv2.INTER_NEAREST)

#     cv2.imwrite(f"{OUT_IMG}/{name}.jpg", img)
#     cv2.imwrite(f"{OUT_MASK}/{name}_segmentation.png", mask)

# print("done")


import os, cv2, glob
#/home/yang/SuperpixelGCN-Segmentation-main/data/uavid/trainold/seq1/Images
#/home/yang/SuperpixelGCN-Segmentation-main/data/uavid/train_idold/seq1/TrainId
IMG_DIR  = "/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/Images"
MASK_DIR = "/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/TrainId"

OUT_IMG  = "/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/Images"
OUT_MASK = "/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/TrainId"

W, H = 1008, 752
os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_MASK, exist_ok=True)

imgs  = sorted(glob.glob(f"{IMG_DIR}/*.jpg"))
masks = sorted(glob.glob(f"{MASK_DIR}/*_segmentation.png"))

print(len(imgs), len(masks))
assert len(imgs) == len(masks)

for ip, mp in zip(imgs, masks):
    img  = cv2.imread(ip)
    mask = cv2.imread(mp, 0)

    img  = cv2.resize(img,  (W,H), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (W,H), interpolation=cv2.INTER_NEAREST)

    cv2.imwrite(os.path.join(OUT_IMG,  os.path.basename(ip)), img)
    cv2.imwrite(os.path.join(OUT_MASK, os.path.basename(mp)), mask)

print("done")