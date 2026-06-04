import random

nums = list(range(570))
random.shuffle(nums)

train = nums[:470]
val = nums[470:570]

with open("/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/train.txt", "w") as f:
    f.write("\n".join(map(str, train)))

with open("/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/val.txt", "w") as f:
    f.write("\n".join(map(str, val)))