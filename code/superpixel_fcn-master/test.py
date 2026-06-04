test = list(range(570, 671))

with open("/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/test.txt", "w") as f:
    f.write("\n".join(map(str, test)))