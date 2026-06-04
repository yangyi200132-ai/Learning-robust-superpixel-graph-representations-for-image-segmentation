


import os
import numpy as np
import pandas as pd
import yaml
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from skimage.io import imread
from skimage.segmentation import mark_boundaries
from dgl.data.utils import load_graphs
from GraphSage import GraphSageNet


def gt_label_to_rgb(lbl: np.ndarray) -> np.ndarray:
    color_dict = {
        0: (0, 0, 0),
        1: (0, 128, 0),
        2: (64, 0, 128),
        3: (64, 64, 0),
        4: (128, 0, 0),
        5: (128, 64, 128),
        6: (128, 128, 0),
        7: (192, 0, 192)
    }
    #use your color_dict
    h, w = lbl.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for k, rgb in color_dict.items():
        out[lbl == k] = rgb
    return out


def compute_miou(pred, gt, n_classes=2):
    ious = []
    for c in range(n_classes):
        inter = ((pred == c) & (gt == c)).sum()
        union = ((pred == c) | (gt == c)).sum()
        if union == 0:
            ious.append(np.nan)
        else:
            ious.append(inter / union)
    return float(np.nanmean(ious)), np.array(ious)


def main():
   
 
    yml_path = "./yml/train_uav.yaml"

    bin_path = "./outpickle/feat/uav_train_v2_featK512_merged.bin"

    meta_csv = "./outpickle/uav_train_v2_meta.csv"

    ckpt_path = ""# use your  ckpt_path

    out_png = "./isic1.png"

    idx =1
   

    with open(yml_path, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config["device"] = device

    graphs, _ = load_graphs(bin_path)
    meta = pd.read_csv(meta_csv)

    g = graphs[idx]

    model = GraphSageNet(config).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    with torch.no_grad():
        G = g.to(device)
   

        #tag,sage,gin,etc
        logits = model(G)
        #tag,sage,gin,etc

        #graphtransformer
        # logits = model([G])[0]
        #graphtransformer

        pred = logits.argmax(dim=1).cpu().numpy().astype(np.int64)

    row = meta.loc[meta["graph_id"] == idx].iloc[0]

    image_path = os.path.abspath(str(row["img_path"]))
    gt_path = os.path.abspath(str(row["gt_path"]))
    seg_path = os.path.abspath(str(row["seg_path"]))

    image = imread(image_path)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)

    gt = imread(gt_path).astype(np.int64)
    gt_color = gt_label_to_rgb(gt)

    segments = np.load(seg_path)["segments"].astype(np.int32)

    sp_ids = np.unique(segments)
    pred_map = np.zeros_like(segments, dtype=np.int64)
    max_node = len(pred) - 1

    for sp_id in sp_ids:
        sid = int(sp_id)
        pred_map[segments == sp_id] = pred[sid] if 0 <= sid <= max_node else 0

    pred_color = gt_label_to_rgb(pred_map)


    label_gt_node = g.ndata["label"].cpu().numpy().astype(np.int64)

    gt_sp_map = np.zeros_like(segments, dtype=np.int64)
    max_node = len(label_gt_node) - 1

    for sp_id in sp_ids:
        sid = int(sp_id)
        gt_sp_map[segments == sp_id] = label_gt_node[sid] if 0 <= sid <= max_node else 0

    gt_sp_color = gt_label_to_rgb(gt_sp_map)

 
  
    miou, iou_per_class = compute_miou(pred_map, gt, n_classes=2)

    
    print("mIoU:", miou)
    print("IoU per class:", iou_per_class)


    fig = plt.figure(figsize=(40, 10))

    ax1 = fig.add_subplot(1, 4, 1)
    ax2 = fig.add_subplot(1, 4, 2)
    ax3 = fig.add_subplot(1, 4, 3)
    ax4 = fig.add_subplot(1, 4, 4)

    ax1.imshow(image)
    ax1.set_title(f"Image")
    ax1.axis("off")

 
    ax2.imshow(gt_color)
    ax2.set_title("Ground Truth")
    ax2.axis("off")

    ax3.imshow(mark_boundaries(gt_sp_color, segments, mode="thick", color=(0, 0, 0)))
    ax3.set_title("Ground Truth Map")
    ax3.axis("off")

    ax4.imshow(pred_color)
    ax4.set_title("Prediction")
    ax4.axis("off")

    plt.savefig(out_png, bbox_inches="tight", dpi=200)
    plt.close()

    print("saved:", os.path.abspath(out_png))


if __name__ == "__main__":
    main()

