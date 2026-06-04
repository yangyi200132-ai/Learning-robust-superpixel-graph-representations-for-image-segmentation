


import os
import yaml
import numpy as np
import pandas as pd
import torch

from skimage.io import imread
from dgl.data.utils import load_graphs

from GraphSage import GraphSageNet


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



def eval_val_set():
   
 
    yml_path = "./yml/train_uav.yaml"
 

    bin_path = "./outpickle/feat/uav_train_v2_featK512_merged.bin"


    meta_csv = "./outpickle/uav_train_v2_meta.csv"



    ckpt_path = "" # use your  ckpt_path
  


    test_idx_path = "./SGNN/uavtrain-val-test-record5/uavtest5_idx.txt"


  
    with open(yml_path, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config["device"] = device


    graphs, _ = load_graphs(bin_path)
    meta = pd.read_csv(meta_csv)


    val_ids = np.loadtxt(test_idx_path, dtype=int).tolist()
    if isinstance(val_ids, int): 
        val_ids = [val_ids]

  
    model = GraphSageNet(config).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    n_classes = 8
    miou_list = []
    pixel_acc_list = []
    iou_sum = np.zeros(n_classes)
    iou_cnt = np.zeros(n_classes)
    miou_sp_list = []
    pixel_acc_sp_list = []
    miou_pred_vs_gtsp_list = []
    jaccard_list = []
    dice_list = []
    total_node_correct = 0   
    total_node_count = 0

    for idx in val_ids:
        g = graphs[idx]

        # 推理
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
        gt_path  = os.path.abspath(str(row["gt_path"]))
        seg_path = os.path.abspath(str(row["seg_path"]))

        gt = imread(gt_path).astype(np.int64)
       
        segments = np.load(seg_path)["segments"].astype(np.int32)
  
        sp_ids = np.unique(segments)
        pred_map = np.zeros_like(segments, dtype=np.int64)
        max_node = len(pred) - 1
        for sp_id in sp_ids:
            sid = int(sp_id)
            pred_map[segments == sp_id] = pred[sid] if 0 <= sid <= max_node else 0

   
        label_gt_node = g.ndata["label"].cpu().numpy().astype(np.int64)  # (N,)

        node_correct = int((pred == label_gt_node).sum())
        node_count = len(label_gt_node)

        total_node_correct += node_correct
        total_node_count += node_count

        gt_sp_map = np.zeros_like(segments, dtype=np.int64)
        max_node = len(label_gt_node) - 1
        for sp_id in sp_ids:
            sid = int(sp_id)
            gt_sp_map[segments == sp_id] = label_gt_node[sid] if 0 <= sid <= max_node else 0


        pixel_acc = (pred_map == gt).mean()
        miou, iou_per_class = compute_miou(pred_map, gt, n_classes=n_classes)
        for c in range(n_classes):
            if not np.isnan(iou_per_class[c]):
                iou_sum[c] += iou_per_class[c]
                iou_cnt[c] += 1

        jaccard = float(iou_per_class[1])
        dice = 2 * jaccard / (1 + jaccard) if not np.isnan(jaccard) else np.nan
        jaccard_list.append(jaccard)   
        dice_list.append(dice)


        pixel_acc_sp = (gt_sp_map == gt).mean()
        miou_sp, _ = compute_miou(gt_sp_map, gt, n_classes=n_classes)
        miou_pred_vs_gtsp, _ = compute_miou(pred_map, gt_sp_map, n_classes=n_classes)

        pixel_acc_list.append(pixel_acc)
        miou_list.append(miou)
        pixel_acc_sp_list.append(pixel_acc_sp)
        miou_sp_list.append(miou_sp)
        miou_pred_vs_gtsp_list.append(miou_pred_vs_gtsp)

        print(f"[val idx={idx}] Pred-vs-GT: Acc={pixel_acc:.4f} mIoU={miou:.4f} | GTmap-vs-GT: Acc={pixel_acc_sp:.4f} mIoU={miou_sp:.4f}")
 
    print("\n====== VAL SUMMARY ======")
    mean_iou_per_class = iou_sum / (iou_cnt + 1e-6)

    print("\n[FINAL] Mean IoU per class:")
    for c, iou in enumerate(mean_iou_per_class):
        print(f"class {c}: {iou:.4f}")
    print("num_samples:", len(val_ids))
    print("mean Pred-vs-GT Pixel Acc:", float(np.mean(pixel_acc_list)))
    print("mean Pred-vs-GT mIoU:", float(np.mean(miou_list)))
    print("mean Jaccard Index (Primary Metric):", float(np.nanmean(jaccard_list)))
    print("mean Dice:", float(np.nanmean(dice_list)))
    print("mean GTmap-vs-GT Pixel Acc:", float(np.mean(pixel_acc_sp_list)))
    print("mean GTmap-vs-GT mIoU:", float(np.mean(miou_sp_list)))
    print("mean Pred-vs-GTmap mIoU:", float(np.mean(miou_pred_vs_gtsp_list)))
    print("Total Node Prediction Acc:", float(total_node_correct / total_node_count))

  
if __name__ == "__main__":

    eval_val_set()

