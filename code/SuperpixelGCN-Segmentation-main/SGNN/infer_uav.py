import torchvision.transforms as transforms
import os
import sys
import skimage.morphology as morpho
import math
from skimage.segmentation import watershed
from skimage.measure import label
from numba import njit
from dgl.data.utils import load_graphs, save_graphs
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

SPFCN_ROOT = '../superpixel_fcn-master'
SPFCN_CYTHON = '../superpixel_fcn-master/third_party/cython'

for p in [SPFCN_ROOT, SPFCN_CYTHON]:
    if p not in sys.path:
        sys.path.insert(0, p)

if SPFCN_ROOT not in sys.path:
    sys.path.insert(0, SPFCN_ROOT)

import gc
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import time
import pandas as pd
import glob
import numpy as np
from skimage.segmentation import slic, mark_boundaries
from skimage.io import imread
from tqdm import tqdm
import argparse
import networkx as nx
from UAVidToolKit.colorTransformer import UAVidColorTransformer
import torch
import dgl
from skimage.color import rgb2hsv
import cv2
import torch.nn.functional as F
import imageio.v2 as imageio
import models as sp_models
import flow_transforms
from train_util import shift9pos, update_spixl_map
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from GraphSage import GraphSageNet


os.environ['CUDA_VISIBLE_DEVICES'] = '0'


parser = argparse.ArgumentParser(description='Single image UAV inference')

parser.add_argument('--wp_smooth', type=int, default=10)
parser.add_argument('--wp_k', type=float, default=3)
parser.add_argument('--wp_step', type=int, default=16)
parser.add_argument('--num_nodes', '-num', type=int, default=16000)
parser.add_argument('--num_features', '-feat', type=int, default=2)
parser.add_argument('--num_classes', '-class', type=int, default=8)

parser.add_argument('--spixel_downsize', type=int, default=16)

parser.add_argument(
    '--spixel_ckpt',
    type=str,
    default='../superpixel_fcn-master/output-uav/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_04_24_13_57/model_best.tar',
    help='path to SpixelFCN pretrained checkpoint'
)

#/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/SGNN/infer_uav.py

parser.add_argument(
    '--img',
    type=str,
    default='./test-uav-image.png',
    help='unknown image path, no mask needed'
)

parser.add_argument(
    '--yml',
    type=str,
    default='./yml-uav/train_uav.yaml'
)

parser.add_argument(
    '--ckpt',
    type=str,
    default='./checkpoints-uavid/ckpt_1780483179/uav-tag.pth'
)


parser.add_argument(
    '--out_dir',
    type=str,
    default='./inferuav'
)

args = parser.parse_args()

desired_nodes = args.num_nodes
NUM_FEATURES = args.num_features
NUM_CLASSES = args.num_classes
NP_TORCH_FLOAT_DTYPE = np.float32
NP_TORCH_LONG_DTYPE = np.int64


def crop_bbox_direct(img, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    return img[y1:y2, x1:x2].copy()


class ResNet18Feat512(nn.Module):
    def __init__(self, weight_path=None):
        super().__init__()

        w = ResNet18_Weights.IMAGENET1K_V1
        m = resnet18(weights=w)

        m.fc = nn.Identity()
        self.backbone = m.eval()

        for p in self.backbone.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x):
        return self.backbone(x)


def precompute_feat512(
    bin_in: str,
    meta_csv: str,
    bin_out: str,
    device: str = "cuda",
    start_idx: int = 0,
    end_idx: int = None,
    out_size: int = 72,
    batch_patches: int = 256,
):
    graphs, g_labels = load_graphs(bin_in)

    if end_idx is None:
        end_idx = len(graphs)

    graphs = graphs[start_idx:end_idx]

    if isinstance(g_labels, dict):
        g_labels_part = {k: v[start_idx:end_idx] for k, v in g_labels.items()}
    else:
        g_labels_part = g_labels[start_idx:end_idx]

    meta = pd.read_csv(meta_csv)
    meta_map = {int(r["graph_id"]): r for _, r in meta.iterrows()}

    enc = ResNet18Feat512().to(device)
    enc.eval()

    out_graphs = []

    for local_i, g in enumerate(tqdm(graphs, desc=f"feat512 from {os.path.basename(bin_in)}")):
        gid = start_idx + local_i

        row = meta_map.get(int(gid), None)
        if row is None:
            raise RuntimeError(f"graph_id {gid} not found in meta csv")

        img_path = str(row["img_path"])

        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"cv2.imread failed: {img_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        bbox_all = g.ndata["bbox"].cpu().numpy().astype(np.int32)
        N = bbox_all.shape[0]

        patches = np.zeros((N, out_size, out_size, 3), dtype=np.uint8)

        for i in range(N):
            patch = crop_bbox_direct(img_rgb, bbox_all[i])

            if patch.size == 0:
                patch = np.zeros((out_size, out_size, 3), dtype=np.uint8)
            else:
                patch = cv2.resize(
                    patch,
                    (out_size, out_size),
                    interpolation=cv2.INTER_LINEAR
                )

            patches[i] = patch

        x = torch.from_numpy(patches).permute(0, 3, 1, 2).float() / 255.0

        mean = x.mean(dim=(0, 2, 3), keepdim=True)
        std = x.std(dim=(0, 2, 3), keepdim=True)
        x = (x - mean) / (std + 1e-6)

        feats = []

        for s in range(0, N, batch_patches):
            xb = x[s:s + batch_patches].to(device, non_blocking=True)

            with torch.no_grad():
                fb = enc(xb).cpu()

            feats.append(fb)
            del xb

        feat512 = torch.cat(feats, dim=0)

        g2 = g.clone()
        g2.ndata["feat"] = feat512.to(torch.float16)

        out_graphs.append(g2)

        del patches, x, feats, feat512, g2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(bin_out), exist_ok=True)

    save_graphs(bin_out, out_graphs, g_labels_part)

    print(f"[SAVED FEAT BIN] {bin_out}")
    print(f"num_graphs = {len(out_graphs)}")


def load_spixel_model(ckpt_path, device):
    network_data = torch.load(ckpt_path, map_location=device, weights_only=False)
    print("=> using spixel pretrained model '{}'".format(network_data['arch']))
    model = sp_models.__dict__[network_data['arch']](data=network_data).to(device)
    model.eval()
    return model


@torch.no_grad()
def get_spixel_segments(img, model, device, downsize=16):
    """
    img: H x W x 3
    return: H x W, int32 segments
    """
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)

    if img.shape[2] > 3:
        img = img[:, :, :3]

    H, W, _ = img.shape

    H_ = int(np.ceil(H / 16.) * 16)
    W_ = int(np.ceil(W / 16.) * 16)

    mean_rgb = [0.47730419, 0.49522603, 0.45413752]
    std_rgb = [0.23591005, 0.22076867, 0.23802669]

    input_transform = transforms.Compose([
        flow_transforms.ArrayToTensor(),
        transforms.Normalize(mean=[0, 0, 0], std=[255, 255, 255]),
        transforms.Normalize(mean=mean_rgb, std=std_rgb)
    ])

    img_resized = cv2.resize(img, (W_, H_), interpolation=cv2.INTER_CUBIC)
    img_tensor = input_transform(img_resized).unsqueeze(0).to(device)

    n_spixl_h = int(np.floor(H_ / downsize))
    n_spixl_w = int(np.floor(W_ / downsize))

    spix_values = np.int32(
        np.arange(0, n_spixl_w * n_spixl_h).reshape((n_spixl_h, n_spixl_w))
    )

    spix_idx_tensor_ = shift9pos(spix_values)

    spix_idx_tensor = np.repeat(
        np.repeat(spix_idx_tensor_, int(downsize), axis=1),
        int(downsize),
        axis=2
    )

    spixeIds = torch.from_numpy(
        np.tile(spix_idx_tensor, (1, 1, 1, 1))
    ).float().to(device)

    output = model(img_tensor)
    curr_spixl_map = update_spixl_map(spixeIds, output)

    spixel_map = F.interpolate(
        curr_spixl_map.float(),
        size=(H, W),
        mode='nearest'
    ).int()

    segments = spixel_map.squeeze().cpu().numpy().astype(np.int32)

    uniq = np.unique(segments)
    remap = np.zeros(int(uniq.max()) + 1, dtype=np.int32)
    remap[uniq] = np.arange(len(uniq), dtype=np.int32)
    segments = remap[segments]

    return segments


def morpho_gradient(img):
    if img.ndim == 2:
        gray = img
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    morpho_grad = morpho.dilation(gray) - morpho.erosion(gray)
    return morpho_grad.astype(np.int32)


def get_grid_points_middles(img, step):
    grid_points = []

    for l in range(0, img.shape[0], step):
        for c in range(0, img.shape[1], step):
            middle = (l + step // 2, c + step // 2)

            if middle[0] < img.shape[0] and middle[1] < img.shape[1]:
                grid_points.append(middle)

    return np.array(grid_points, dtype=np.int32)


@njit
def select_markers_closest_to_center(img_grad, grid_points, step=16):
    n = grid_points.shape[0]
    markers = np.empty((n, 2), dtype=np.int32)

    for i in range(n):
        min_grad = 255
        point0 = grid_points[i, 0]
        point1 = grid_points[i, 1]
        smallest_distance = 1e18
        min_point0 = point0
        min_point1 = point1

        for l in range(point0 - step // 2, point0 + step // 2):
            for c in range(point1 - step // 2, point1 + step // 2):
                if l < 0 or l >= img_grad.shape[0] or c < 0 or c >= img_grad.shape[1]:
                    continue

                dist = ((l - point0) ** 2 + (c - point1) ** 2) ** 0.5

                if img_grad[l, c] < min_grad and dist < smallest_distance:
                    min_grad = img_grad[l, c]
                    min_point0 = l
                    min_point1 = c
                    smallest_distance = dist

        markers[i, 0] = min_point0
        markers[i, 1] = min_point1

    return markers


@njit
def get_labeled_pixels(img_grad, markers, step=16):
    h, w = img_grad.shape
    labeled_pixels = np.zeros((h, w, 3), dtype=np.int32)

    for l in range(h):
        for c in range(w):
            min_dist = 1e18
            nearest0 = 0
            nearest1 = 0

            for i in range(markers.shape[0]):
                m0 = markers[i, 0]
                m1 = markers[i, 1]
                dist = ((l - m0) ** 2 + (c - m1) ** 2) ** 0.5

                if dist < min_dist:
                    min_dist = dist
                    nearest0 = m0
                    nearest1 = m1

            labeled_pixels[l, c, 0] = nearest0
            labeled_pixels[l, c, 1] = nearest1
            labeled_pixels[l, c, 2] = int((2.0 / step) * min_dist)

    return labeled_pixels


def get_regularized_grad_label(img_grad, pixel_labels, k=3):
    reg_grad = img_grad.astype(np.float64) + k * pixel_labels[:, :, 2].astype(np.float64)
    mx = np.max(reg_grad)

    if mx <= 0:
        return reg_grad.astype(np.float32)

    return ((reg_grad / mx) * 255).astype(np.float32)


def create_markers_image(img_grad, points_array):
    markers = np.zeros_like(img_grad, dtype=np.int32)

    for i in range(points_array.shape[0]):
        l = points_array[i, 0]
        c = points_array[i, 1]
        markers[int(l), int(c)] = 1

    return markers


def get_waterpixel_segments(img, smoothening=10, k=3, step=16):
    """
    img: H x W x 3 或 H x W
    return: H x W, int32 segments, start from 0
    """
    if img.ndim == 2:
        img_rgb = np.stack([img, img, img], axis=-1)
    else:
        img_rgb = img[:, :, :3]

    img_grad = morpho_gradient(img_rgb)
    grid_points = get_grid_points_middles(img_grad, step=step)
    markers_points = select_markers_closest_to_center(img_grad, grid_points, step=step)
    labels_map = get_labeled_pixels(img_grad, markers_points, step=step)
    regularized_grad = get_regularized_grad_label(img_grad, labels_map, k=k)

    markers_image = create_markers_image(img_grad, markers_points)
    markers = label(markers_image)
    ws = watershed(regularized_grad, markers)

    ws = ws.astype(np.int32)
    uniq = np.unique(ws)
    remap = np.zeros(uniq.max() + 1, dtype=np.int32)
    remap[uniq] = np.arange(len(uniq), dtype=np.int32)
    ws = remap[ws]

    return ws


def get_graph_from_segments(image, gt, segments):
    """
    Minimal-change speedup:
    - Remove per-pixel Python loops
    - Keep returning same values as your original code
    """
    H, W = segments.shape
    num_nodes = int(np.max(segments))
    n_nodes = num_nodes + 1

    seg = segments.reshape(-1).astype(np.int64)

    counts = np.bincount(seg, minlength=n_nodes).astype(np.int64)

    rgb = image.reshape(-1, 3).astype(np.float32)
    sum_rgb = np.zeros((n_nodes, 3), dtype=np.float64)
    np.add.at(sum_rgb, seg, rgb)
    rgb_mean = (sum_rgb / counts[:, None]).astype(np.float32)

    ys, xs = np.indices((H, W))
    pos = np.stack(
        [xs.reshape(-1) / float(W), ys.reshape(-1) / float(H)],
        axis=1
    ).astype(np.float32)

    sum_pos = np.zeros((n_nodes, 2), dtype=np.float64)
    np.add.at(sum_pos, seg, pos)
    pos_mean = (sum_pos / counts[:, None]).astype(np.float32)

    gt_flat = gt.reshape(-1).astype(np.int64)

    uniq_labels, inv = np.unique(gt_flat, return_inverse=True)
    K = len(uniq_labels)

    hist = np.zeros((n_nodes, K), dtype=np.int64)
    np.add.at(hist, (seg, inv), 1)

    label_idx = hist.argmax(axis=1)
    label_max = uniq_labels[label_idx].astype(np.int64)

    ratio = hist.astype(np.float32) / counts[:, None].astype(np.float32)

    ratio_full = np.zeros((n_nodes, NUM_CLASSES), dtype=np.float32)
    ratio_full[:, uniq_labels] = ratio

    rgb_list = [rgb_mean[i] for i in range(n_nodes)]
    pos_list = [pos_mean[i] for i in range(n_nodes)]
    label_list = [int(label_max[i]) for i in range(n_nodes)]

    G = nx.Graph()

    for node in range(n_nodes):
        features = pos_mean[node].astype(np.float32)
        G.add_node(node, features=list(features))

    vs_right = np.vstack([segments[:, :-1].ravel(), segments[:, 1:].ravel()])
    vs_below = np.vstack([segments[:-1, :].ravel(), segments[1:, :].ravel()])
    bneighbors = np.unique(np.hstack([vs_right, vs_below]), axis=1)

    for i in range(bneighbors.shape[1]):
        u = int(bneighbors[0, i])
        v = int(bneighbors[1, i])

        if u != v:
            G.add_edge(u, v)

    n = len(G.nodes)
    m = len(G.edges)

    h = np.zeros([n, NUM_FEATURES]).astype(NP_TORCH_FLOAT_DTYPE)
    edges = np.zeros([2 * m, 2]).astype(NP_TORCH_LONG_DTYPE)

    for e, (s, t) in enumerate(G.edges):
        edges[e, 0] = s
        edges[e, 1] = t
        edges[m + e, 0] = t
        edges[m + e, 1] = s

    self_loops = np.arange(n, dtype=np.int64)
    self_loops = np.stack([self_loops, self_loops], axis=1)
    edges = np.vstack([edges, self_loops])

    for i in G.nodes:
        h[i, :] = G.nodes[i]["features"]

    return G, h, edges, rgb_list, pos_list, label_list, ratio_full


def compute_bboxes_from_segments(segments: np.ndarray) -> np.ndarray:
    """
    segments: H x W int array, labels assumed 0..N-1
    return: N x 4 int64 array [x1,y1,x2,y2]
    """
    H, W = segments.shape
    N = int(segments.max()) + 1

    ys, xs = np.indices((H, W))
    seg = segments.reshape(-1).astype(np.int64)
    xs = xs.reshape(-1).astype(np.int64)
    ys = ys.reshape(-1).astype(np.int64)

    x1 = np.full(N, W, dtype=np.int64)
    y1 = np.full(N, H, dtype=np.int64)
    x2 = np.zeros(N, dtype=np.int64)
    y2 = np.zeros(N, dtype=np.int64)

    np.minimum.at(x1, seg, xs)
    np.minimum.at(y1, seg, ys)
    np.maximum.at(x2, seg, xs)
    np.maximum.at(y2, seg, ys)

    bboxes = np.stack([x1, y1, x2 + 1, y2 + 1], axis=1)

    return bboxes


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

    h, w = lbl.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)

    for k, rgb in color_dict.items():
        out[lbl == k] = rgb

    return out


def main():
  
    yml_path = args.yml
    img_path = args.img
    ckpt_path = args.ckpt
    out_dir = args.out_dir

    graph_id = 0
    target_w = 2432
    target_h = 1360

    out_png = os.path.join(out_dir, "result.png")
  

    os.makedirs(out_dir, exist_ok=True)

    seg_dir = os.path.join(out_dir, "uav_segments")
    os.makedirs(seg_dir, exist_ok=True)

    with open(yml_path, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config["device"] = device

    img = imread(img_path)

    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)

    if img.shape[2] > 3:
        img = img[:, :, :3]

    img = cv2.resize(
        img,
        (target_w, target_h),
        interpolation=cv2.INTER_LINEAR
    )

    resized_img_path = os.path.join(out_dir, "input_resized.png")
    imageio.imwrite(resized_img_path, img.astype(np.uint8))

    print("[RESIZED IMAGE]", resized_img_path)


    gt_label = np.zeros(img.shape[:2], dtype=np.int64)


    sp_model = load_spixel_model(args.spixel_ckpt, device)

    segments = get_spixel_segments(
        img,
        sp_model,
        device,
        downsize=args.spixel_downsize
    )

    asegments = np.array(segments).astype(np.int32)

    H, W = asegments.shape
    num_nodes = int(asegments.max()) + 1

    seg_path = os.path.join(seg_dir, f"{graph_id:06d}.npz")
    np.savez_compressed(seg_path, segments=asegments.astype(np.uint16))

    print("[SAVED SEGMENTS]", seg_path)
    print("num_nodes:", num_nodes)

   
    _, h, edges, rgb_list, _, label_list_gt, ratio_full = get_graph_from_segments(
        img,
        gt_label,
        asegments
    )

    seg_flat = asegments.reshape(-1).astype(np.int64)
    pixel_num = np.bincount(seg_flat, minlength=num_nodes).astype(np.int64)

    bboxes = compute_bboxes_from_segments(asegments).astype(np.int64)

    edges_src = torch.tensor(edges[:, 0], dtype=torch.int64)
    edges_dst = torch.tensor(edges[:, 1], dtype=torch.int64)

    dgl_graph = dgl.graph(
        (edges_src, edges_dst),
        num_nodes=num_nodes,
        idtype=torch.int32
    )

    dgl_graph.ndata["pos"] = torch.from_numpy(h)
    dgl_graph.ndata["rgb"] = torch.from_numpy(np.array(rgb_list, dtype=np.float32))
    dgl_graph.ndata["label_ratio"] = torch.from_numpy(ratio_full)
    dgl_graph.ndata["pixel_num"] = torch.from_numpy(pixel_num)
    dgl_graph.ndata["label"] = torch.from_numpy(np.array(label_list_gt))
    dgl_graph.ndata["bbox"] = torch.from_numpy(bboxes).to(torch.int32)

    no_feat_bin = os.path.join(out_dir, "single_no_feat.bin")

    graph_labels = {
        "glabel": torch.tensor([graph_id], dtype=torch.int64)
    }

    save_graphs(no_feat_bin, [dgl_graph], graph_labels)

    print("[SAVED NO FEAT BIN]", no_feat_bin)


    meta_csv = os.path.join(out_dir, "single_meta.csv")

    pd.DataFrame([{
        "graph_id": graph_id,
        "img_path": resized_img_path,
        "gt_path": "none",
        "seg_path": seg_path,
        "num_nodes": num_nodes,
        "H": H,
        "W": W,
    }]).to_csv(meta_csv, index=False)

    print("[SAVED META CSV]", meta_csv)

  
    feat_out_dir = os.path.join(
        out_dir,
        "原生resnetadaptebox-morechoix-pre4-box72-fold2750"
    )

    os.makedirs(feat_out_dir, exist_ok=True)

    feat_bin = os.path.join(
        feat_out_dir,
        "single_featK512_merged.bin"
    )

    print(">>> START COMPUTING RESNET BOX FEATURES")
    print("bin_in:", no_feat_bin)
    print("bin_out:", feat_bin)

    precompute_feat512(
        bin_in=no_feat_bin,
        meta_csv=meta_csv,
        bin_out=feat_bin,
        device="cuda",
        start_idx=0,
        end_idx=1,
        out_size=72,
        batch_patches=256
    )

 
    if os.path.exists(feat_bin):
        print("[SAVED FEAT BIN]", feat_bin)

        if os.path.exists(no_feat_bin):
            os.remove(no_feat_bin)
            print(f"[DELETED NO FEAT BIN] {no_feat_bin}")
    else:
        raise RuntimeError(f"feat bin was not created, keep no_feat bin: {feat_bin}")

   
    graphs, _ = load_graphs(feat_bin)

    g = graphs[0]

    model = GraphSageNet(config).to(device)

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    with torch.no_grad():
        G = g.to(device)

       
        logits = model(G)

        pred = logits.argmax(dim=1).cpu().numpy().astype(np.int64)

  
    pred_map = np.zeros_like(asegments, dtype=np.int64)

    max_node = len(pred) - 1

    for sp_id in np.unique(asegments):
        sid = int(sp_id)
        pred_map[asegments == sp_id] = pred[sid] if 0 <= sid <= max_node else 0

    pred_color = gt_label_to_rgb(pred_map)

 
    fig = plt.figure(figsize=(20, 10))

    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    ax1.imshow(img)
    ax1.set_title("Image")
    ax1.axis("off")

    ax2.imshow(pred_color)
    ax2.set_title("Prediction")
    ax2.axis("off")

    plt.savefig(out_png, bbox_inches="tight", dpi=200)
    plt.close()

    print("[SAVED RESULT]", os.path.abspath(out_png))


if __name__ == "__main__":
    main()