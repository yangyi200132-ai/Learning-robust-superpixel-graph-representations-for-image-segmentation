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
# SPFCN_ROOT = '/root/autodl-tmp/uav/superpixel_fcn-master'
# SPFCN_CYTHON = '/root/autodl-tmp/uav/superpixel_fcn-master/third_party/cython'

SPFCN_ROOT = '../superpixel_fcn-master'
SPFCN_CYTHON = '../superpixel_fcn-master/third_party/cython'
for p in [SPFCN_ROOT, SPFCN_CYTHON]:
    if p not in sys.path:
        sys.path.insert(0, p)
if SPFCN_ROOT not in sys.path:
    sys.path.insert(0, SPFCN_ROOT)
#3d#/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/preprocessingisic
import gc
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
import time
t_read = t_slic = t_hier = t_graph = t_save = 0.0
import os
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
from dgl.data.utils import save_graphs
from skimage.color import rgb2hsv
import cv2
import torch.nn.functional as F
import imageio.v2 as imageio
import models as sp_models
import flow_transforms
from train_util import shift9pos, update_spixl_map
import skimage.morphology as morpho
import math
from skimage.segmentation import watershed
from skimage.measure import label
from numba import njit
os.environ['CUDA_VISIBLE_DEVICES']='0'



parser = argparse.ArgumentParser(description='Argparse Tutorial')

parser.add_argument('--wp_smooth', type=int, default=10)
parser.add_argument('--wp_k', type=float, default=3)
parser.add_argument('--wp_step', type=int, default=16)
parser.add_argument('--num_nodes','-num', type=int, default=16000)
parser.add_argument('--num_features','-feat', type=int, default=2)
parser.add_argument('--num_classes','-class', type=int, default=2)#class=2 for isic ,class=8 for uavid,

parser.add_argument('--start', type=int, default=0, help='start index in sorted file_list')
parser.add_argument('--count', type=int, default=5, help='how many images to process this run')# 
parser.add_argument('--spixel_downsize', type=int, default=16)
#/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/preprocessingisic/uav_preprocessing_slic.py

#isic
# parser.add_argument(
#     '--spixel_ckpt',
#     type=str,
#     default='/root/autodl-tmp/uav/superpixel_fcn-master/output-isic/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_04_22_10_21/model_best.tar',
#     help='path to SpixelFCN pretrained checkpoint'
# )

parser.add_argument(
    '--spixel_ckpt',
    type=str,
    default='../superpixel_fcn-master/output-isic/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_04_22_10_21/model_best.tar',
    help='path to SpixelFCN pretrained checkpoint'
)
#isic



args = parser.parse_args()

desired_nodes = args.num_nodes
NUM_FEATURES = args.num_features
NUM_CLASSES = args.num_classes
NP_TORCH_FLOAT_DTYPE = np.float32
NP_TORCH_LONG_DTYPE = np.int64
#fcn





def encode_spd_uint8(dist: torch.Tensor, max_dist: int = 25) -> torch.Tensor:
    """
    dist: (N,N), int64, unreachable = -1
    return: uint8
      0..max_dist : clipped shortest path
      255         : unreachable
    """
    reachable = dist >= 0
    dist[reachable] = torch.clamp(dist[reachable], max=max_dist)
    dist[~reachable] = 255
    return dist.to(torch.uint8)


def add_spd_to_one_bin(bin_in: str, bin_out: str, max_dist: int = 25):
    print(f"[LOAD] {bin_in}")
    graphs, graph_labels = load_graphs(bin_in)

    out_graphs = []

    for i, g in enumerate(tqdm(graphs, desc=f"SPD {os.path.basename(bin_in)}")):
        dist = dgl.shortest_dist(g, root=None, return_paths=False)
        g.ndata["spd"] = encode_spd_uint8(dist, max_dist=max_dist)
        out_graphs.append(g)
        del dist

    print(f"[SAVE] {bin_out}")
    save_graphs(bin_out, out_graphs, graph_labels)
    print("Done.")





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



#cuda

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

#/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/preprocessingisic/uav_preprocessing_slic.py
    mean_rgb = [0.7079089162340594, 0.5915776421116578, 0.5468885963710034]
    std_rgb  = [0.1542749308318438, 0.1629046787676295, 0.17798890426720426]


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
        int(downsize), axis=2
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

    # 关键：转成 0..N-1，和你后续代码保持一致
    ws = ws.astype(np.int32)
    uniq = np.unique(ws)
    remap = np.zeros(uniq.max() + 1, dtype=np.int32)
    remap[uniq] = np.arange(len(uniq), dtype=np.int32)
    ws = remap[ws]

    return ws

def get_graph_from_segments(image, gt, segments):
    """
    Minimal-change speedup:
    - Remove per-pixel Python loops (vectorized stats)
    - Keep returning (G, h, edges, rgb_list, pos_list, label_list) as before
    """
    H, W = segments.shape
    num_nodes = int(np.max(segments))  # nodes are 0..num_nodes
    n_nodes = num_nodes + 1

    # Flatten
    seg = segments.reshape(-1).astype(np.int64)

    # Pixel counts per superpixel
    counts = np.bincount(seg, minlength=n_nodes).astype(np.int64)

    rgb = image.reshape(-1, 3).astype(np.float32)
    sum_rgb = np.zeros((n_nodes, 3), dtype=np.float64)
    np.add.at(sum_rgb, seg, rgb)
    rgb_mean = (sum_rgb / counts[:, None]).astype(np.float32)  # (n_nodes, 3)
   
    ys, xs = np.indices((H, W))
    pos = np.stack([xs.reshape(-1) / float(W), ys.reshape(-1) / float(H)], axis=1).astype(np.float32)
    sum_pos = np.zeros((n_nodes, 2), dtype=np.float64)
    np.add.at(sum_pos, seg, pos)
    pos_mean = (sum_pos / counts[:, None]).astype(np.float32)  # (n_nodes, 2)

    gt_flat = gt.reshape(-1).astype(np.int64)
    # Map arbitrary label values to 0..K-1 to vote efficiently
    uniq_labels, inv = np.unique(gt_flat, return_inverse=True)
    K = len(uniq_labels)
    hist = np.zeros((n_nodes, K), dtype=np.int64)
    np.add.at(hist, (seg, inv), 1)
    label_idx = hist.argmax(axis=1)
    label_max = uniq_labels[label_idx].astype(np.int64)  # (n_nodes,)
    # ---- NEW: class ratio per node (soft label), fixed dim = NUM_CLASSES ----
    ratio = hist.astype(np.float32) / counts[:, None].astype(np.float32)  # (n_nodes, K)

    ratio_full = np.zeros((n_nodes, NUM_CLASSES), dtype=np.float32)       # (n_nodes, C)

    ratio_full[:, uniq_labels] = ratio

    
    rgb_list = [rgb_mean[i] for i in range(n_nodes)]
    pos_list = [pos_mean[i] for i in range(n_nodes)]
    label_list = [int(label_max[i]) for i in range(n_nodes)]

    G = nx.Graph()
    for node in range(n_nodes):
        features =  pos_mean[node].astype(np.float32)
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
#/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/preprocessing/uav_preprocessing_slic.py


def compute_bboxes_from_segments(segments: np.ndarray) -> np.ndarray:
    """
    segments: (H,W) int array, labels assumed 0..N-1 (start_label=0)
    return: (N,4) int64 array [x1,y1,x2,y2] with x2/y2 as exclusive bound (+1)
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

    # make x2/y2 exclusive
    bboxes = np.stack([x1, y1, x2 + 1, y2 + 1], axis=1)
    return bboxes





def main():
    t_read = 0.0
    t_slic = 0.0
    t_hier = 0.0
    t_graph = 0.0
    t_save = 0.0
    phase = 'train'
   
  #  path = '/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/data/uavid/train'
    path = './data/uavid/train'
    file_list = glob.glob(f'{path}/**/Images/*.png', recursive=True) + glob.glob(f'{path}/**/Images/*.jpg', recursive=True)
    file_list = sorted(file_list)
    start = args.start
    count = args.count
    file_list = file_list[start:start + count]
    print("num_images:", len(file_list))
    if len(file_list) == 0:
        raise RuntimeError(f"No images found. Check: {path}/**/Images/*.png")



    #fcn
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp_model = load_spixel_model(args.spixel_ckpt, device)
    
    
    
    
    
    #out_dir = '/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/outpickle'
    out_dir = './outpickle'

   
    

    seg_dir = os.path.join(out_dir, 'uav_segments')
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(seg_dir, exist_ok=True)

    graphs = []
   
    meta_rows = []

    print("num_images:", len(file_list))

    
    #for gid, file in enumerate(tqdm(file_list)):
    for gid, file in enumerate(tqdm(file_list), start=start):
        img_path = file
       
       
        gt_path = img_path.replace('/train/', '/train_id/').replace('/Images/', '/TrainId/')

        gt_path = os.path.splitext(gt_path)[0] + '.png'


 
     
        t0 = time.time()
        img = imread(img_path)
        gt_label = imread(gt_path)
        t_read += time.time() - t0
       

        #fcn
    
        t0 = time.time()

        segments = get_spixel_segments(img, sp_model, device, downsize=args.spixel_downsize)
        asegments = np.array(segments).astype(np.int32)
        t_slic += time.time() - t0

        
        #fcn
        
        
        #water
        # t0 = time.time()
        # segments = get_waterpixel_segments(
        #     img,
        #     smoothening=args.wp_smooth,
        #     k=args.wp_k,
        #     step=args.wp_step
        # )
        # asegments = np.array(segments).astype(np.int32)
        # t_slic += time.time() - t0

        #water


        # #  SLIC 
        # t0 = time.time()

        # segments = slic(img, n_segments=desired_nodes, compactness=10, start_label=0)
        # asegments = np.array(segments).astype(np.int32)
        # t_slic += time.time() - t0
        # #slic

        H, W = asegments.shape
        num_nodes = int(asegments.max()) + 1

        seg_path = os.path.join(seg_dir, f"{gid:06d}.npz")

        t0 = time.time()
        np.savez_compressed(seg_path, segments=asegments.astype(np.uint16))
     
        _, h, edges, rgb_list, _, label_list_gt, ratio_full = get_graph_from_segments(img, gt_label, asegments)


        

        # 4) 每个 superpixel 的像素数（更快：bincount）s
        seg_flat = asegments.reshape(-1).astype(np.int64)
        pixel_num = np.bincount(seg_flat, minlength=num_nodes).astype(np.int64)

        # 5) bbox（N,4）
        bboxes = compute_bboxes_from_segments(asegments).astype(np.int64)  # [x1,y1,x2,y2]

        # 6) 构建 DGLGraph（不存 feat！）
        edges_src = torch.tensor(edges[:, 0], dtype=torch.int64)
        edges_dst = torch.tensor(edges[:, 1], dtype=torch.int64)

        dgl_graph = dgl.graph((edges_src, edges_dst), num_nodes=num_nodes, idtype=torch.int32)
        dgl_graph.ndata['pos'] = torch.from_numpy(h) 
        dgl_graph.ndata['rgb'] = torch.from_numpy(np.array(rgb_list, dtype=np.float32))
        dgl_graph.ndata['label_ratio'] = torch.from_numpy(ratio_full)  # (N, C)
        dgl_graph.ndata['pixel_num'] = torch.from_numpy(pixel_num)              # (N,)
        dgl_graph.ndata['label'] = torch.from_numpy(np.array(label_list_gt))    # (N,)
        dgl_graph.ndata['bbox'] = torch.from_numpy(bboxes).to(torch.int32) 
    

        graphs.append(dgl_graph)
        t_graph += time.time() - t0
        
        meta_rows.append({
            "graph_id": gid,
            "img_path": img_path,
            "gt_path": gt_path,
            "seg_path": seg_path,
            "num_nodes": num_nodes,
            "H": H,
            "W": W,
        })

    
       
        del img, gt_label, segments, asegments
        del h, edges, label_list_gt, pixel_num, bboxes
        del edges_src, edges_dst

  


    out_csv = os.path.join(out_dir, f"uav_{phase}_v2_meta.csv")
    #pd.DataFrame(meta_rows).to_csv(out_csv, index=False)

    pd.DataFrame(meta_rows).to_csv(
        out_csv,
        mode="a",
        header=not os.path.exists(out_csv),
        index=False
    )

  
    print(">>> READY TO SAVE BIN, graphs =", len(graphs))

   
   
    if len(graphs) > 0:
        out_bin = os.path.join(out_dir, f"uav_{phase}_v2_no_feat.bin")

        graph_labels = {
            "glabel": torch.arange(start, start + len(graphs), dtype=torch.int64)
        }

        t0 = time.time()
        save_graphs(out_bin, graphs, graph_labels)
        t_save += time.time() - t0

        print(f"[SAVED NO FEAT BIN] {out_bin}  gid_range={start}-{start + len(graphs) - 1}")

       
        
        feat_out_dir = os.path.join(
            out_dir,
            "feat"
        )
        os.makedirs(feat_out_dir, exist_ok=True)

        feat_bin = os.path.join(
            feat_out_dir,
            "uav_train_v2_featK512_merged.bin"
        )

        spd_bin = os.path.join(
            feat_out_dir,
            "uav_train_v2_featK512_merged_spd.bin"
        )

        print(">>> START COMPUTING RESNET BOX FEATURES")
        print("bin_in:", out_bin)
        print("bin_out:", feat_bin)

        precompute_feat512(
            bin_in=out_bin,
            meta_csv=out_csv,
            bin_out=feat_bin,
            device="cuda",
            start_idx=0,
            end_idx=len(graphs),
            out_size=72,
            batch_patches=256
        )

        print(">>> START COMPUTING SPD")
        print("bin_in:", feat_bin)
        print("bin_out:", spd_bin)

        add_spd_to_one_bin(
            bin_in=feat_bin,
            bin_out=spd_bin,
            max_dist=25
        )



#3d
# feat bin 保存成功后，删除无特征 bin
        # if os.path.exists(feat_bin):
        #     if os.path.exists(out_bin):
        #         os.remove(out_bin)
        #         print(f"[DELETED NO FEAT BIN] {out_bin}")
        #     else:
        #         print(f"[WARN] no_feat bin not found, skip delete: {out_bin}")
        # else:
        #     raise RuntimeError(f"feat bin was not created, keep no_feat bin: {feat_bin}")


        # feat bin 保存成功后，删除无特征 bin
        # if os.path.exists(feat_bin):
        #     if os.path.exists(out_bin):
        #         os.remove(out_bin)
        #         print(f"[DELETED NO FEAT BIN] {out_bin}")
        #     else:
        #         print(f"[WARN] no_feat bin not found, skip delete: {out_bin}")
        # else:
        #     raise RuntimeError(f"feat bin was not created, keep no_feat bin: {feat_bin}")
        


        if os.path.exists(spd_bin):
            if os.path.exists(out_bin):
                os.remove(out_bin)
                print(f"[DELETED NO FEAT BIN] {out_bin}")
            else:
                print(f"[WARN] no_feat bin not found, skip delete: {out_bin}")

            if os.path.exists(feat_bin):
                os.remove(feat_bin)
                print(f"[DELETED FEAT BIN] {feat_bin}")
            else:
                print(f"[WARN] feat bin not found, skip delete: {feat_bin}")
        else:
            raise RuntimeError(f"spd bin was not created, keep intermediate bins: {spd_bin}")




    print("Saved segments dir:", seg_dir)
    print("Saved meta csv:", out_csv)


if __name__ == "__main__":
    main()
