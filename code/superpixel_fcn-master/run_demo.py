


import argparse
import os
import time
import random
from glob import glob
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import models
import flow_transforms
from train_util import shift9pos, update_spixl_map, get_spixel_image
from skimage.segmentation import mark_boundaries
from skimage.segmentation import mark_boundaries, slic

'''
Infer from custom dataset + GT mask evaluation
最小改动版：
1. 跑 SpixelNet 得到超像素
2. 根据 mask 对每个超像素多数投票
3. 得到超像素标签图
4. 计算与原始 mask 的 mIoU
5. 保存可视化结果
'''

# 如果你的机器只有一张可见卡，建议设成 0；也可以直接删掉这一行
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

model_names = sorted(name for name in models.__dict__
                     if name.islower() and not name.startswith("__"))

parser = argparse.ArgumentParser(
    description='PyTorch SPixelNet inference on a folder of imgs + mask voting + mIoU',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)

#parser.add_argument('--data_dir', metavar='DIR', default='./demo/inputs', help='path to images folder')
# parser.add_argument('--data_dir', metavar='DIR',
# default='/home/yang/superpixel_fcn-master/demo/inputs/康康',
# help='path to images folder')
#/home/yang/superpixel_fcn-master/2张测试/image2
# parser.add_argument('--data_dir', metavar='DIR',
# #default='/home/yang/superpixel_fcn-master/demo/inputs/Images',
# #default='/home/yang/superpixel_fcn-master/2张测试/image2',
# default='/home/yang/superpixel_fcn-master/2张测试/image1990',
# help='path to images folder')

# parser.add_argument('--data_dir', metavar='DIR',
# default='/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/2张测试/image1990',
# help='path to images folder')

parser.add_argument('--data_dir', metavar='DIR',
default='/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/trainuavorder1200720/seq1/Images',
help='path to images folder')


parser.add_argument('--data_suffix', default='png', help='suffix of the testing image')

# 新增：GT mask 文件夹
#parser.add_argument('--gt_dir', metavar='DIR', default='./demo/mask1', help='path to GT mask folder')
# parser.add_argument('--gt_dir', metavar='DIR',
# #default='/home/yang/superpixel_fcn-master/2张测试/mask2',
# default='/home/yang/superpixel_fcn-master/2张测试/mask1990',
# help='path to GT mask folder')

# parser.add_argument('--gt_dir', metavar='DIR',
# default='/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/2张测试/mask1990',
# help='path to GT mask folder')


parser.add_argument('--gt_dir', metavar='DIR',
default='/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/train_iduavorder1200720/seq1/TrainId',
help='path to GT mask folder')

# parser.add_argument('--pretrained', metavar='PTH', help='path to pre-trained model',
#                     default='./pretrain_ckpt/SpixelNet_bsd_ckpt.tar')

# parser.add_argument('--pretrained', metavar='PTH', help='path to pre-trained model',
#                     default='/home/yang/superpixel_fcn-master/checkpoints/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_03_19_22_57/model_best.tar')

#/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/checkpoints/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_04_10_21_53/model_best.tar
# parser.add_argument('--pretrained', metavar='PTH', help='path to pre-trained model',
# default='/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/checkpoints/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_04_10_21_53/model_best.tar')



# parser.add_argument(
#     '--spixel_ckpt',
#     type=str,
#     default='/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/checkpoints/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_04_10_21_53/model_best.tar',
#     help='path to SpixelFCN pretrained checkpoint'
# )


parser.add_argument('--pretrained', metavar='PTH', help='path to pre-trained model',
default='/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/outputzuixin/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_04_22_14_21/model_best.tar')#9863



# parser.add_argument('--pretrained', metavar='PTH', help='path to pre-trained model',
# default='/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/outputuav/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_04_24_13_57/model_best.tar')#9863

#/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/output960720/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_04_21_21_45/model_best.tar
# parser.add_argument('--pretrained', metavar='PTH', help='path to pre-trained model',
# default='/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/output/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_04_21_12_22/model_best.tar')

#/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/output/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_04_21_12_22/model_best.tar
#parser.add_argument('--pretrained', metavar='PTH', help='path to pre-trained model',
#default='/home/yang/superpixel_fcn-master/checkpoints/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_03_21_21_29/model_best.tar')
#/home/yang/superpixel_fcn-master/checkpoints/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_03_21_21_29/model_best.tar
#/home/yang/superpixel_fcn-master/checkpoints/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_03_21_15_43/model_best.tar
#/home/yang/superpixel_fcn-master/checkpoints/BSD500/SpixelNet1l_bn_adam_3000000epochs_epochSize6000_b4_lr5e-05_posW0.003_26_03_21_21_29/model_best.tar
#parser.add_argument('--output', metavar='DIR', default='./demo', help='path to output folder')


parser.add_argument('--output', metavar='DIR',
default='/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo_outputuavfcnvalid',
help='path to output folder')



# parser.add_argument('--downsize', default=16, type=float,
#                     help='superpixel grid cell, should usually match training setting')


parser.add_argument('--downsize', default=16, type=float,
                    help='superpixel grid cell, should usually match training setting')

parser.add_argument('--num_classes', default=8, type=int, help='number of classes, 0=background, 1=lesion')

parser.add_argument('-nw', '--num_threads', default=1, type=int, help='num_threads')
parser.add_argument('-b', '--batch-size', default=1, type=int, metavar='N', help='mini-batch size')

args = parser.parse_args()

random.seed(100)


def label_to_rgb(lbl):
    color_dict = {
        0: (0, 0, 0),       # background
        1: (255, 0, 0),     # lesion
    }
    h, w = lbl.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for k, rgb in color_dict.items():
        out[lbl == k] = rgb
    return out


def superpixel_majority_label_map(segments, gt):
    """
    segments: H x W, 每个像素的超像素ID
    gt:       H x W, 每个像素的类别标签(0/1)
    return:   H x W, 每个超像素多数投票后的标签图
    """
    out = np.zeros_like(segments, dtype=np.int64)
    sp_ids = np.unique(segments)

    for sp_id in sp_ids:
        mask = (segments == sp_id)
        labels = gt[mask]
        if labels.size == 0:
            continue
        majority = np.bincount(labels.reshape(-1)).argmax()
        out[mask] = majority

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

class PerImageNormalize(object):
    def __call__(self, tensor):
        # tensor: C x H x W, 已经是 float，且建议已缩放到 [0,1]
        mean = tensor.mean(dim=(1, 2), keepdim=True)
        std = tensor.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        return (tensor - mean) / std



from skimage.segmentation import slic

# def testslic(args, img_paths, save_path, idx):
#     img_file = img_paths[idx]
#     imgId = os.path.splitext(os.path.basename(img_file))[0]

#     # 读取原图（不改变尺寸）
#     img = imageio.imread(img_file)[:, :, :3]
#     H, W = img.shape[:2]

#     # ---------- SLIC ----------
#     tic = time.time()
#     segments = slic(
#         img,
#         n_segments=3000,      # 固定3000个超像素
#         compactness=10,
#         sigma=1,
#         start_label=0,
#         channel_axis=-1
#     ).astype(np.int32)
#     toc = time.time() - tic
#     # --------------------------

#     # 读取 GT
#     gt_path = os.path.join(args.gt_dir, imgId + '_segmentation.png')
#     if not os.path.exists(gt_path):
#         raise FileNotFoundError(f'GT mask not found: {gt_path}')

#     gt = imageio.imread(gt_path)
#     if gt.ndim == 3:
#         gt = gt[:, :, 0]

#     # 转成 0 / 1
#     gt = (gt > 0).astype(np.int64)

#     # -------- 多数投票 --------
#     gt_sp_map = np.zeros_like(segments, dtype=np.int64)
#     sp_ids = np.unique(segments)

#     for sp_id in sp_ids:
#         mask = (segments == sp_id)
#         labels = gt[mask]
#         if labels.size == 0:
#             continue
#         majority = np.bincount(labels.reshape(-1)).argmax()
#         gt_sp_map[mask] = majority
#     # --------------------------

#     # -------- 计算指标 --------
#     pixel_acc = (gt_sp_map == gt).mean()

#     ious = []
#     for c in range(args.num_classes):
#         inter = ((gt_sp_map == c) & (gt == c)).sum()
#         union = ((gt_sp_map == c) | (gt == c)).sum()
#         if union == 0:
#             ious.append(np.nan)
#         else:
#             ious.append(inter / union)
#     miou = float(np.nanmean(ious))
#     # --------------------------

#     print(f'{imgId} | Pixel Acc: {pixel_acc:.4f} | mIoU: {miou:.4f}')

#     return toc, pixel_acc, miou



def testslic(args, img_paths, save_path, idx):
    img_file = img_paths[idx]
    load_path = img_file
    imgId = os.path.splitext(os.path.basename(img_file))[0]

    # 读原图（不改尺寸）
    img_ = imageio.imread(load_path)[:, :, :3]
    H, W, _ = img_.shape

    # SLIC 分割
    tic = time.time()
    segments = slic(
        img_,
        n_segments=3000,      # 固定3000个超像素
        compactness=10,
        sigma=1,
        start_label=0,
        channel_axis=-1
    ).astype(np.int32)
    toc = time.time() - tic


    vis_dir = os.path.join(save_path, 'slic_vis')
    if not os.path.isdir(vis_dir):
        os.makedirs(vis_dir)

    #vis = mark_boundaries(img_, segments, mode='thick', color=(1, 0, 0))
    #vis = mark_boundaries(img_, segments)
    vis = mark_boundaries(img_, segments, color=(1, 0, 0))
    vis_save_path = os.path.join(vis_dir, imgId + '_slic_vis.png')
    imageio.imwrite(vis_save_path, (vis * 255).astype(np.uint8))
    print(f'Saved visualization to: {vis_save_path}')

    # 读 GT mask，命名规则：imgId + "_segmentation.png"
   # gt_path = os.path.join(args.gt_dir, imgId + '_segmentation.png')
    gt_path = os.path.join(args.gt_dir, imgId + '.png')

    if not os.path.exists(gt_path):
        raise FileNotFoundError(f'GT mask not found: {gt_path}')

    gt = imageio.imread(gt_path)

    # 如果 GT 不是单通道，取第一个通道
    if gt.ndim == 3:
        gt = gt[:, :, 0]

    # ISIC mask 通常是 0 / 255，这里统一成 0 / 1
    #gt = (gt > 0).astype(np.int64)

    gt = gt.astype(np.int64)

    # 每个超像素多数投票
    gt_sp_map = superpixel_majority_label_map(segments, gt)

    # 计算指标
    pixel_acc = (gt_sp_map == gt).mean()
    miou, iou_per_class = compute_miou(gt_sp_map, gt, n_classes=args.num_classes)

    print(f'{imgId} | Pixel Acc: {pixel_acc:.4f} | mIoU: {miou:.4f} | IoU per class: {iou_per_class}')

    return toc, pixel_acc, miou

@torch.no_grad()
def test(args, model, img_paths, save_path, idx, device):
    # input_transform = transforms.Compose([
    #     flow_transforms.ArrayToTensor(),
    #     transforms.Normalize(mean=[0, 0, 0], std=[255, 255, 255]),
    #     transforms.Normalize(mean=[0.411, 0.432, 0.45], std=[1, 1, 1])
    # ])


    # mean_rgb = [0.71217138, 0.57854396, 0.54715455]
    # std_rgb  = [0.1887633,  0.18899565, 0.21783764]


    # mean_rgb = [0.7074314244091591, 0.5911848067904729, 0.5464048830829364]
    # std_rgb  = [0.1545536447558308, 0.16320123328092428, 0.17812412194686547]


    mean_rgb = [0.47730419, 0.49522603, 0.45413752]
    std_rgb  = [0.23591005, 0.22076867, 0.23802669]

    input_transform = transforms.Compose([
        flow_transforms.ArrayToTensor(),
        transforms.Normalize(mean=[0, 0, 0], std=[255, 255, 255]),
        transforms.Normalize(mean=mean_rgb, std=std_rgb)
    ])
    # input_transform = transforms.Compose([
    #     flow_transforms.ArrayToTensor(),
    #     transforms.Normalize(mean=[0, 0, 0], std=[255, 255, 255]),
    #     PerImageNormalize()
    # ])



    img_file = img_paths[idx]
    load_path = img_file
    imgId = os.path.splitext(os.path.basename(img_file))[0]

    # 读原图
    img_ = imageio.imread(load_path)[:, :, :3]
    H, W, _ = img_.shape
    H_, W_ = int(np.ceil(H / 16.) * 16), int(np.ceil(W / 16.) * 16)

    # H_, W_ = int(np.ceil(H / 8.) * 8), int(np.ceil(W / 8.) * 8)

    # 构造 superpixel id grid
    n_spixl_h = int(np.floor(H_ / args.downsize))
    n_spixl_w = int(np.floor(W_ / args.downsize))

    spix_values = np.int32(np.arange(0, n_spixl_w * n_spixl_h).reshape((n_spixl_h, n_spixl_w)))
    spix_idx_tensor_ = shift9pos(spix_values)

    spix_idx_tensor = np.repeat(
        np.repeat(spix_idx_tensor_, int(args.downsize), axis=1),
        int(args.downsize), axis=2
    )

    spixeIds = torch.from_numpy(np.tile(spix_idx_tensor, (1, 1, 1, 1))).type(torch.float).to(device)
    n_spixel = int(n_spixl_h * n_spixl_w)

    # resize 到网络输入尺寸
    # img = cv2.resize(img_, (W_, H_), interpolation=cv2.INTER_CUBIC)
    # img1 = input_transform(img)
    # ori_img = input_transform(img_)


    # resize 到网络输入尺寸
    img = cv2.resize(img_, (W_, H_), interpolation=cv2.INTER_CUBIC)

# 保存 resize 后的图像
    resized_dir = os.path.join(save_path, 'resized_img')
    if not os.path.isdir(resized_dir):
        os.makedirs(resized_dir)

    resized_save_path = os.path.join(resized_dir, imgId + '_resized.png')
    imageio.imwrite(resized_save_path, img.astype(np.uint8))
    print(f'Saved resized image to: {resized_save_path}')

    img1 = input_transform(img)
    ori_img = input_transform(img)   # 这里也改成 resize 后的图，更一致

    # 推理
    tic = time.time()
    output = model(img1.to(device).unsqueeze(0))
    toc = time.time() - tic

    # 像素 -> 最终超像素标签图
    curr_spixl_map = update_spixl_map(spixeIds, output)
    ori_sz_spixel_map = F.interpolate(
        curr_spixl_map.type(torch.float),
        size=(H_, W_),
        mode='nearest'
    ).type(torch.int)

    segments = ori_sz_spixel_map.squeeze().cpu().numpy().astype(np.int32)

    # 读 GT mask，命名规则：imgId + "_segmentation.png"
    #gt_path = os.path.join(args.gt_dir, imgId + '_segmentation.png')
    # gt_path = os.path.join(
    #     '/home/yang/superpixel_fcn-master/demo/mask1/康康mask',
    #     imgId + '_segmentation.png'
    # )
    #/home/yang/superpixel_fcn-master/2张测试/mask2
    # gt_path = os.path.join(
    #     #'/home/yang/superpixel_fcn-master/demo/inputs/TrainId',
    #     '/home/yang/superpixel_fcn-master/2张测试/mask2',
    #     imgId + '_segmentation.png'
    # )
    gt_path = os.path.join(args.gt_dir, imgId + '_segmentation.png')

    vis_dir = os.path.join(save_path, 'slic_vis')
    
    if not os.path.isdir(vis_dir):
        os.makedirs(vis_dir)

   # vis = mark_boundaries(img_ / 255.0, segments, color=(1, 0, 0))
    # vis = mark_boundaries(img_, segments, color=(1, 0, 0))
    # vis_save_path = os.path.join(vis_dir, imgId + '_slic_vis.png')
    # imageio.imwrite(vis_save_path, (vis * 255).astype(np.uint8))

    # 用 resize 后的图像和模型输出得到的 segments 做可视化
    vis = mark_boundaries(img, segments, color=(1, 0, 0))
    vis_save_path = os.path.join(vis_dir, imgId + '_slic_vis2.png')
    imageio.imwrite(vis_save_path, (vis * 255).astype(np.uint8))
    
    print(f'Saved visualization to: {vis_save_path}')

    # 读 GT mask，命名规则：imgId + "_segmentation.png"
    #gt_path = os.path.join(args.gt_dir, imgId + '_segmentation.png')
    gt_path = os.path.join(args.gt_dir, imgId + '.png')




    if not os.path.exists(gt_path):
        raise FileNotFoundError(f'GT mask not found: {gt_path}')

    gt = imageio.imread(gt_path)

    # 如果 GT 不是单通道，取第一个通道
    if gt.ndim == 3:
        gt = gt[:, :, 0]

    # ISIC mask 通常是 0 / 255，这里统一成 0 / 1
   # gt = (gt > 0).astype(np.int64)
    gt = gt.astype(np.int64)

    # 和当前处理尺寸对齐
    gt_resized = cv2.resize(gt.astype(np.uint8), (W_, H_), interpolation=cv2.INTER_NEAREST).astype(np.int64)

    # 每个超像素多数投票
    gt_sp_map = superpixel_majority_label_map(segments, gt_resized)

    # 计算指标
    pixel_acc = (gt_sp_map == gt_resized).mean()
    miou, iou_per_class = compute_miou(gt_sp_map, gt_resized, n_classes=args.num_classes)

    print(f'{imgId} | Pixel Acc: {pixel_acc:.4f} | mIoU: {miou:.4f} | IoU per class: {iou_per_class}')

    # # 生成原始超像素边界可视化（保留你原来的逻辑）
    # mean_values = torch.tensor([0.411, 0.432, 0.45], dtype=img1.dtype, device=device).view(3, 1, 1)
    # spixel_viz, _ = get_spixel_image(
    #     (ori_img + mean_values.cpu()).clamp(0, 1),
    #     ori_sz_spixel_map.squeeze(),
    #     n_spixels=n_spixel,
    #     b_enforce_connect=True
    # )

    # # 保存原来的超像素边界图
    # sp_viz_dir = os.path.join(save_path, 'spixel_viz')
    # if not os.path.isdir(sp_viz_dir):
    #     os.makedirs(sp_viz_dir)

    # spixl_save_name = os.path.join(sp_viz_dir, imgId + '_sPixel.png')
    # save_img = spixel_viz.transpose(1, 2, 0)
    # if save_img.max() <= 1.5:
    #     save_img = save_img * 255.0
    # save_img = np.clip(save_img, 0, 255).astype(np.uint8)
    # imageio.imwrite(spixl_save_name, save_img)

    # # 可视化四联图
    # gt_color = label_to_rgb(gt_resized)
    # gt_sp_color = label_to_rgb(gt_sp_map)

    # vis_dir = os.path.join(save_path, 'vis')
    # if not os.path.isdir(vis_dir):
    #     os.makedirs(vis_dir)

    # fig = plt.figure(figsize=(24, 6))
    # ax1 = fig.add_subplot(1, 4, 1)
    # ax2 = fig.add_subplot(1, 4, 2)
    # ax3 = fig.add_subplot(1, 4, 3)
    # ax4 = fig.add_subplot(1, 4, 4)

    # ax1.imshow(img)
    # ax1.set_title(f'Image ({imgId})')
    # ax1.axis('off')

    # ax2.imshow(mark_boundaries(img / 255.0, segments, mode='thick', color=(1, 0, 0)))
    # ax2.set_title('Image + SP Boundaries')
    # ax2.axis('off')

    # ax3.imshow(mark_boundaries(gt_color, segments, mode='thick', color=(0, 0, 0)))
    # ax3.set_title('GT Mask + Boundaries')
    # ax3.axis('off')

    # ax4.imshow(mark_boundaries(gt_sp_color, segments, mode='thick', color=(0, 0, 0)))
    # ax4.set_title(f'SP Majority Label + Boundaries\nmIoU={miou:.4f}')
    # ax4.axis('off')

    # vis_save_name = os.path.join(vis_dir, imgId + '_vis.png')
    # plt.savefig(vis_save_name, bbox_inches='tight', dpi=200)
    # plt.close()

    return toc, pixel_acc, miou


def main():
    global args, save_path
    data_dir = args.data_dir
    print("=> fetching img pairs in '{}'".format(data_dir))

    save_path = args.output
    print('=> will save everything to {}'.format(save_path))
    if not os.path.isdir(save_path):
        os.makedirs(save_path)

    # tst_lst = glob(args.data_dir + '/*.' + args.data_suffix)
    # tst_lst.sort()



    val_txt = '/home/yang/SuperpixelGCN-Segmentation-main/superpixel_fcn-master/demo/inputs/test.txt'

    with open(val_txt, 'r') as f:
        names = [line.strip() for line in f.readlines() if line.strip()]

    tst_lst = [os.path.join(args.data_dir, name + '.' + args.data_suffix) for name in names]
   # target_img = '/home/yang/superpixel_fcn-master/2张测试/image1990/ISIC_0015260.jpg'
    #/home/yang/superpixel_fcn-master/2张测试/image1990/ISIC_0015295.jpg
    #target_img = '/home/yang/superpixel_fcn-master/2张测试/image1990/ISIC_0015295.jpg'
    #tst_lst = [target_img]




    if len(tst_lst) == 0:
        print('Wrong data dir or suffix!')
        exit(1)

    print('{} samples found'.format(len(tst_lst)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # create model
    network_data = torch.load(args.pretrained, map_location=device, weights_only=False)
    print("=> using pre-trained model '{}'".format(network_data['arch']))
    model = models.__dict__[network_data['arch']](data=network_data).to(device)
    model.eval()
    args.arch = network_data['arch']
    cudnn.benchmark = True

    mean_time = 0
    mean_acc = 0
    mean_miou = 0

    for n in range(len(tst_lst)):
        t, acc, miou = test(args, model, tst_lst, save_path, n, device)
        #t, acc, miou = testslic(args, tst_lst, save_path, n)
        mean_time += t
        mean_acc += acc
        mean_miou += miou

        if n % 10 == 0:
            print("processing %d" % n)

    print("avg_time per img: %.3f" % (mean_time / len(tst_lst)))
    print("mean Pixel Acc: %.4f" % (mean_acc / len(tst_lst)))
    print("mean mIoU: %.4f" % (mean_miou / len(tst_lst)))


if __name__ == '__main__':
    main()
