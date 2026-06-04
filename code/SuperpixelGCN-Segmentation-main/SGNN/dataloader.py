from torch.utils.data import Subset
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import DataLoader, random_split
import torch
import torch.nn.functional as F
import pickle
from torch.utils.data import Subset  # 放文件顶部或函数内都行
import dgl
import pandas as pd
import random
import numpy as np
from torch.utils.data.sampler import SubsetRandomSampler

try:
    from dgl.dataloading import NodeDataLoader
except Exception:
    NodeDataLoader = None


from dgl.dataloading import MultiLayerNeighborSampler
from dgl.distributed import DistDataLoader
from dgl.data.utils import load_graphs
import os
import cv2



from torch.utils.data import Dataset, DataLoader, Subset
import torch
import dgl
import numpy as np
import os
import glob
from bisect import bisect_right
from dgl.data.utils import load_graphs




# # #旧版本读取一个bin
class SgnnDataset(Dataset):
    def __init__(self, pickle_dir, pickle_name):
        self.pickle_dir = pickle_dir
        self.pickle_name = pickle_name

        # 允许直接传 .bin，也兼容原来传 .pickle 的逻辑
        if pickle_name.endswith(".bin"):
            self.bin_path = os.path.join(pickle_dir, pickle_name)
        else:
            bin_name = pickle_name.replace("pickle", "bin")
            self.bin_path = os.path.join(pickle_dir, bin_name)

        glist, _ = load_graphs(self.bin_path)
        self.graphs = glist

    def __getitem__(self, i):
        # 这里直接返回图，不做任何额外计算
        return self.graphs[i]

    def __len__(self):
        return len(self.graphs)
# # #旧版本读取一个bin

        
        
def data_generator(config):

    shuffle = config['data']['shuffle']
    random_seed= 42
    shuffle_dataset = shuffle   
    validation_split = config['data']['val_holdout_frac']
    batch_size = config['training']['batch_size']
    num_class = config['training']['n_classes']
    data_dir = config['data']['pickle_dir']
    data_name = config['data']['pickle_name']
    print("[DEBUG] data_dir =", data_dir)
    print("[DEBUG] data_name =", data_name)

    val_name = config['data']['val_pickle_name']
    dataset_type = data_name.split('_')[0]
    sampler = config['sampler']['sampler_true']
    sampler_neighbor = config['sampler']['sampler_neighbor']
    sampler_weight = config['sampler']['sampler_weight']
    # call dataset
    print('Reading Train Dataset...')
    



    if dataset_type == 'uav':
        dataset = SgnnDataset(data_dir, data_name)
      


        # train_idx_path = "/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/SGNN/uavtrain-val-test-record1/uavtrain1_idx.txt"
        # val_idx_path   = "/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/SGNN/uavtrain-val-test-record1/uavval1_idx.txt"

        # train_idx_path = "/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/SGNN/uavtrain-val-test-record2/uavtrain2_idx.txt"
        # val_idx_path   = "/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/SGNN/uavtrain-val-test-record2/uavval2_idx.txt"

        # train_idx_path = "/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/SGNN/uavtrain-val-test-record3/uavtrain3_idx.txt"
        # val_idx_path   = "/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/SGNN/uavtrain-val-test-record3/uavval3_idx.txt"

        # train_idx_path = "/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/SGNN/uavtrain-val-test-record4/uavtrain4_idx.txt"
        # val_idx_path   = "/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/SGNN/uavtrain-val-test-record4/uavval4_idx.txt"

        train_idx_path = "/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/SGNN/uavtrain-val-test-record5/uavtrain5_idx.txt"
        val_idx_path   = "/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/SGNN/uavtrain-val-test-record5/uavval5_idx.txt"











        train_idx = np.loadtxt(train_idx_path, dtype=np.int64)
        val_idx   = np.loadtxt(val_idx_path, dtype=np.int64)

        if np.ndim(train_idx) == 0:
            train_idx = np.array([int(train_idx)], dtype=np.int64)
        if np.ndim(val_idx) == 0:
            val_idx = np.array([int(val_idx)], dtype=np.int64)


        train_dataset = Subset(dataset, train_idx)
        val_dataset   = Subset(dataset, val_idx)

    
        print(f"顺利1")


        
    else :
        train_dataset = SgnnDataset(data_dir, data_name) 
        val_dataset = SgnnDataset(data_dir, val_name) 
    
    print('Loading Train Dataset...')
    
    if sampler : 
        train_dataset = dgl.batch(train_dataset)
        val_dataset = dgl.batch(val_dataset)

        # neighbor sampler
        graph_sampler = dgl.dataloading.MultiLayerNeighborSampler(sampler_neighbor)

       
        train_label_weights = get_sample_weights(train_dataset.ndata["label"], sampler_weight)
        train_label_weights = torch.as_tensor(train_label_weights, dtype=torch.float32)  # <-- 改这里
        train_sampler = torch.utils.data.sampler.WeightedRandomSampler(train_label_weights, len(train_label_weights), replacement=False)

        

        train_size_len = torch.arange(train_dataset.num_nodes(), dtype=torch.long)  # <-- 改这里
        val_size_len = torch.arange(val_dataset.num_nodes(), dtype=torch.long)

        train_loader = dgl.dataloading.NodeDataLoader(train_dataset, train_size_len, graph_sampler, sampler=train_sampler,
                                                  batch_size=batch_size, device='cpu', shuffle=False, drop_last=False)      
        val_loader = dgl.dataloading.NodeDataLoader(val_dataset, val_size_len, graph_sampler, 
                                                  batch_size=batch_size, device='cpu', shuffle=True, drop_last=False)

        return train_loader, val_loader
    
    # no sampler mode
    # else : 
        
    #     train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn = collate)
    #     val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,collate_fn = collate)

    #     return train_loader, val_loader


    # no sampler mode
    else :

        conv_type = config['conv_type'].lower()

        if conv_type == 'graphtransformer':
            def collate_fn(samples):
                return samples
        else:
            def collate_fn(samples):
                batched_graph = dgl.batch(samples)
                return batched_graph

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn
        )

        return train_loader, val_loader

def get_sample_weights(labels, weights_list):
    
    weight = torch.tensor(weights_list)
    sample_weights = torch.tensor([weight[t.item()] for t in labels])
    return sample_weights


# ##############普通版dataloader
# def collate(samples):
    
#     batched_graph = dgl.batch(samples)
    
#     return batched_graph


# ##############普通版dataloader


# ############transformmer版本
#     #transformer
# # def collate(samples):
# #     return samples

# ############transformmer版本

    