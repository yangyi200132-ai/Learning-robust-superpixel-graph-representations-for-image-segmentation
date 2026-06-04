import pandas as pd 
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import dgl
from GraphSage import GraphSageNet

import time
from tqdm import tqdm
import os
import random
from dataloader import SgnnDataset, data_generator
import warnings

try:
    import wandb
except ImportError:
    wandb = None

import time
import argparse

import losses
import yaml
from torch.utils.tensorboard import SummaryWriter


from torch import amp



class Trainer(object):
    def __init__(self, config):
       
       
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        config['device'] = self.device
        self.lr = config['training']['init_lr']
        self.optim = config['training']['optim']
        self.batch_size = config['training']['batch_size']
        self.accum_steps = 1

        self.patience = config['training']['patience']
        self.epoch = config['training']['epochs']
        self.save_dir = config['data']['checkpoint_dir']; os.makedirs(self.save_dir, exist_ok = True)
        
        self.tb_dir = os.path.join(self.save_dir, "tensorboard")
        os.makedirs(self.tb_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=self.tb_dir)

        self.n_class = config['training']['n_classes']
        self.sampler = config['sampler']['sampler_true']
      
        self.eval_interval = config['training']['eval_interval']

   
        self.save_best_epoch_pth = config.get('training', {}).get('save_best_epoch_pth', True)
        self.multi_scale = config.get('multi_scale_mode', {}).get('use_multi_scale', False)
        self.is_graphtransformer = config['conv_type'].lower() == 'graphtransformer'

        
            
         
        self.wandb = config['wandb']
        self.wandb_proj_name = config['wandb_proj_name']
        
      
        self.train_data , self.valid_data = data_generator(config)
  
        self.loss_name = config['loss']
        selected_loss = losses.CustomLoss(self.loss_name)
        self.loss = selected_loss.select_loss()
    
      
       
        if self.sampler :
            # sampler mode
            self.model = GraphSageNet_sampler(config).to(self.device)
        elif self.multi_scale : 
            self.model = GraphMultiNet(config).to(self.device)
        else : 
        
            self.model = GraphSageNet(config).to(self.device)
            
      
        if self.optim == 'Adam' : 
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        elif self.optim == 'SGD' : 
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr)
    
        self.use_amp = False
        self.scaler = torch.cuda.amp.GradScaler(enabled=False)
       
        self.lr_scheduler = config['learning_rate']['lr_scheduler']
        if config['learning_rate']['scheduler']:
            if self.lr_scheduler =='cosine':
                self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=self.optimizer, 
                                                                            T_max=config['learning_rate']['T_max'], 
                                                                            eta_min=config['learning_rate']['eta_min'], 
                                                                            )
            elif self.lr_scheduler =='step':
                self.scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=self.optimizer,
                                                                      milestones=config['learning_rate']['milsestone'], 
                                                                      gamma=config['learning_rate']['gamma'])
        

        self.name =  '_'.join([
            config['data']['pickle_name'].split('_')[0],
         
            str(self.lr),
            str(self.optim), 
            str(config['hidden_dim']), 
          
            str(config['Layer']),
            str(config['training']['batch_size']), 
            str(config['conv_type']),
            str(config['tag_kernal']),
            str(config['appnp_rate']),
            str(self.loss_name),
            str(config['data']['train_id'])
            
        ])
        
        
    def train(self):
        total_start_time = time.time()
        
        stop = False
        best = None
        best_acc = 0.0  
        
        if self.wandb:
            run=wandb.init(project=self.wandb_proj_name,entity='{your-wandb-name}',name=self.name)
            
        for epoch in range(self.epoch):
            epoch_start_time = time.time()
            self.model.train()
            print("Beginning training epch {}".format(epoch+1))
            
            loss_arr=[]
            self.optimizer.zero_grad(set_to_none=True) #累计梯度，记得删掉
            for batch_idx, g_train in enumerate(self.train_data):
                
                if self.sampler :
                    
                    (input_nodes, seeds, blocks) = g_train
                    feature  = blocks[0].srcdata["feat"].to(self.device)
                    label = blocks[-1].dstdata['label'].to(self.device)
                    weight = blocks[-1].dstdata['pixel_num'].to(self.device)
                    # weight = g_train.ndata['pixel_num'].to(self.device)
                    blocks = [b.to(torch.device(self.device)) for b in blocks]
                    self.optimizer.zero_grad(set_to_none=True)

                    with amp.autocast("cuda", enabled=self.use_amp):
                        output = self.model(blocks, feature) 
                      
                
                elif self.multi_scale :
                
                    feature  = g_train.ndata['feat'].to(self.device)
                    label = g_train.ndata['label'].to(self.device)
                    weight = g_train.ndata['pixel_num'].to(self.device)
                    G = g_train.to(self.device)
                    self.optimizer.zero_grad(set_to_none=True)

                    with amp.autocast("cuda", enabled=self.use_amp):
                    
                        output_1, output_2, output_3 = self.model(G, feature)
                    



                else:
                    if self.is_graphtransformer:
                        graphs = [g.to(self.device) for g in g_train]   # g_train 是 list[graph]
                        self.optimizer.zero_grad(set_to_none=True)

                        with amp.autocast("cuda", enabled=self.use_amp):
                            output_list = self.model(graphs)            # list[(Ni, C)]

                            if self.loss_name == 'ce':
                                loss = 0.0
                                for g, output in zip(graphs, output_list):
                                    ratio = g.ndata['label_ratio'].float().to(self.device)
                                    loss = loss + self.loss(output, ratio)
                                loss = loss / len(graphs)

                            elif self.loss_name == 'splmse':
                                loss = 0.0
                                for g, output in zip(graphs, output_list):
                                    label = g.ndata['label'].long().to(self.device)
                                    label_onehot = F.one_hot(label.to(torch.int64), self.n_class).float()
                                    weight = g.ndata['pixel_num'].to(self.device)
                                    loss = loss + self.loss(output, label, label_onehot, weight, self.n_class)
                                loss = loss / len(graphs)

                            elif self.loss_name == 'splce':
                                loss = 0.0
                                for g, output in zip(graphs, output_list):
                                    label = g.ndata['label'].long().to(self.device)
                                    weight = g.ndata['pixel_num'].to(self.device)
                                    loss = loss + self.loss(output, label, weight, self.n_class)
                                loss = loss / len(graphs)

                    else:
                        G = g_train.to(self.device)
                        self.optimizer.zero_grad()
                        output = self.model(G)

                        label = G.ndata['label'].to(self.device)
                        ratio = G.ndata['label_ratio'].float().to(self.device)
                        weight = G.ndata['pixel_num'].to(self.device)

                        labels = label.long()

                        if self.loss_name == 'ce':
                            loss = self.loss(output, ratio)

                        elif self.loss_name == 'splmse':
                            label_onehot = F.one_hot(label.to(torch.int64), self.n_class).float()
                            loss = self.loss(output, labels, label_onehot, weight, self.n_class)

                        elif self.loss_name == 'splce':
                            loss = self.loss(output, labels, weight, self.n_class)
# graphtransformer旧版train / 普通版train






                self.scaler.scale(loss).backward()#
                loss_arr += [loss.item() * self.accum_steps]   #

                if (batch_idx + 1) % self.accum_steps == 0 or (batch_idx + 1) == len(self.train_data):
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)

                
                if( batch_idx % self.eval_interval == 0 ):
                    print('    loss at batch {}: {}'.format(batch_idx, loss), flush=True)   
                    
            with torch.no_grad(): 
                self.model.eval()
                torch.cuda.empty_cache()
                val_loss = []
                val_acc = []
                print('Validation...')
                
            
                for batch_idx, g_valid in enumerate(self.valid_data):
                    if self.sampler :
                        
                        (input_nodes, seeds, blocks_val) = g_valid
                        feature_val  = blocks_val[0].srcdata['feat'].to(self.device)
                        label_val = blocks_val[-1].dstdata['label'].to(self.device)
                        weight_val = blocks_val[-1].dstdata['pixel_num'].to(self.device)
                        blocks_val = [b.to(torch.device(self.device)) for b in blocks_val]
                        self.optimizer.zero_grad(set_to_none=True)

                        with amp.autocast("cuda", enabled=self.use_amp):
                            output_val = self.model(blocks_val, feature_val) 

                    elif self.multi_scale :
                
                        feature_val  = g_valid.ndata['feat'].to(self.device)
                        label_val = g_valid.ndata['label'].to(self.device)
                        weight_val = g_valid.ndata['pixel_num'].to(self.device)
                        G_val = g_valid.to(self.device)
                        self.optimizer.zero_grad(set_to_none=True)

                        with amp.autocast("cuda", enabled=self.use_amp):
                            output_val_1, output_val_2, output_val_3 = self.model(G_val, feature_val)
                        


 

# graphtransformer旧版valid / 普通版valid
            
                    else:
                        if self.is_graphtransformer:
                            graphs_val = [g.to(self.device) for g in g_valid]   # g_valid 是 list[graph]

                            with amp.autocast("cuda", enabled=self.use_amp):
                                output_val_list = self.model(graphs_val)        # list[(Ni, C)]

                                batch_loss = 0.0

                                for g_one, output_val in zip(graphs_val, output_val_list):
                                    label_val = g_one.ndata['label'].to(self.device)
                                    ratio_val = g_one.ndata['label_ratio'].float().to(self.device)
                                    weight_val = g_one.ndata['pixel_num'].to(self.device)

                                    labels_val = label_val.long()

                                    if self.loss_name == 'ce':
                                        loss_val_i = self.loss(output_val, ratio_val)

                                    elif self.loss_name == 'splmse':
                                        label_val_onehot = F.one_hot(label_val.to(torch.int64), self.n_class).float()
                                        loss_val_i = self.loss(output_val, labels_val, label_val_onehot, weight_val, self.n_class)

                                    elif self.loss_name == 'splce':
                                        loss_val_i = self.loss(output_val, labels_val, weight_val, self.n_class)

                                    batch_loss = batch_loss + loss_val_i

                                    pred = output_val.argmax(dim=1, keepdim=True)
                                    crr = pred.eq(label_val.view_as(pred)).sum().item()
                                    acc = crr / len(pred)
                                    val_acc.append(acc)

                                loss_val = batch_loss / len(graphs_val)

                        else:
                            G_val = g_valid.to(self.device)
                            output_val = self.model(G_val)

                            label_val = G_val.ndata['label'].to(self.device)
                            ratio_val = G_val.ndata['label_ratio'].float().to(self.device)
                            weight_val = G_val.ndata['pixel_num'].to(self.device)

                            labels_val = label_val.long()
#/root/autodl-tmp/uav/SuperpixelGCN-Segmentation-main/SGNN/train.py
                            if self.loss_name == 'ce':
                                loss_val = self.loss(output_val, ratio_val)

                            elif self.loss_name == 'splmse':
                                label_val_onehot = F.one_hot(label_val.to(torch.int64), self.n_class).float()
                                loss_val = self.loss(output_val, labels_val, label_val_onehot, weight_val, self.n_class)

                            elif self.loss_name == 'splce':
                                loss_val = self.loss(output_val, labels_val, weight_val, self.n_class)

                            pred = output_val.argmax(dim=1, keepdim=True)
                            crr = pred.eq(label_val.view_as(pred)).sum().item()
                            acc = crr / len(pred)
                            val_acc.append(acc)

                        val_loss.append(loss_val.item())
# graphtransformer旧版valid / 普通版valid

                  





            print("validation loss : {:.6f}".format( np.mean(val_loss) ))
            print("validation acc : {:.6f}".format( np.mean(val_acc) ))
            val_acc_mean = np.mean(val_acc)
            
            #if val_acc_mean > 0.90:s
            if val_acc_mean > 0.50 and val_acc_mean > best_acc:
                best_acc = val_acc_mean
                acc_path = self.save_dir + "epoch_" + str(epoch+1).zfill(3) + f"_acc_{val_acc_mean:.4f}.pth"
                self.save_model(acc_path)
                print(f"High-acc model saved at epoch {epoch+1}, val_acc={val_acc_mean:.6f}")
            # 写入 TensorBoard
            self.writer.add_scalar('Loss/train', np.mean(loss_arr), epoch)
            self.writer.add_scalar('Loss/val', np.mean(val_loss), epoch)
            self.writer.add_scalar('Accuracy/val', np.mean(val_acc), epoch)
            epoch_time = time.time() - epoch_start_time
            self.writer.add_scalar('Time/epoch_seconds', epoch_time, epoch)

            if self.wandb:
                wandb.log({'train_loss':np.mean(loss_arr),
                           'val_loss':np.mean(val_loss),
                           'val_acc':np.mean(val_acc), 
                           "lr": get_lr(self.optimizer), 
                           'batch':self.batch_size, 
                           'hidden_dim':self.config['hidden_dim'],
                           'out_dim':self.config['out_dim'],
                           'layers':self.config['Layer'],
                          })

            
            
            PATH_ckpt = self.save_dir + "epoch_" + str(epoch+1).zfill(3) + '_ckpt.pth'
            patience = self.patience

            val_loss = np.mean(val_loss)
            
    
            if best is None :
                best = val_loss 
                counter = 0
            else : 
                if best < val_loss:
                    counter += 1
                else :
                    best = val_loss
                    if self.save_best_epoch_pth :
                       self.save_model(PATH_ckpt)
                    counter = 0
                    print("")
                    print("Model saved at epoch : {0:d}, validation loss : {1:.6f}".format(epoch+1,val_loss))
                    
            if counter >= patience :
                stop = True
            if stop:
                print("EarlyStopping Trigger")
                break
            if self.config['learning_rate']['scheduler']:
                self.scheduler.step()
            print("")
            print("")
        self.save_model(self.save_dir+'final.pth')
        total_train_time = time.time() - total_start_time
        self.writer.add_scalar('Time/total_train_seconds', total_train_time, 0)
        print("training completed")
        print("total training time : {:.2f} s".format(total_train_time))
     
        self.writer.flush()
        self.writer.close()

        print("training completed")
        if self.wandb :
            run.finish()
        return True
    
    
    def save_model(self,pth):
        """Save the final model output."""
        if isinstance(self.model, torch.nn.DataParallel):
            torch.save(self.model.module.state_dict(),pth)
        else:
            torch.save(self.model.state_dict(), pth)
def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']
def parse(path):
    with open(path, 'r') as f:
        config = yaml.safe_load(f)
        f.close()
    return config

def main():

    now = int(time.time())
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_yaml','-yml', type=str, default='train_uav.yaml')
    
    


    args = parser.parse_args()
    config_path = f'yml/{args.config_yaml}'    
    config = parse(config_path)
    

    config['data']['checkpoint_dir'] = config['data']['result_dir']+ f'/ckpt_{now}/'
    config['data']['train_id'] = str(now)

    
    if config['sampler']['sampler_true'] :
        sampler_list = config['sampler']['sampler_neighbor']
        print("Use Neighborhood sampler : {}".format(sampler_list))
        
        
        assert len(sampler_list) == int(config['Layer']), "The number of layers is not correlated!!!!"
        

    if wandb is not None and config.get('wandb', False):
        wandb.login()
    os.environ['CUDA_VISIBLE_DEVICES']=str(config['training']['gpu']['id'] )    
    trainer = Trainer(config=config)
    trainer.train()


if __name__ == "__main__":
    main()