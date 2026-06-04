import pandas as pd 
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
import numpy as np

class CustomLoss():
    def __init__(self,loss_name, pred=None,label=None,labels=None,superpixel_w=None,n_classes=None):
        self.loss_name = loss_name

    def select_loss(self):
        if self.loss_name == 'ce' :
            return nn.CrossEntropyLoss()
        elif self.loss_name == 'wce' : 
            return class_weighted_loss()
        elif self.loss_name == 'splce' :
            return superpixel_penalty_loss()
        elif self.loss_name == 'tvs' :
            return Tversky_loss()
        elif self.loss_name == 'splmse':
            return weighted_loss_mse()
        elif self.loss_name == 'splceclass':
            return superpixel_penalty_loss()
        


####

class superpixel_penalty_loss(nn.Module):#label-仿照论文-用像素数量作为权重-已知最牛逼
    def __init__(self):
        super().__init__()

    def forward(self, pred, label, superpixel_w, n_classes):

        criterion = nn.CrossEntropyLoss()
        loss = criterion(pred, label)
      
        loss = torch.mean(loss)

        return loss
####

 
    
    
    
class Tversky_loss(nn.Module):
    def __init__(self):
        super().__init__()

        pass
    def forward(self, pred, label, superpixel_w, n_classes):
        
        cal = 'train'
        Tversky = 0
        for indexs in range(n_classes):
            Tversky += tversky_loss(pred, label, index = indexs)

            if cal == 'val':   
                print('class:', indexs,'loss:', tversky_loss(pred, label, index = indexs))
        return 1 - Tversky/n_classes  
        
def tversky_loss(targets, inputs, index):
    alpha = 0.5
    beta = 0.5 
    smooth=1
    #comment out if your model contains a sigmoid or equivalent activation layer
    #print(inputs.size(), targets.size())
    targets = F.softmax(targets)  
    #print(inputs.size(), targets.size())
    
    inputs = inputs[:,index]
    targets = targets[:,index]

   

    inputs = inputs.view(-1)
    targets = targets.view(-1)
    #print(inputs.shape, targets.shape)

    #True Positives, False Positives & False Negatives
    TP = (inputs * targets).sum()    
    FP = ((1-targets) * inputs).sum()
    FN = (targets * (1-inputs)).sum()

    Tversky = (TP + smooth) / (TP + alpha*FP + beta*FN + smooth)  

    return Tversky      