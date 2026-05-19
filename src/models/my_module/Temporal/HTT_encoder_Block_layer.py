import math
import torch
import torch.nn as nn
from torch.nn import init
import time
import torch.nn.functional as F
from src.models.my_module.Temporal.G_attention import *
from src.models.my_module.Temporal.L_attention import *
class HTT_encoder_Block_Layer(nn.Module): 
    def __init__(self, device, d_model, d_ff, num_nodes, patch_nums, patch_size, dynamic, layer_number):
        super(HTT_encoder_Block_Layer, self).__init__()
        self.device = device
        self.d_model = d_model
        self.num_nodes = num_nodes
        self.dynamic = dynamic
        self.patch_nums = patch_nums
        self.patch_size = patch_size
        self.layer_number = layer_number
        self.stride = patch_size
        self.W_embedding = nn.Linear(self.patch_size, self.d_model)
        self.intra_d_model=d_ff
        self.Loc_fine_feature_extractor=Loc_fine_feature_extractor(self.d_model, self.intra_d_model)
        self.W_pos = positional_encoding(pe='zeros', learn_pe=True, q_len=self.patch_nums, d_model=self.d_model)
        n_heads = 4
        d_k = self.d_model // n_heads
        d_v = self.d_model // n_heads
        self.inter_d_model=d_ff
        res_attention=True
        n_layers=1
        attn_dropout=0.
        dropout=0.
        self.Glb_coarse_feature_extractor=Glb_coarse_feature_extractor(self.patch_nums, self.d_model, n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm='BatchNorm', attn_dropout=attn_dropout, dropout=dropout,
                                   pre_norm=False, activation="gelu", res_attention=res_attention, n_layers=n_layers, store_attn=False)
        self.d_ff = d_ff
        self.dropout = nn.Dropout(0.1)
        self.ff = nn.Sequential(nn.Linear(self.d_model, self.d_ff, bias=True),
                                nn.GELU(),
                                nn.Dropout(0.2),
                                nn.Linear(self.d_ff, self.d_model, bias=True))
        self.linear_back = nn.Linear(self.d_model, self.patch_size)
    def forward(self, x): 
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)        
        x = self.W_embedding(x)    
        x_intra = x.view(x.size(0)*x.size(1)*x.size(2), x.size(3))  
        L_out = self.Loc_fine_feature_extractor(x_intra)  
        L_out = L_out.view(x.size(0), x.size(1), x.size(2), x.size(3))  
        b, nvar, patch_num, dim = x.shape
        x2 = torch.reshape(x, (x.shape[0]*x.shape[1],x.shape[2],x.shape[3])) 
        x2 = self.dropout(x2 + self.W_pos)  
        G_out = self.Glb_coarse_feature_extractor(x2)   
        G_out = torch.reshape(G_out, (b, nvar, G_out.shape[-2], G_out.shape[-1])) 
        out= L_out+G_out
        out = self.dropout(out)
        out = self.ff(out) + out  
        out = self.linear_back(out)  
        out = out.view(out.size(0),out.size(1),-1)  
        return out  
class CustomLinear(nn.Module):
    def __init__(self, factorized):
        super(CustomLinear, self).__init__()
        self.factorized = factorized
    def forward(self, input, weights, biases):
        if self.factorized:
            return torch.matmul(input.unsqueeze(3), weights).squeeze(3) + biases
        else:
            return torch.matmul(input, weights) + biases
class Loc_fine_feature_extractor(nn.Module): 
    def __init__(self, d_model, intra_d_model):
        super(Loc_fine_feature_extractor, self).__init__()
        hidden_features = intra_d_model
        self.project = nn.Sequential(
            nn.Linear(d_model, intra_d_model),
            nn.Linear(intra_d_model, d_model)
        )
        self.project_dft = nn.Sequential(
            nn.Linear(2*d_model, intra_d_model),
            nn.Linear(intra_d_model, d_model)
        )
    def forward(self, x): 
        dft_feature = torch.fft.fft(x, dim=1)
        amplitude = torch.abs(dft_feature)
        phase = torch.angle(dft_feature)
        features = torch.cat([amplitude, phase], dim=1)  
        x1= self.project(x) 
        x2 = self.project_dft(features)  
        x = F.gelu(x2) * x1
        return x  
