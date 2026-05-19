import sys
sys.path.append('src/models/my_module/Temporal')
import torch
import numpy
import torch.nn as nn
import sys
import torch
import torch
import torch.nn as nn
import numpy as np
from src.models.my_module.Temporal.HTT_encoder_Block_layer import *
class HTT_encoder(nn.Module):
    def __init__(self,configs,devive):
        super(HTT_encoder, self).__init__()
        self.configs = configs
        self.device = devive
        patch_size_list=numpy.tile(numpy.array(self.configs["patch_size_list"]), (self.configs["layer_nums"], 1))
        self.configs["patch_size_list"] = patch_size_list
        self.layer_nums = self.configs["layer_nums"]  
        self.num_nodes = self.configs["num_nodes"]  
        self.seq_len = self.configs["seq_len"]  
        self.num_experts_list = self.configs["num_experts_list"]  
        self.patch_size_list = self.configs["patch_size_list"]  
        self.d_model = self.configs["d_model"]  
        self.d_ff = self.configs["d_ff"]  
        self.residual_connection = self.configs["residual_connection"]
        self.output_traj_dim=self.configs["output_traj_dim"]
        self.layer_lists = nn.ModuleList()
        for num in range(self.layer_nums):
            self.layer_lists.append(
                HTT_encoder_Block(self.seq_len, self.num_experts_list, self.device,
                    num_nodes=self.num_nodes, patch_size=self.patch_size_list[num], 
                    d_model=self.d_model, d_ff=self.d_ff, layer_number=num + 1, residual_connection=self.residual_connection))
        self.ouput_head=nn.Linear( self.num_nodes*self.seq_len,self.output_traj_dim)
    def forward(self, x):  
        x=x.permute(0,2,1)     
        for layer in self.layer_lists:
            if layer == self.layer_lists[-1]:
                out, decoder_input = layer(x)  
            else:
                out, _ = layer(x)  
        out=out.permute(0,2,1)     
        decoder_input=decoder_input.view(decoder_input.size(0),decoder_input.size(1),-1)  
        decoder_input_=self.ouput_head(decoder_input)  
        return decoder_input_  
class HTT_encoder_Block(nn.Module): 
    def __init__(self, input_size, num_experts, device, num_nodes=1, d_model=32, d_ff=64, dynamic=False,
                 patch_size=[8, 6, 4, 2], layer_number=1, residual_connection=1):
        super(HTT_encoder_Block, self).__init__()
        self.num_experts = num_experts  
        self.input_size = input_size  
        self.experts = nn.ModuleList()
        for patch in patch_size:  
            patch_nums = int(input_size / patch)
            self.experts.append(HTT_encoder_Block_Layer(device=device, d_model=d_model, d_ff=d_ff,
                                      dynamic=dynamic, num_nodes=num_nodes, patch_nums=patch_nums,
                                      patch_size=patch, layer_number=layer_number))
        self.experts_weight = nn.Parameter(torch.ones(num_experts), requires_grad=True)
        self.residual_connection = residual_connection
    def seasonality_and_trend_decompose(self, x):
        x = x[:, :, :, 0]
        _, trend = self.trend_model(x)
        seasonality, _ = self.seasonality_model(x)
        return x + seasonality + trend
    def combine(self, expert_outputs): 
        expert_outputs = torch.stack(expert_outputs, dim=-1) 
        expert_outputs = expert_outputs * self.experts_weight 
        output = expert_outputs.sum(dim=-1) 
        return output   
    def forward(self, x ): 
        expert_outputs = [self.experts[i](x) for i in range(self.num_experts)]  
        output = self.combine(expert_outputs) 
        decoder_input = torch.stack(expert_outputs, dim=0)  
        decoder_input = decoder_input.permute(1, 0, 2, 3)  
        if self.residual_connection:
            output = output + x  
        return output,decoder_input  