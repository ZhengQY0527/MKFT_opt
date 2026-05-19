import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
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
