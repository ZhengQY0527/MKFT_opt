import torch
import torch.nn as nn
from torchvision import models
from torch.hub import load_state_dict_from_url
import timm
import math
from functools import reduce
from operator import mul
import numpy as np
import os, sys
from src.models.layer import *
class FullyConvResNet(models.ResNet):
    def __init__(self, base='resnet18', img_size=64, pretrained=False, **kwargs):
        super().__init__(block=models.resnet.BasicBlock, layers=[2, 2, 2, 2], num_classes=1000, **kwargs)
        if pretrained:
            state_dict = load_state_dict_from_url(models.resnet.model_urls[base])
            self.load_state_dict(state_dict)
        dim = float(img_size)
        for n in range(5):
            dim = np.ceil(dim / 2.0)
        self.num_features = int((16 * 32) * dim ** 2)
    def forward_features(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = torch.flatten(x, start_dim=1)
        return x
class FrameEmbedding(nn.Module):
    def __init__(self, cfg, input_size=224):
        super(FrameEmbedding, self).__init__()
        self.input_size = input_size
        self.embed_dim = cfg.feat_dim
        self.freeze_backbone = getattr(cfg, 'freeze_backbone', False)
        self.backbone_name = cfg.backbone
        self.vpt = None
        if hasattr(cfg, 'vpt'):
            self.freeze_backbone = True
            self.vpt = getattr(cfg, 'vpt')
        if self.backbone_name == 'vit/b16-224':
            self.backbone = timm.create_model('vit_base_patch16_224', img_size=self.input_size, pretrained=True,
                                              num_classes=0)
        elif self.backbone_name == 'resnet18':
            img_size = self.input_size + 2 * self.vpt['num_tokens'] if self.vpt else self.input_size
            pretrained = True if self.vpt else False
            self.backbone = FullyConvResNet('resnet18', img_size=img_size, pretrained=pretrained)
        else:
            print("backbone不存在")
            self.backbone=None
        if self.backbone:
            if self.freeze_backbone:
                for name, param in self.backbone.named_parameters():
                    param.requires_grad = False
            if self.vpt and self.backbone_name == 'vit/b16-224':
                self.prompt_proj = nn.Identity()
                self.prompt_dropout = nn.Dropout(self.vpt['dropout'])
                self.prompt_embeddings = nn.Parameter(torch.zeros(1, self.vpt['prompt_len'], self.vpt['prompt_dim']))
                val = math.sqrt(
                    6. / float(3 * reduce(mul, self.backbone.patch_embed.patch_size, 1) + self.vpt['prompt_dim']))
                nn.init.uniform_(self.prompt_embeddings.data, -val, val)
            if self.vpt and self.backbone_name == 'resnet18':
                self.prompt_norm = nn.Identity()
                self.prompt_embeddings_tb = nn.Parameter(torch.zeros(
                    1, 3, 2 * self.vpt['num_tokens'],
                        input_size + 2 * self.vpt['num_tokens']
                ))
                self.prompt_embeddings_lr = nn.Parameter(torch.zeros(
                    1, 3, input_size, 2 * self.vpt['num_tokens']
                ))
                nn.init.normal_(self.prompt_embeddings_tb.data)
                nn.init.normal_(self.prompt_embeddings_lr.data)
            self.mlp = Mlp(self.backbone.num_features, hidden_features=512, out_features=self.embed_dim)
    def _pos_embed(self, x):
        x = torch.cat((self.backbone.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = x + self.backbone.pos_embed
        return self.backbone.pos_drop(x)
    def incorporate_vit_prompt(self, x):
        B = x.shape[0]
        x = self.backbone.patch_embed(x)
        x = self._pos_embed(x)
        x = torch.cat((
            x[:, :1, :],
            self.prompt_dropout(self.prompt_proj(self.prompt_embeddings).expand(B, -1, -1)),
            x[:, 1:, :]
        ), dim=1)
        return x
    def incorporate_conv_prompt(self, x):
        B = x.shape[0]
        prompt_emb_lr = self.prompt_norm(
            self.prompt_embeddings_lr).expand(B, -1, -1, -1)
        prompt_emb_tb = self.prompt_norm(
            self.prompt_embeddings_tb).expand(B, -1, -1, -1)
        x = torch.cat((
            prompt_emb_lr[:, :, :, :self.vpt['num_tokens']],
            x, prompt_emb_lr[:, :, :, self.vpt['num_tokens']:]
        ), dim=-1)
        x = torch.cat((
            prompt_emb_tb[:, :, :self.vpt['num_tokens'], :],
            x, prompt_emb_tb[:, :, self.vpt['num_tokens']:, :]
        ), dim=-2)
        return x
    def forward(self, x):
        if self.vpt and self.backbone_name == 'vit/b16-224':
            x = self.incorporate_vit_prompt(x)
            x = self.backbone.blocks(x)
            x = self.backbone.norm(x)
            x = x[:, 0]
        elif self.vpt and self.backbone_name == 'resnet18':
            x = self.incorporate_conv_prompt(x)
            x = self.backbone.forward_features(x) 
        else:
            x = self.backbone.forward_features(x)
        x = self.mlp(x)
        return x