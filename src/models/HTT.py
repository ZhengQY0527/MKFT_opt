import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from src.models.Losses import CoordLoss
from src.models.Head import MlpHead, UncertaintyHead
from src.models.img_vit import ViT,timm_ViT
from src.models.img_query_traj import img_query_traj_model
import random
from src.models.my_module.patch_mask import *
class HTT(nn.Module):
    def __init__(self,cfg,input_img_size=64,sample_frame_num=40,device='cpu') : 
        super().__init__()
        self.cfg=cfg
        self.cfg_model=cfg.MODEL
        self.sample_frame_num=sample_frame_num
        self.modalities=getattr(self.cfg_model,'modalities',['rgb', 'loc'])
        self.ignore_depth = getattr(self.cfg_model, 'ignore_depth', False)  
        self.target = getattr(self.cfg_model, 'target', '3d')
        self.traj_dim=3 if self.cfg_model.target=='3d' and (not self.ignore_depth) else 2
        self.use_global=getattr(self.cfg_model, 'use_global', True)
        self.use_odom = getattr(self.cfg_model, 'use_odom', False)
        self.input_img_size=input_img_size
        self.centralize = getattr(self.cfg_model, 'centralize', False)
        self.freeze_backbone=getattr(self.cfg_model, 'freeze_backbone', True)
        self.aleatoric_uncertainty=getattr(self.cfg_model, 'aleatoric_uncertainty', None)
        self.sup_obs=getattr(self.cfg_model, 'sup_obs', False)
        if 'rgb' in self.modalities:
            self.vis_dim= cfg.MODEL.vit.feat_dim
            self.img_patch_size=getattr(cfg.MODEL.vit, 'img_patch_size', 16)
            self.vit_num_heads=getattr(cfg.MODEL.vit, 'vit_num_heads', 6)
            self.vit_num_layers=getattr(cfg.MODEL.vit, 'vit_num_layers', 1)
            self.num_patchs = (input_img_size // self.img_patch_size) ** 2
            self.vit=ViT(in_channels=3, patch_size=self.img_patch_size, emb_size=self.vis_dim, num_heads=8, num_layers=self.vit_num_layers, num_classes=0)
            self.use_roi=getattr(self.cfg_model, 'use_roi', True)
            if self.use_roi:
                self.roi_head=nn.Linear(self.vis_dim, 1)
        if 'loc' in self.modalities:
            self.HTT_encoder_parms=vars(self.cfg_model.HTT_encoder) if hasattr(self.cfg_model, 'HTT_encoder') else dict()
            from src.models.my_module.Temporal.multi_scale_temporal_model import HTT_encoder
            self.traj_model= HTT_encoder(self.HTT_encoder_parms,cfg.device)
            from torch.nn import TransformerEncoder, TransformerEncoderLayer
            self.output_traj_dim=self.HTT_encoder_parms["output_traj_dim"]
            self.encoder_layers = TransformerEncoderLayer(self.output_traj_dim, nhead=1, dropout=0.1)
            self.multi_scale_intersection = TransformerEncoder(self.encoder_layers, 3)
        self.img_query_traj_model_embed_size=getattr(cfg.MODEL.img_query_traj_model, 'embed_size', 256)
        self.img_query_traj_model_num_heads=getattr(cfg.MODEL.img_query_traj_model, 'num_heads', 4)
        self.img_query_traj_model_num_layers=getattr(cfg.MODEL.img_query_traj_model, 'num_layers', 3)
        self.img_query_traj_model_num_forward_expansion=getattr(cfg.MODEL.img_query_traj_model, 'forward_expansion', 256)
        self.img_query_traj_model=img_query_traj_model(self.vis_dim, self.HTT_encoder_parms["output_traj_dim"],self.img_query_traj_model_embed_size
                                                       ,num_heads=4,num_layers=3,dropout=0.1,forward_expansion=self.img_query_traj_model_num_forward_expansion)
        self.pred_len=self.sample_frame_num
        self.emission_p = nn.Linear(self.img_query_traj_model_embed_size, self.traj_dim*self.pred_len)
        self.emission_alpha = UncertaintyHead(self.img_query_traj_model_embed_size, self.pred_len, act_layer=nn.GELU, cfg=self.cfg_model.aleatoric_uncertainty)
        self.mask_tonken_embedding=nn.Parameter(torch.zeros(1), requires_grad=False)
    def forward(self,video,traj,valid_frames,ratios,if_train=True):
        batch_size=traj.size(0)
        device=video.device
        num_ratios=ratios.size(1)
        max_frames=self.sample_frame_num
        traj_dim=self.traj_dim
        if self.training:
            if self.cfg_model.use_random_mask==False:
                traj_mask_o,traj_mask_u,last_observed_frame_id=get_masks_ratios(self.cfg, ratios,batch_size,max_frames,valid_frames,traj_dim,device)
                vis_mask_o,vis_mask_u,last_observed_frame_id=get_masks_ratios(self.cfg, ratios,batch_size,max_frames,valid_frames,self.vis_dim,device)
        else:
            traj_mask_o,traj_mask_u,last_observed_frame_id=get_masks_ratios(self.cfg, ratios,batch_size,max_frames,valid_frames,traj_dim,device)
            vis_mask_o,vis_mask_u,last_observed_frame_id=get_masks_ratios(self.cfg, ratios,batch_size,max_frames,valid_frames,self.vis_dim,device
        vis_feat, traj_feat=None,None
        if 'rgb' in self.modalities:
            first_img=video[:, :, 0:1, :, :]
            vis_feat=self._process_first_img(first_img,num_ratios)
            vis_feat=self.vit(vis_feat)
            if if_train:
                if self.use_roi:
                    ids = self.roi_head(vis_feat).squeeze(2)
                    gumbel_noise = torch.rand_like(ids).log().log()
                    ids = F.softmax((ids + gumbel_noise) / 1.0, dim=1)
                    _, index = torch.max(ids, dim=1)
                    vis_feat = vis_feat[torch.arange(vis_feat.size(0)), index]
                    vis_feat = vis_feat.unsqueeze(1)
        if 'loc' in self.modalities:
            traj_feat = self._process_trajs(traj, traj_mask_o,num_ratios,self.mask_tonken_embedding)
            decoder_input = self.traj_model(traj_feat)
            decoder_input = decoder_input.permute(1, 0, 2)
            decoder_input=self.multi_scale_intersection(decoder_input)
            decoder_input = decoder_input.permute(1, 0, 2)
        multi_traj_output=self.img_query_traj_model(vis_feat,decoder_input)
        z=multi_traj_output
        p=self.emission_p(z)
        p=rearrange(p, 'b t (d p) -> b t p d', p=self.pred_len, d=self.traj_dim, b=batch_size*num_ratios)
        alpha=None
        if self.aleatoric_uncertainty:
            alpha=self.emission_alpha(z)
            alpha=rearrange(alpha, 'b t (d p) -> b t p d',p=self.pred_len, d=2, b=batch_size*num_ratios)
        output_predict,output_observed=self.gather_result(p, alpha, valid_frames,last_observed_frame_id,ratios,self.sup_obs)
        return output_predict,output_observed,None,None
    def _process_first_img(self,imgs,num_ratios):
        imgs=imgs[:,None,:,:,:,:]
        imgs=imgs.repeat(1, num_ratios, 1, 1,1,1)
        imgs=rearrange(imgs, 'b n c t h w -> (b n) c t h w')
        imgs=rearrange(imgs, 'b c t h w -> (b t) c h w')
        return imgs 
    def _process_videos(self,video, vis_mask_o, num_ratios):
        videos=video[:,None,:,:,:,:]
        videos=videos.repeat(1, num_ratios, 1, 1,1,1)
        videos=rearrange(videos, 'b n c t h w -> (b n) c t h w')
        batchsize=videos.size(0)
        sample_frame_num=videos.size(2)
        videos =rearrange(videos,'b c t h w -> (b t) c h w')
        if self.backbone_name in ['vit/b16-224', 'resnet18']:
            rgb_feat = self.frame_embed(videos)
            rgb_feat = rearrange(rgb_feat, '(b t) d -> b t d', b=batchsize, t=sample_frame_num)
        else:
            rgb_feat = self.depth_encoder(videos)
            rgb_observed_depth = self.depth_decoder(rgb_feat)[("disp", 0)]
            rgb_observed_depth_feat = torch.flatten(rgb_observed_depth, start_dim=1)
            rgb_observed_depth_feat = self.mlp_depth_feature(rgb_observed_depth_feat)
            rgb_observed_depth_feat = rearrange(rgb_observed_depth_feat, '(b t) d -> b t d', b=batchsize, t=sample_frame_num)
            rgb_feat=rgb_observed_depth_feat
        rgb_feat=rgb_feat*vis_mask_o
        return rgb_feat
    def _process_trajs(self, traj, traj_mask_o,num_ratios,mask_tonken_embedding):
        traj_input_dim=traj.size(-1)
        trajs=traj[:,None,:,:]
        trajs=trajs.repeat(1,num_ratios,1,1)
        trajs = rearrange(trajs,'b n t d -> (b n) t d ')
        observed_trajs = traj_mask_o * trajs + (1 - traj_mask_o) * mask_tonken_embedding
        return observed_trajs
    def gather_result(self, p, alpha,valid_frames, last_observed_frame_id,ratios,sup_obs):
        batch_size=ratios.size(0)
        N=ratios.size(1)
        patch_num=p.size(1)
        output_predict=[[dict() for _ in range(patch_num)] for _ in range (batch_size)]
        output_observed=[[dict() for _ in range(patch_num)] for _ in range (batch_size)] if sup_obs else None
        for B_id in range(batch_size):
            for patch_id in range(patch_num):
                for N_id in range(N):
                    ratio_string='{:.1f}'.format(float(ratios[B_id, N_id]))
                    pos=B_id*N+N_id
                    per_observed_result=dict()
                    if sup_obs:
                        per_observed_result['traj']=p[pos,patch_id,0:last_observed_frame_id[B_id,N_id]+1,:]
                        if alpha is not None:
                            per_observed_result['unct']=alpha[pos,patch_id,0:last_observed_frame_id[B_id,N_id]+1,:]
                        else:
                            per_observed_result['unct']=None
                    per_predict_result=dict()
                    per_predict_result['traj']=p[pos,patch_id,last_observed_frame_id[B_id,N_id]+1:valid_frames[B_id], :]
                    if alpha is not None:
                        per_predict_result['unct']=alpha[pos,patch_id,last_observed_frame_id[B_id,N_id]+1:valid_frames[B_id], :]
                    else:
                        per_predict_result['unct']=None
                    if sup_obs:
                        output_observed[B_id][patch_id][ratio_string]=per_observed_result
                    output_predict[B_id][patch_id][ratio_string]=per_predict_result
        return output_predict,output_observed
