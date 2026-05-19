import torch.nn.functional as F
import torch
import torch.nn as nn
class CoordLoss(nn.Module): 
    def __init__(self,cfg_train_loss):
        super().__init__()
        if cfg_train_loss.function == 'MSE':
            self.coord_loss = nn.MSELoss(reduction='none')
        elif cfg_train_loss.function == 'Huber':
            self.coord_loss = nn.HuberLoss(reduction='none', delta=getattr(cfg_train_loss, 'delta', 1.0))
        self.tau = getattr(cfg_train_loss, 'tau', 0.1)
        self.robust_weighing = getattr(cfg_train_loss, 'robust_weighing', False)
        self.scale = getattr(cfg_train_loss, 'scale', 1.0) 
    def get_robust_weights(self, z_values, tau=0.1):
        diffs = torch.cat([torch.tensor([0.0]).to(z_values.device), torch.abs(torch.diff(z_values))])
        horizon = z_values.size(0)
        weights = horizon * F.softmax(-diffs / tau, dim=-1)
        return weights
    def compute_loss(self, traj_ij_inference,alpha_ij_inference, traj_ij_gt,weights): 
        loss=self.coord_loss(traj_ij_inference,traj_ij_gt) 
        if alpha_ij_inference is not None:
            beta_1 = torch.exp(-alpha_ij_inference).to(loss.device) 
            beta_2 = alpha_ij_inference.to(loss.device)   
            if alpha_ij_inference.size(-1) in [1, 3]:   
                loss = beta_1 * loss + beta_2   
            elif alpha_ij_inference.size(-1) == 2:  
                loss_xy = beta_1[:, 0:1] * loss[:, :-1] + beta_2[:, 0:1]  
                loss_z = (beta_1[:, 1:2] * loss[:, -1:] + beta_2[:, 1:2]) * weights.unsqueeze(-1) 
                loss = torch.cat([loss_xy, loss_z], dim=-1)    
        loss = torch.mean(torch.sum(loss, dim=-1))
        return loss  
    def forward(self, output_predict,output_observed,frame_num,traj):
                predict_avg_loss, obs_avg_loss, cnt = 0, 0, 0
        for b, output_predict_i in enumerate(output_predict): 
            traj_gt_i=traj[b, :frame_num[b]]  
            valid_frame_num_i=frame_num[b]  
            weights = self.get_robust_weights(traj_gt_i[:valid_frame_num_i, 2], tau=self.tau) if self.robust_weighing and traj_gt_i.size(-1) == 3 else torch.ones((valid_frame_num_i)).to(traj_gt_i.device)
            min_predict_loss=torch.tensor(100000.0).to(traj_gt_i.device)
            this_sample_predict_loss=torch.tensor(0.0).to(traj_gt_i.device)
            this_sample_observed_loss=torch.tensor(0.0).to(traj_gt_i.device)
            for k, output_predict_ik in enumerate(output_predict_i): 
                for j, (ratio,output_predict_ijk) in enumerate(output_predict_ik.items()): 
                    traj_predict_ijk=output_predict_ijk['traj']  
                    alpha_predict_ijk=output_predict_ijk['unct']  
                    traj_dim=traj_predict_ijk.size(-1)  
                    traj_predict_ij_gt=traj_gt_i[(valid_frame_num_i-1)-len(traj_predict_ijk)+1: , :traj_dim]  
                    predict_frame_num=traj_predict_ijk.size(0)  
                    this_patch_predict_loss=self.compute_loss(traj_predict_ijk,alpha_predict_ijk, traj_predict_ij_gt,weights[(valid_frame_num_i-1)-len(traj_predict_ijk)+1:]) 
                    if output_observed is not None:
                        output_observed_ij=output_observed[b][k][ratio] 
                        traj_observed_ij=output_observed_ij['traj']  
                        alpha_observed_ij=output_observed_ij['unct']  
                        traj_observed_ij_gt=traj_gt_i[:(valid_frame_num_i-1)-len(traj_predict_ijk)+1 , :traj_dim]  
                        this_patch_observed_loss=self.compute_loss(traj_observed_ij,alpha_observed_ij, traj_observed_ij_gt,weights[:(valid_frame_num_i-1)-len(traj_predict_ijk)+1]) 
                    if this_patch_predict_loss<min_predict_loss:
                        min_predict_loss=this_patch_predict_loss
                        this_sample_predict_loss=this_patch_predict_loss
                        this_sample_observed_loss=this_patch_observed_loss
            cnt += 1  
            predict_avg_loss+=this_sample_predict_loss
            obs_avg_loss+=this_sample_observed_loss
        predict_avg_loss /= cnt  
        total_loss=predict_avg_loss
        loss_out={'total_loss':total_loss,'predict_avg_loss':predict_avg_loss}
        if output_observed is not None:
            obs_avg_loss /= cnt
            total_loss+=obs_avg_loss
            loss_out.update({
                'total_loss':total_loss,
                'obs_avg_loss':obs_avg_loss}
            )
        for k, v in loss_out.items():
            loss_out[k] = v * self.scale
        return loss_out
