import torch.nn.functional as F
import torch
import torch.nn as nn
from abc import abstractmethod, ABC
from torch import Tensor, nn
class LearnedCoordLoss(nn.Module):
    def __init__(self,cfg_train_loss, s: nn.Parameter): 
        super().__init__()
        if cfg_train_loss.function == 'MSE':
            self.coord_loss = nn.MSELoss(reduction='none')
        elif cfg_train_loss.function == 'Huber':
            self.coord_loss = nn.HuberLoss(reduction='none', delta=getattr(cfg_train_loss, 'delta', 1.0))
        self.tau = getattr(cfg_train_loss, 'tau', 0.1)
        self.robust_weighing = getattr(cfg_train_loss, 'robust_weighing', False)
        self.scale = getattr(cfg_train_loss, 'scale', 1.0) 
        self._s = s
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
            for n, (ratio,output_predict_ij) in enumerate(output_predict_i.items()): 
                traj_predict_ij=output_predict_ij['traj']  
                alpha_predict_ij=output_predict_ij['unct']  
                traj_dim=traj_predict_ij.size(-1)  
                traj_predict_ij_gt=traj_gt_i[(valid_frame_num_i-1)-len(traj_predict_ij)+1: , :traj_dim]  
                predict_frame_num=traj_predict_ij.size(0)  
                predict_avg_loss+=self.compute_loss(traj_predict_ij,alpha_predict_ij, traj_predict_ij_gt,weights[(valid_frame_num_i-1)-len(traj_predict_ij)+1:]) 
                if output_observed is not None:
                    output_observed_ij=output_observed[b][ratio] 
                    traj_observed_ij=output_observed_ij['traj']  
                    alpha_observed_ij=output_observed_ij['unct']  
                    traj_observed_ij_gt=traj_gt_i[:(valid_frame_num_i-1)-len(traj_predict_ij)+1 , :traj_dim]  
                    obs_avg_loss+=self.compute_loss(traj_observed_ij,alpha_observed_ij, traj_observed_ij_gt ,weights[:(valid_frame_num_i-1)-len(traj_predict_ij)+1]) 
                cnt += 1  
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
    def weight_loss(self, loss: Tensor) -> Tensor:
        return torch.exp(-self._s) * loss + 0.5 * self._s
class MultitaskMnistLoss(ABC):
    def __init__(self, enabled_tasks: [bool], loss_funcs: [nn.Module]):
        super().__init__()
        assert len(enabled_tasks) == len(loss_funcs), f'enabled_tasks={enabled_tasks}, loss_funcs={loss_funcs}'
        self._enabled_tasks = enabled_tasks  
        self._loss_funcs = loss_funcs  
    def __call__(self, outputs: [Tensor], labels: [Tensor],other_args: [Tensor]):
        assert len(outputs) == len(self._enabled_tasks) == len(self._loss_funcs)
        raw_losses = []
        for enabled, loss_func, output,label,other_arg in zip(self._enabled_tasks, self._loss_funcs, outputs,labels,other_args):
            if enabled:
                output_predict,output_observed= output
                traj=label
                frame_num=other_arg
                loss = loss_func(output_predict,output_observed,frame_num,traj)['total_loss']
            else:
                loss = torch.tensor([0.0], device=output.device)
            raw_losses.append(loss)
        weighted_losses = [loss_func.weight_loss(raw_loss) for loss_func, raw_loss in zip(self._loss_funcs, raw_losses)]
        total_loss = weighted_losses[0] + weighted_losses[1] 
        Total_loss = {}
        Total_loss['total_loss']=total_loss
        return Total_loss, (raw_losses[0], raw_losses[1])  
def get_learned_loss_func(cfg,enabled_tasks: [bool], ses: [nn.Parameter]):
    task_1_loss_func = LearnedCoordLoss(cfg.TRAIN.loss,ses[0])
    task_2_loss_func = LearnedCoordLoss(cfg.TRAIN.loss,ses[1])
    return MultitaskMnistLoss(enabled_tasks, [task_1_loss_func, task_2_loss_func])