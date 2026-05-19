import torch
from torch import nn
from einops import rearrange
import random
class PatchCB():
    def __init__(self, patch_len, stride ):
        self.patch_len = patch_len
        self.stride = stride
    def before_forward(self): self.set_patch()
    def set_patch(self):
                xb_patch, num_patch = create_patch(self.xb, self.patch_len, self.stride)
        self.learner.xb = xb_patch
class PatchMaskCB():
    def __init__(self, patch_len, stride, mask_ratio,
                        mask_when_pred:bool=False):
                self.patch_len = patch_len
        self.stride = stride
        self.mask_ratio = mask_ratio        
    def before_fit(self):
        self.learner.loss_func = self._loss        
        device = self.learner.device       
    def before_forward(self): self.patch_masking()
    def patch_masking(self):
                xb_patch, num_patch = create_patch(self.xb, self.patch_len, self.stride)
        xb_mask, _, self.mask, _ = random_masking(xb_patch, self.mask_ratio)
        self.mask = self.mask.bool()
        self.learner.xb = xb_mask
        self.learner.yb = xb_patch
    def _loss(self, preds, target):        
                loss = (preds - target) ** 2
        loss = loss.mean(dim=-1)
        loss = (loss * self.mask).sum() / self.mask.sum()
        return loss
def create_patch(xb, patch_len, stride):
        seq_len = xb.shape[1]
    num_patch = (max(seq_len, patch_len)-patch_len) // stride + 1
    tgt_len = patch_len  + stride*(num_patch-1)
    s_begin = seq_len - tgt_len
    xb = xb[:, s_begin:, :]
    xb = xb.unfold(dimension=1, size=patch_len, step=stride)
    return xb, num_patch
class Patch(nn.Module):
    def __init__(self,seq_len, patch_len, stride):
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        self.num_patch = (max(seq_len, patch_len)-patch_len) // stride + 1
        tgt_len = patch_len  + stride*(self.num_patch-1)
        self.s_begin = seq_len - tgt_len
    def forward(self, x):
                x = x[:, self.s_begin:, :]
        x = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        return x
def random_masking(xb, mask_ratio):
    bs, L, nvars, D = xb.shape
    x = xb.clone()
    len_keep = int(L * (1 - mask_ratio))
    noise = torch.rand(bs, L, nvars,device=xb.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :len_keep, :]
    x_kept = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, 1, D))
    x_removed = torch.zeros(bs, L-len_keep, nvars, D, device=xb.device)
    x_ = torch.cat([x_kept, x_removed], dim=1)
    x_masked = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1,1,1,D))
    mask = torch.ones([bs, L, nvars], device=x.device)
    mask[:, :len_keep, :] = 0
    mask = torch.gather(mask, dim=1, index=ids_restore)
    return x_masked, x_kept, mask, ids_restore
def random_masking_3D(xb, mask_ratio):
    bs, L, D = xb.shape
    x = xb.clone()
    len_keep = int(L * (1 - mask_ratio))
    noise = torch.rand(bs, L, device=xb.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :len_keep]
    x_kept = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
    x_removed = torch.zeros(bs, L-len_keep, D, device=xb.device)
    x_ = torch.cat([x_kept, x_removed], dim=1)
    x_masked = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1,1,D))
    mask = torch.ones([bs, L], device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, dim=1, index=ids_restore)
    return x_masked, x_kept, mask, ids_restore
def get_random_masks_ratios_perdim2(cfg,ratios,batch_size, max_frames, valid_frames, dim, device):
                num_ratios = ratios.size(1)
        mask_o = torch.zeros((batch_size, num_ratios, max_frames,dim)).to(device, non_blocking=True)
        last_frames = torch.zeros((batch_size, num_ratios)).long()
        for b in range(batch_size):
            num_full = int(valid_frames[b])
            num_obs = torch.floor(num_full * ratios[b]).to(torch.long)
            last_frames[b] = num_obs - 1
            for i, n_o in enumerate(num_obs):
                if random.random()<cfg.MODEL.random_mask_prob:
                    L, nvars= max_frames, dim
                    len_keep = n_o
                    noise = torch.rand(L, nvars,device=device)
                    ids_shuffle = torch.argsort(noise, dim=0)
                    ids_restore = torch.argsort(ids_shuffle, dim=0)
                    mask = torch.zeros([L, nvars], device=device)
                    mask[:len_keep, :] = 1
                    mask = torch.gather(mask, dim=0, index=ids_restore)
                    mask_o[b, i, :, :] = mask
                else:
                    mask_o[b, i, :n_o, :] = 1
        mask_o=rearrange(mask_o, 'b n t d -> (b n) t d')
        return mask_o,None,last_frames
def get_random_masks_ratios_perdim(cfg,ratios,batch_size, max_frames, valid_frames, dim, device):
                num_ratios = ratios.size(1)
        mask_o = torch.zeros((batch_size, num_ratios, max_frames,dim)).to(device, non_blocking=True)
        last_frames = torch.zeros((batch_size, num_ratios)).long()
        for b in range(batch_size):
            num_full = int(valid_frames[b])
            num_obs = torch.floor(num_full * ratios[b]).to(torch.long)
            last_frames[b] = num_obs - 1
            for i, n_o in enumerate(num_obs):
                if random.random()<cfg.MODEL.random_mask_prob:
                    for dim_id in range(dim):
                        mask_o[b, i, torch.randperm(num_full,device=mask_o.device)[:n_o],dim_id] = 1
                else:
                    mask_o[b, i, :n_o, :] = 1
        mask_o=rearrange(mask_o, 'b n t d -> (b n) t d')
        return mask_o,None,last_frames
def get_random_masks_ratios(cfg,ratios,batch_size, max_frames, valid_frames, dim, device):
                num_ratios = ratios.size(1)
        mask_o = torch.zeros((batch_size, num_ratios, max_frames,dim)).to(device, non_blocking=True)
        last_frames = torch.zeros((batch_size, num_ratios)).long()
        for b in range(batch_size):
            num_full = int(valid_frames[b])
            num_obs = torch.floor(num_full * ratios[b]).to(torch.long)
            last_frames[b] = num_obs - 1
            for i, n_o in enumerate(num_obs):
                if random.random()<cfg.MODEL.random_mask_prob:
                    mask_o[b, i, torch.randperm(num_full,device=mask_o.device)[:n_o],:] = 1
                else:
                    mask_o[b, i, :n_o, :] = 1
        mask_o=rearrange(mask_o, 'b n t d -> (b n) t d')
        return mask_o,None,last_frames
def get_masks_ratios(cfg,ratios,batch_size, max_frames, valid_frames, dim, device):
                num_ratios = ratios.size(1)
        mask_o = torch.zeros((batch_size, num_ratios, max_frames,dim)).to(device, non_blocking=True)
        last_frames = torch.zeros((batch_size, num_ratios)).long()
        for b in range(batch_size):
            num_full = int(valid_frames[b])
            num_obs = torch.floor(num_full * ratios[b]).to(torch.long)
            last_frames[b] = num_obs - 1
            for i, n_o in enumerate(num_obs):
                mask_o[b, i, :n_o, :] = 1
        mask_o=rearrange(mask_o, 'b n t d -> (b n) t d')
        return mask_o,None,last_frames
if __name__ == "__main__":
    ratios = torch.tensor([[0.5, 0.3, 0.2], [0.4, 0.6, 0.8]])
    batch_size = ratios.size(0)
    max_frames = 40
    valid_frames = torch.tensor([34, 40])
    dim = 3
    device = torch.device("cpu")
    mask_o, _, last_frames = get_masks_ratios(ratios, batch_size, max_frames, valid_frames, dim, device)
    print(mask_o)
