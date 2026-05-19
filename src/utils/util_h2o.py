import torch
from src.datasets.h2o_dataset import normalize_traj, denormalize_traj, world_to_camera, XYZ_to_uv, INTRINSICS
import numpy as np
from copy import deepcopy
def gather_eval_results(outputs, nframes, trajectories, cam_poses, ignore_depth=False, use_global=False, centralize=False, return_unct=False):
    trajectories = trajectories.cpu().numpy()
    cam_poses = cam_poses.numpy()
    all_preds, all_gts, all_poses = {}, {}, {}
    if return_unct: all_uncts = {}
    target = '3d' if trajectories.shape[-1] == 3 else '2d'
    for b, output_i in enumerate(outputs):
        num_full = nframes[b]
        traj_gt = trajectories[b]  
        campose = cam_poses[b]
        if ignore_depth: traj_gt = traj_gt[:, :2]
        if centralize: traj_gt = (traj_gt + 1.0) * 0.5  
        traj_gt = denormalize_traj(traj_gt, target=target, use_global=use_global)
        best_of_muti_preds=0
        best_of_muti_uncts=0
        min_ade=1000000
        for k, results in enumerate(output_i):
            for i, (r,ratio_preds) in enumerate(results.items()):
                num_obs = torch.floor(num_full * float(r)).to(torch.long)
                preds = ratio_preds['traj'].cpu().numpy()
                gts = traj_gt[num_obs:num_full, :]
                poses = campose[num_obs:num_full]  
                if centralize: preds = (preds + 1.0) * 0.5  
                preds = denormalize_traj(preds, target=target, use_global=use_global)
                if return_unct:
                    logvars = ratio_preds['unct'].cpu().numpy() if 'unct' in results else np.ones_like(preds)
                    uncts = np.exp(logvars)
                patch_ade = np.mean(np.sqrt(np.sum((preds - gts)**2, axis=-1))) 
                if patch_ade < min_ade:
                    min_ade = patch_ade
                    best_of_muti_preds = preds
                    if return_unct:
                        best_of_muti_uncts= uncts
            if r in all_preds and r in all_gts:
                all_preds[r].append(best_of_muti_preds)  
                all_gts[r].append(gts) 
                all_poses[r].append(poses)
                if return_unct: all_uncts[r].append(best_of_muti_uncts)
            else:
                all_preds[r] = [preds]
                all_gts[r] = [gts]
                all_poses[r] = [poses]
                if return_unct: all_uncts[r] = [uncts]
    if return_unct: 
        return all_preds, all_uncts, all_gts, all_poses
    return all_preds, all_gts, all_poses
def traj_transform(traj, cam2world=None, target='3d', eval_space='3d', use_global=True):
        if target == '3d' and eval_space in ['2d', 'norm2d']: 
        if use_global:  
            traj = world_to_camera(traj, cam2world) 
        traj = XYZ_to_uv(traj, INTRINSICS) 
        if eval_space == 'norm2d':
            traj = normalize_traj(traj, target='2d')
    if target == '2d' and eval_space == 'norm2d':
        traj = normalize_traj(traj, target='2d')
    return traj
def compute_displacement_errors(all_preds, all_gts, all_camposes, target='3d', eval_space='3d', use_global=True):
        all_ades, all_fdes = dict(), dict()
    for r in list(all_gts.keys()):
        preds, gts, cam2world = all_preds[r], all_gts[r], all_camposes[r]
        preds = traj_transform(preds, cam2world, target, eval_space, use_global)
        gts = traj_transform(gts, cam2world, target, eval_space, use_global)
        displace_errors = np.sqrt(np.sum((preds - gts)**2, axis=-1))  
        all_ades[r] = np.mean(displace_errors)
        all_fdes[r] = displace_errors[-1]
    return all_ades, all_fdes
def compute_block_distances(all_preds, all_gts, all_camposes, target='3d', eval_space='3d', use_global=True):
    all_dxs, all_dys, all_dzs = dict(), dict(), dict()
    for r in list(all_gts.keys()):
        preds, gts, cam2world = all_preds[r], all_gts[r], all_camposes[r]
        preds = traj_transform(preds, cam2world, target, eval_space, use_global)
        gts = traj_transform(gts, cam2world, target, eval_space, use_global)
        all_dxs[r] = np.mean(np.fabs(preds[:, 0] - gts[:, 0]))
        all_dys[r] = np.mean(np.fabs(preds[:, 1] - gts[:, 1]))
        if preds.shape[-1] == 3:
            all_dzs[r] = np.mean(np.fabs(preds[:, 2] - gts[:, 2]))
    return all_dxs, all_dys, all_dzs
def output_transform(outputs, trajectories, nframes, odometry,  
        centralize=False, use_global=False,to_local=False, ignore_depth=False):
        outputs_unobs, outputs_obs = deepcopy(outputs[0]), deepcopy(outputs[1])
    trajectory_local = np.copy(trajectories)  
    if centralize:  
        trajectory_local= (trajectory_local + 1.0) * 0.5  
    for b, ratio_preds in enumerate(outputs[0]):
        num_full = int(nframes[b])
        traj_gt = trajectory_local[b, :num_full]  
        for i, (r, pred_dict) in enumerate(ratio_preds.items()): 
            num_obs = int(num_full * float(r))
            preds = pred_dict['traj'].cpu().numpy()
            if centralize:
                preds= (preds + 1.0) * 0.5  
            if ignore_depth and traj_gt.shape[1] == 3:
                preds = np.hstack((preds, traj_gt[num_obs:, 2:3]))  
            if use_global and to_local:
                preds = denormalize_traj(preds, target='3d', use_global=True)
                preds = world_to_camera(preds, odometry[b, :num_full])
                preds = normalize_traj(preds, target='3d', if_world_coordinate=False)
            outputs_unobs[b][r]['traj'] = preds  
            if outputs_obs is not None:
                preds_obs = outputs_obs[b][r]['traj'].cpu().numpy()
                if centralize:
                    preds_obs= (preds_obs + 1.0) * 0.5  
                if ignore_depth and traj_gt.shape[1] == 3:
                    preds_obs = np.hstack((preds_obs, traj_gt[:num_obs, 2:3]))  
                if use_global and to_local:
                    preds_obs = denormalize_traj(preds_obs, target='3d', use_global=True)
                    preds_obs = world_to_camera(preds_obs, odometry[b, :num_full])
                    preds_obs = normalize_traj(preds_obs, target='3d', if_world_coordinate=False)
                outputs_obs[b][r]['traj'] = preds_obs
        if use_global and to_local: 
            traj_gt = denormalize_traj(traj_gt, target='3d', use_global=True)
            traj_gt = world_to_camera(traj_gt, odometry[b, :num_full])
            trajectory_local[b, :num_full] = normalize_traj(traj_gt, target='3d', if_world_coordinate=False)
    return (outputs_unobs, outputs_obs), trajectory_local