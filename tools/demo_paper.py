import numpy as np
import os
import torch
import importlib
from src.config import parse_configs
from src.datasets.egopat3d_dataset import egopat3d_build_dataloader
from src.utils.util_egopat3d import output_transform, read_video, video_to_gif, denormalize
from src.utils.utils_vis import vis_traj3d,vis_traj3d_multi
from src.utils.utils_io import load_checkpoint
from tqdm import tqdm
import cv2
import pickle
from functools import reduce
from copy import deepcopy

from src.utils.specific_util import *
from src.utils.util import *

def overlay_video(vis2d, vis3d=None):
    if vis3d is None:
        return vis2d
    video_vis = np.copy(vis2d)
    for i, (frame2d, frame3d) in enumerate(zip(vis2d, vis3d)):
        bottom_left = frame2d[frame2d.shape[0] - frame3d.shape[0]:, :frame3d.shape[1], :]
        frame2d[frame2d.shape[0] - frame3d.shape[0]:, :frame3d.shape[1], :] = cv2.addWeighted(bottom_left, 0.4, frame3d, 0.6, 0)
        video_vis[i] = frame2d
    return video_vis


def overlay_frame(frame2d, frame3d):
    frame = np.copy(frame2d)
    bottom_left = frame2d[frame2d.shape[0] - frame3d.shape[0]:, :frame3d.shape[1], :]
    frame[frame2d.shape[0] - frame3d.shape[0]:, :frame3d.shape[1], :] = cv2.addWeighted(bottom_left, 0.4, frame3d, 0.6, 0)
    return frame


def compute_mse(outputs, traj_gt, num_full, future=False):
    mse = 0
    for i, (r, preds) in enumerate(outputs.items()):
        num_obs = torch.floor(num_full * float(r)).to(torch.long).numpy()
        gts = traj_gt[num_obs: num_full] if future else traj_gt[:num_obs]
        mse += np.mean(np.sqrt(np.sum((preds['traj'] - gts)**2, axis=-1)))
    mse /= (i+1)
    return float(mse)




def XYZ_to_uv(traj3d, intrinsics):
    """ traj3d: (T, 3), a list of 3D (X, Y,Z) points 
    """
    traj2d = np.zeros((traj3d.shape[0], 2), dtype=np.float32)
    traj2d[:, 0] = (traj3d[:, 0] * intrinsics['fx'] / traj3d[:, 2] + intrinsics['ox'])
    traj2d[:, 1] = (traj3d[:, 1] * intrinsics['fy'] / traj3d[:, 2] + intrinsics['oy'])
    traj2d[:, 0] = np.clip(traj2d[:, 0], 0, intrinsics['w'])
    traj2d[:, 1] = np.clip(traj2d[:, 1], 0, intrinsics['h'])
    traj2d = np.floor(traj2d).astype(np.int32)
    return traj2d


def vis_frame_traj(frame, traj2d, traj_start=0, future_start=15, 
                   TRAJ_COLOR=(255, 255, 0), PAST_COLOR=(255, 0, 0), FUTURE_COLOR=(0, 0, 255)):

    
    traj2d_past = traj2d[:future_start-1]
    traj2d_future = traj2d[future_start-2:]
    cv2.polylines(frame, [traj2d_past], False, PAST_COLOR, thickness=2)
    cv2.polylines(frame, [traj2d_future], False, FUTURE_COLOR, thickness=2)
    
    for t, uv in enumerate(traj2d):
        color = PAST_COLOR if traj_start + t <= future_start-1 else FUTURE_COLOR
        cv2.circle(frame, uv, radius=1, color=color, thickness=-1)


def visualize_transformed_traj(video, traj3d, odometry, intrinsics, ratio=0.5,
                               TRAJ_COLOR=(255, 255, 0), PAST_COLOR=(255, 0, 0), FUTURE_COLOR=(0, 0, 255)):
    """ video: (T, H, W, 3)
        traj3d: (T, 3)
        odometry: (T, 4, 4)
    """
    length = len(odometry)
    traj3d_homo = np.hstack((traj3d, np.ones((length, 1))))
    future_start = int(length * ratio)
    for i in range(length):
        traj_list = [traj3d[i]]
        for j in range(i + 1, length):
            odom = reduce(np.dot, odometry[(i+1):(j+1)])
            future_point = odom.dot(traj3d_homo[j].T)
            traj_list.append(future_point[:3])
        traj2d = XYZ_to_uv(np.array(traj_list), intrinsics)
        vis_frame_traj(video[i], traj2d, traj_start=i, future_start=future_start, 
                       TRAJ_COLOR=TRAJ_COLOR, PAST_COLOR=PAST_COLOR, FUTURE_COLOR=FUTURE_COLOR)


def run_demo_test(cfg, model, data_loader, candidates=[]):

    all_files, all_nframes, all_odoms = [], [], []
    local_results = {'outputs': [], 'gt_traj': []}
    global_results = {'outputs': [], 'gt_traj': []}
    for batch_id, batch_data in tqdm(enumerate(data_loader), total=len(data_loader), desc='Run testing'):
        
        filename, clip, odometry, nframes, traj_gt ,_= batch_data
        clip, traj_gt = send_to_gpu((clip, traj_gt), cfg.device, non_blocking=False)
        filename, input_data, odometry, nframes, gt_traj = filename[0], clip[0:1], odometry[0:1], nframes[0:1], traj_gt[0:1]
        
        scene_record = filename[:-4].split('/')[-2]
        clip_name = filename[:-4].split('/')[-1].split('_')[0]
        if '{}_{}'.format(scene_record, clip_name) not in candidates:
            pass
        
        with torch.no_grad():
            ratios = get_test_ratios(cfg.TEST.ratios, nframes)
            outputs=model(input_data,gt_traj,nframes,ratios,if_train=False)
            
        outputs_local, gt_traj_local = output_transform(outputs, gt_traj.cpu().numpy(), nframes.cpu().numpy(), odometry.cpu().numpy(), 
                                        intrinsics=intrinsics, vis_ratio=vis_ratio, max_depth=max_depth, 
                                        centralize=model.centralize, use_odom=True, ignore_depth=model.ignore_depth)

        outputs_global, gt_traj_global = output_transform(outputs, gt_traj.cpu().numpy(), nframes.cpu().numpy(), odometry.cpu().numpy(), 
                                    intrinsics=intrinsics, vis_ratio=vis_ratio, max_depth=max_depth, 
                                    centralize=model.centralize, use_odom=False, ignore_depth=model.ignore_depth)
        
        
        all_files.append(filename)
        all_nframes.append(nframes.numpy())
        all_odoms.append(odometry.numpy())
        local_results['outputs'].append(outputs_local)
        local_results['gt_traj'].append(gt_traj_local)
        global_results['outputs'].append(outputs_global)
        global_results['gt_traj'].append(gt_traj_global)
        
    return all_files, all_nframes, all_odoms, local_results, global_results


def scale_intrinsics():
    intrinsics = {'fx': 1.80820276e+03, 'fy': 1.80794556e+03, 
                  'ox': 1.94228662e+03, 'oy': 1.12382178e+03,
                  'w': 3840, 'h': 2160}
    vis_ratio = 0.25
    max_depth = 3
    for k, v in intrinsics.items():
        v *= vis_ratio
        intrinsics[k] = v
    return 

def vis_2d(video, outputs, trajectories, nframes, odoms, obs_ratios=[0.6]):
    outputs_unobs, outputs_obs = outputs
    vis_video = {}
    for r in obs_ratios:
        num_full = int(nframes[0])
        num_obs = int(num_full * float(r))
        
        traj_gt_norm = trajectories[0, :num_full]
        vis_video[r] = np.copy(video[:num_full])
        odometry = odoms[0, :num_full]
        
        traj_gt = denormalize(traj_gt_norm, target='3d', intrinsics=intrinsics, max_depth=max_depth)
        visualize_transformed_traj(vis_video[r], traj_gt, odometry, scaled_intrinsics, ratio=r,
                                   TRAJ_COLOR=(0, 255, 0), PAST_COLOR=(0, 255, 0), FUTURE_COLOR=(255, 0, 0))
        
        

        min_ade = 1e10
        min_fde=1e10
        min_idx1 = -1
        min_idx2 = -1
        for k, results in enumerate(outputs_unobs[0]):
            preds_obs = np.copy(traj_gt_norm[:num_obs])
            preds_norm = np.concatenate((preds_obs, outputs_unobs[0][k][str(r)]['traj']))
            preds = denormalize(preds_norm, target='3d', intrinsics=intrinsics, max_depth=max_depth)
            ade = np.sum((preds - traj_gt)**2)
            fde = np.sum((preds[-1] - traj_gt[-1])**2)
            if ade < min_ade:
                min_ade = ade
                min_idx1 = k
            if fde < min_fde:
                min_fde = fde
                min_idx2 = k

        
        selected_num = 6
        already_selected = 0
        for k, results in enumerate(outputs_unobs[0]):
            if np.random.rand() > (selected_num-2)/16 +0.3 or already_selected > selected_num and k != min_idx1 and k != min_idx2:
                continue
            already_selected += 1

            preds_obs = np.copy(traj_gt_norm[:num_obs])
            preds_norm = np.concatenate((preds_obs, outputs_unobs[0][k][str(r)]['traj']))
            preds = denormalize(preds_norm, target='3d', intrinsics=intrinsics, max_depth=max_depth)
            visualize_transformed_traj(vis_video[r], preds, odometry, scaled_intrinsics, ratio=r, 
                                    TRAJ_COLOR=(0, 255, 255), PAST_COLOR=(0, 255, 0), FUTURE_COLOR=(0, 0, 255))
    return vis_video


def visualize(all_files, all_nframes, all_odoms, local_results, global_results, result_path, target='3d', saveframe=False, saveGIF=False):
    
    for filename, nframes, odoms, outputs_local, gt_traj_local, outputs_global, gt_traj_global in zip(all_files, all_nframes, all_odoms,
                                                                                             local_results['outputs'], local_results['gt_traj'],
                                                                                             global_results['outputs'], global_results['gt_traj'],):
        print('Visualizing: {}'.format(filename))
        scene_record = filename[:-4].split('/')[-2]
        clip_name = filename[:-4].split('/')[-1].split('_')[0]
        video = read_video(filename, toRGB=False)
        
        vis_video = vis_2d(video, outputs_local, gt_traj_local, nframes, odoms, obs_ratios=cfg.TEST.ratios)
        
        vis3d_video = {r: None for r in cfg.TEST.ratios}
        
        for r in cfg.TEST.ratios:

            if saveGIF:
                gif_dir = os.path.join(result_path, 'gif_{}'.format(r))
                os.makedirs(gif_dir, exist_ok=True)
                result_prefix = os.path.join(gif_dir, '{}_{}'.format(scene_record, clip_name))
                vis=vis_video[r]
                video_to_gif(vis, result_prefix + '.gif')

            if saveframe:
                img_dir = os.path.join(result_path, 'img_{}'.format(r))
                os.makedirs(img_dir, exist_ok=True)
                result_prefix = os.path.join(img_dir, '{}_{}'.format(scene_record, clip_name))

                vis=vis_video[r][0]

                vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                cv2.imwrite(result_prefix + '.png', vis)


def run_visualization(model, test_loader, result_path, candidates):
    os.makedirs(result_path, exist_ok=True)
    
    cache_file = os.path.join(result_path, 'results.pkl')
    if not os.path.exists(cache_file):
        all_files, all_nframes, all_odoms, local_results, global_results = run_demo_test(cfg, model, test_loader, candidates)
        with open(cache_file, 'wb') as f:
            pickle.dump([all_files, all_nframes, all_odoms, local_results, global_results], f, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        with open(cache_file, 'rb') as f:
            print('Loading the cached results: {}'.format(cache_file))
            all_files, all_nframes, all_odoms, local_results, global_results = pickle.load(f)
        

    visualize(all_files, all_nframes, all_odoms, local_results, global_results, result_path, model.target, saveframe=True, saveGIF=True)
    


def demo():
    test_loader, testnovel_loader = egopat3d_build_dataloader(cfg, phase='test')

    model_module = importlib.import_module('src.models.{}'.format(cfg.MODEL.arch))
    model = getattr(model_module, cfg.MODEL.arch)(cfg, input_img_size=cfg.DATA.transform.input_size[0],sample_frame_num=cfg.DATA.max_frames,device=cfg.device)
    model = model.to(device=cfg.device)
    model, test_epoch = load_checkpoint(cfg, model)
    model = model.eval()
    
    
    run_visualization(model, testnovel_loader, 
                      os.path.join(cfg.output_dir, cfg.DATA.dataset, cfg.tag, 'demo_paper', 'unseen'),
                      candidates=['stoveTop_10_c100', 'windowsillAC_8_c29'])

 
if __name__ == '__main__':
    cfg = parse_configs(phase='test')
    cfg.TEST.batch_size = 1
    cfg.DATA.load_all = False

    set_deterministic(cfg.seed)
    
    intrinsics = {'fx': 1.80820276e+03, 'fy': 1.80794556e+03, 
                  'ox': 1.94228662e+03, 'oy': 1.12382178e+03,
                  'w': 3840, 'h': 2160}
    max_depth = 3
    vis_ratio = 0.25
    
    scaled_intrinsics = deepcopy(intrinsics)
    for k, v in intrinsics.items():
        v *= vis_ratio
        scaled_intrinsics[k] = v
    
    demo()