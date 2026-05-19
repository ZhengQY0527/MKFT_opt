import os
import random
from tqdm import tqdm
import numpy as np
import cv2
from demo import read_traj_file, read_video, read_odometry
from src.utils.util_egopat3d import video_to_gif


from src.datasets.h2o_dataset3 import *
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

import numpy as np
import os
import torch
import importlib
from src.config import parse_configs
from src.utils.util_h2o import output_transform
from src.utils.utils_vis import vis_traj3d
from src.utils.utils_io import load_checkpoint
from tqdm import tqdm
import cv2
import pickle
from functools import reduce
from copy import deepcopy

from src.utils.specific_util import *
from src.utils.util import *

TRAJ_COLOR=(255, 255, 0)
PAST_COLOR=(255, 0, 0)
FUTURE_COLOR=(0, 0, 255)


def vis_frame_traj(frame, traj2d, frame_id=0, future_start=15,
                   TRAJ_COLOR=(255, 255, 0), PAST_COLOR=(255, 0, 0), FUTURE_COLOR=(0, 0, 255)):
   
    for t, uv in enumerate(traj2d):
        if t < frame_id:
            continue
        color = PAST_COLOR if  t <= future_start else FUTURE_COLOR
        cv2.circle(frame, uv, radius=2, color=color, thickness=-1)
def visualize_transformed_traj(video, traj3d_camera_i, intrinsics, ratio=0.5,
                               TRAJ_COLOR=(255, 255, 0), PAST_COLOR=(255, 0, 0), FUTURE_COLOR=(0, 0, 255)):
    """ video: (T, H, W, 3)
        traj3d: (T, 3)
    """
    length = len(traj3d_camera_i)
    traj2d_i = XYZ_to_uv(traj3d_camera_i, intrinsics)
    for t in range(length):
        vis_frame_traj(video[t], traj2d_i, frame_id=t, future_start=obs_ratio*length,
                       TRAJ_COLOR=TRAJ_COLOR, PAST_COLOR=PAST_COLOR, FUTURE_COLOR=FUTURE_COLOR)



def draw_trajectory_3d(traj3d, video_size, ratio=0.6, fps=5, dpi=30, views=[30, -120], minmax=[(0, 0, -1), (1, 1, 2)], savefile='temp.mp4'):
    '''
    traj3d：一个包含3D轨迹点的列表或数组。
    video_size：视频的大小，通常是一个包含两个元素的元组，表示视频的宽度和高度。
    ratio：一个介于0和1之间的数，表示过去轨迹和未来轨迹的分割比例。
    fps：视频的帧率。
    dpi：图像的分辨率，单位是每英寸点数（dots per inch）。
    views：一个包含两个元素的列表，表示3D图的视角，第一个元素是仰角（elevation），第二个元素是方位角（azimuth）。
    minmax：一个包含两个元素的列表，表示3D图的坐标范围，每个元素都是一个包含三个元素的元组，表示x、y、z轴的最小值和最大值。
    savefile：保存视频的文件名。
    '''
    xmin, ymin, zmin = minmax[0]
    xmax, ymax, zmax = minmax[1]
    fig_w, fig_h = int(video_size[1] // dpi), int(video_size[0] // dpi)

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_subplot(projection='3d')
    ax.view_init(views[0], views[1])
    ox, oy, oz = np.zeros((3,3))
    dx, dy, dz = np.array([[xmax-xmin, 0, 0], [0, zmax-zmin, 0], [0, 0, ymax-ymin]]) * 0.2
    ax.quiver(ox, oy, oz, dx, dy, dz)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(zmin, zmax)
    ax.set_zlim(ymin, ymax)
    ax.invert_zaxis()
    ax.set_xlabel('X')
    ax.set_ylabel('Z')
    ax.set_zlabel('Y')
    plt.locator_params(axis='x', nbins=5)
    plt.locator_params(axis='y', nbins=5)
    plt.locator_params(axis='z', nbins=5)
    plt.tight_layout()

    traj3d_writer = FFMpegWriter(fps=fps, metadata=dict(title='3D Trajectory', artist='Matplotlib'))
    future_start = int(len(traj3d) * ratio)
    with traj3d_writer.saving(fig, savefile, dpi=dpi):
        traj3d_past, traj_future = [], []
        for t, pt in enumerate(traj3d):
            if t <= future_start:
                traj3d_past.append(pt)
            else:
                traj_future.append(pt)
            xs, ys, zs = np.array(traj3d_past)[:, 0], np.array(traj3d_past)[:, 1], np.array(traj3d_past)[:, 2]
            ax.plot(xs, zs, ys, '-o', color='red',markersize=0.1)
            if t > future_start:
                xs, ys, zs = np.array(traj_future)[:, 0], np.array(traj_future)[:, 1], np.array(traj_future)[:, 2]
                ax.plot(xs, zs, ys, '-o', color='blue',markersize=0.1)
            traj3d_writer.grab_frame()
    plt.close()

def overlay_video(vis2d, vis3d=None):
    if vis3d is None:
        return vis2d
                    
    video_vis =[]
    for t, (traj, rgb) in enumerate(zip(vis2d, vis3d)):
        traj = cv2.resize(traj, (int(rgb.shape[0] / traj.shape[0] * traj.shape[1]), rgb.shape[0]))
        rgb = cv2.hconcat([traj,rgb])
        video_vis.append(rgb)
    video_vis = np.array(video_vis)

    
    return video_vis



def overlay_frame(frame2d, frame3d):
    frame = np.copy(frame2d)
    bottom_left = frame2d[frame2d.shape[0] - frame3d.shape[0]:, :frame3d.shape[1], :]
    frame[frame2d.shape[0] - frame3d.shape[0]:, :frame3d.shape[1], :] = cv2.addWeighted(bottom_left, 0.4, frame3d, 0.6, 0)
    return frame

def vis_2d(video, outputs, trajectories, nframes, odoms, obs_ratios=[0.6],use_global=False):
    outputs_unobs, outputs_obs = outputs
    vis_video = {}
    for r in obs_ratios:
        num_full = int(nframes)
        num_obs = int(num_full * float(r))
        
        traj_gt_norm = trajectories[ :num_full]
        vis_video[r] = np.copy(video[:num_full])
        
        traj_gt=denormalize_traj(traj_gt_norm, target='3d', use_global=use_global)
        visualize_transformed_traj(vis_video[r], traj_gt, scaled_intrinsics, ratio=r,
                                   TRAJ_COLOR=(255, 255, 0), PAST_COLOR=(0, 255, 0), FUTURE_COLOR=(0, 255, 0))
        
        preds_obs = np.copy(traj_gt_norm[:num_obs])
        preds_norm = np.concatenate((preds_obs, outputs_unobs[str(r)]['traj']))
        preds = denormalize_traj(preds_norm, target='3d', use_global=use_global)
        visualize_transformed_traj(vis_video[r], preds, scaled_intrinsics, ratio=r, 
                                   TRAJ_COLOR=(0, 255, 255), PAST_COLOR=(255, 0, 0), FUTURE_COLOR=(255, 0, 0))
    return vis_video

def draw_trajectory_3d_with_gt(pred3d, gt3d, video_size=[270, 480], \
    ratio=0.5, fps=5, dpi=30, views=[30, -120], minmax=None, savefile='temp.mp4'):

    if minmax is None:
        all_points = np.concatenate([pred3d, gt3d], axis=0)
        xmin, ymin, zmin = np.min(all_points, axis=0).tolist()
        xmax, ymax, zmax = np.max(all_points, axis=0).tolist()
    else:
        xmin, ymin, zmin = minmax[0]
        xmax, ymax, zmax = minmax[1]
    fig_w, fig_h = int(video_size[1] // dpi), int(video_size[0] // dpi)

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_subplot(projection='3d')
    ax.view_init(views[0], views[1])
    ox, oy, oz = np.zeros((3,3))
    dx, dy, dz = np.array([[xmax-xmin, 0, 0], [0, zmax-zmin, 0], [0, 0, ymax-ymin]]) * 0.2
    ax.quiver(ox, oy, oz, dx, dy, dz)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(zmin, zmax)
    ax.set_zlim(ymin, ymax)
    ax.invert_zaxis()
    ax.set_xlabel('X')
    ax.set_ylabel('Z')
    ax.set_zlabel('Y')
    plt.locator_params(axis='x', nbins=5)
    plt.locator_params(axis='y', nbins=5)
    plt.locator_params(axis='z', nbins=5)
    plt.tight_layout()

    writer = FFMpegWriter(fps=fps, metadata=dict(title='3D Trajectory', artist='Matplotlib'))
    future_start = int(len(pred3d) * ratio)
    with writer.saving(fig, savefile, dpi=dpi):
        pred_past, pred_future = [], []
        gt_past, gt_future = [], []
        for t, (pred, gt) in enumerate(zip(pred3d, gt3d)):
            if t <= future_start:
                pred_past.append(pred)
                gt_past.append(gt)
            else:
                pred_future.append(pred)
                gt_future.append(gt)
            
            if t == future_start:
                pred_future.append(pred)
                gt_future.append(gt)

            xs, ys, zs = np.array(gt_past)[:, 0], np.array(gt_past)[:, 1], np.array(gt_past)[:, 2]
            ax.plot(xs, zs, ys, '-o', mfc='green', c='green', fillstyle='full', mec='green', mew=0.0,markersize=0.1)
            xs, ys, zs = np.array(pred_past)[:, 0], np.array(pred_past)[:, 1], np.array(pred_past)[:, 2]

            if t > future_start:
                xs, ys, zs = np.array(gt_future)[:, 0], np.array(gt_future)[:, 1], np.array(gt_future)[:, 2]
                ax.plot(xs, zs, ys, '-o', mfc='limegreen', c='limegreen', fillstyle='full', mec='limegreen', mew=0.0,markersize=0.1)
                xs, ys, zs = np.array(pred_future)[:, 0], np.array(pred_future)[:, 1], np.array(pred_future)[:, 2]
                ax.plot(xs, zs, ys, '-o', mfc='red', c='red', fillstyle='full', mec='red', mew=0.0,markersize=0.1)
            writer.grab_frame()
    plt.close()

def vis_traj3d(outputs, traj3d_gt, obs_ratios, nframes, canvas_size, result_prefix=None, show_past_pred=False, return_video=False):
    """ Visualize results in 3D space
    这里没有反归一化全局轨迹
    """
    outputs_unobs, outputs_obs = outputs
    vis_video = {}
    result_dir = os.path.dirname(result_prefix) if result_prefix is not None else './'
    for r in obs_ratios:
        preds_future = outputs_unobs[str(r)]['traj']
        num_full = int(nframes)
        num_obs = int(num_full * float(r))
        preds_past = outputs_obs[str(r)]['traj'] if outputs_obs is not None and show_past_pred else traj3d_gt[0, :num_obs]
        traj3d_pred = np.concatenate([preds_past, preds_future], axis=0)

        temp_file = os.path.join(result_dir, 'temp_pred.mp4')

        margin=0.02
        x_min, x_max = np.min(traj3d_gt[:num_full, 0]), np.max(traj3d_gt[:num_full, 0])
        y_min, y_max = np.min(traj3d_gt[:num_full, 1]), np.max(traj3d_gt[:num_full, 1])
        z_min, z_max = np.min(traj3d_gt[:num_full, 2]), np.max(traj3d_gt[:num_full, 2])
        minmax=[(x_min-margin, y_min-margin, z_min-margin), (x_max+margin, y_max+margin,z_max+margin)]

        draw_trajectory_3d_with_gt(traj3d_pred, traj3d_gt[:num_full], canvas_size, ratio=float(r),
            fps=5, dpi=45, views=[30, -120], minmax=minmax, savefile=temp_file)
        video_traj3d = read_video(temp_file)
        
        if not return_video:
            video_to_gif(video_traj3d, result_prefix + 'r{}.gif'.format(r))
        else:
            vis_video[r] = video_traj3d

        if os.path.exists(temp_file):
            os.remove(temp_file)
            pass
    return vis_video

def visualize(all_files,chips_raw,all_nframes, all_odoms, local_results, global_results, result_path, target='3d',use_global=True, saveframe=False, saveGIF=False):
    for sample_id,(filename, nframes, odoms, gt_traj_local, gt_traj_global)in enumerate(zip (all_files, all_nframes, all_odoms,
                                                                        local_results['gt_traj'],global_results['gt_traj'])):
        
        outputs_local=(local_results['outputs'][0][sample_id],local_results['outputs'][1][sample_id])
        outputs_global=(global_results['outputs'][0][sample_id],global_results['outputs'][1][sample_id])

        scene_record = filename[:-4].split('/')[-2]
        clip_name = filename[:-4].split('/')[-1]

        video=chips_raw[sample_id]
        video=video.permute(1,2,3,0).numpy()
        video=video.copy()
        
        vis_video = vis_2d(video, outputs_local, gt_traj_local, nframes, odoms, obs_ratios=cfg.TEST.ratios,use_global=False)
        
        vis3d_video = {r: None for r in cfg.TEST.ratios}
        if target == '3d':
            canvas_size = (intrinsics['height'] * vis_ratio * 0.82, intrinsics['width'] * vis_ratio * 0.82)
            vis3d_video = vis_traj3d(outputs_global, gt_traj_global, cfg.TEST.ratios, nframes, canvas_size, result_prefix=None, show_past_pred=True,return_video=True)
        
        for r in cfg.TEST.ratios:
            if saveGIF:
                gif_dir = os.path.join(result_path, 'gif_{}'.format(r))
                os.makedirs(gif_dir, exist_ok=True)
                result_prefix = os.path.join(gif_dir, '{}_{}_{}'.format(scene_record, clip_name,sample_id))
                vis = overlay_video(vis_video[r], vis3d=vis3d_video[r])
                video_to_gif(vis, result_prefix + '.gif')

                

            if saveframe:
                img_dir = os.path.join(result_path, 'img_{}'.format(r))
                os.makedirs(img_dir, exist_ok=True)
                result_prefix = os.path.join(img_dir, '{}_{}_{}'.format(scene_record, clip_name,sample_id))
                vis = overlay_frame(vis_video[r][0], vis3d_video[r][-1])
                vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                cv2.imwrite(result_prefix + '.png', vis)



def compute_mse(outputs, traj_gt, num_full, future=False):
    mse = 0
    for i, (r, preds) in enumerate(outputs.items()):
        num_obs = torch.floor(num_full * float(r)).to(torch.long).numpy()
        gts = traj_gt[num_obs: num_full] if future else traj_gt[:num_obs]
        mse += np.mean(np.sqrt(np.sum((preds['traj'] - gts)**2, axis=-1)))
    mse /= (i+1)
    return float(mse)

def run_demo_test(cfg, model, data_loader, candidates=[], result_path='./'):
    
    for batch_id, batch_data in tqdm(enumerate(data_loader), total=len(data_loader), desc='Run testing'):  

        all_files, all_nframes, all_odoms = [], [], []
        clips_raw=[]
        local_results = {'outputs': [], 'gt_traj': []}
        global_results = {'outputs': [], 'gt_traj': []}

        filename, clip, odometry, nframes, traj_gt ,_ ,clip_raw= batch_data
        clip, traj_gt = send_to_gpu((clip, traj_gt), cfg.device, non_blocking=False)

        

        filename,input_data, odometry, nframes, gt_traj = filename, clip, odometry, nframes, traj_gt

        
        with torch.no_grad():
            ratios = get_test_ratios(cfg.TEST.ratios, nframes)
            outputs=model(input_data,gt_traj,nframes,ratios)


        outputs_local, gt_traj_local = output_transform(outputs, gt_traj.cpu().numpy(), nframes.cpu().numpy(), odometry.cpu().numpy(), 
                                        centralize=model.centralize, use_global=model.use_global,to_local=True, ignore_depth=model.ignore_depth)

        outputs_global, gt_traj_global = output_transform(outputs, gt_traj.cpu().numpy(), nframes.cpu().numpy(), odometry.cpu().numpy(), 
                                        centralize=model.centralize, use_global=model.use_global,to_local=False, ignore_depth=model.ignore_depth)
        
        
        from collections.abc import Iterable
        if (isinstance(filename, Iterable)):
            all_files.extend(filename)
            all_nframes.extend(nframes.cpu().numpy())
            all_odoms.extend(odometry.cpu().numpy())
            local_results['outputs'].extend(outputs_local)
            local_results['gt_traj'].extend(gt_traj_local)
            global_results['outputs'].extend(outputs_global)
            global_results['gt_traj'].extend(gt_traj_global)
            clips_raw.extend(clip_raw)

        else:
            all_files.append(filename)
            all_nframes.append(nframes.numpy())
            all_odoms.append(odometry.numpy())
            local_results['outputs'].append(outputs_local)
            local_results['gt_traj'].append(gt_traj_local)
            global_results['outputs'].append(outputs_global)
            global_results['gt_traj'].append(gt_traj_global)
            clips_raw.append(clip_raw)
        
        visualize(all_files,clips_raw, all_nframes, all_odoms, local_results, global_results, result_path, model.target, model.use_global, saveframe=True, saveGIF=True)


def run_visualization(model, test_loader, result_path, candidates):
    os.makedirs(result_path, exist_ok=True)

    run_demo_test(cfg, model, test_loader, candidates,result_path)



if __name__ == '__main__':

    data_root = os.path.join(os.path.dirname(__file__), '../data', 'H2O')
    video_dir = os.path.join(data_root, 'Ego3DTraj', 'video')
    traj_dir = os.path.join(data_root, 'Ego3DTraj', 'traj')
    
    intrinsics = {'fx': 636.6593017578125, 'fy': 636.251953125, 
              'cx': 635.283881879317, 'cy': 366.8740353496978,
              'width': 1280.0, 'height': 720.0}
    
    vis_ratio = 0.355

    scaled_intrinsics = deepcopy(intrinsics)
    for k, v in scaled_intrinsics.items():
        v *= vis_ratio
        scaled_intrinsics[k] = v
    
    obs_ratio = 0.6

    

    cfg=parse_configs()

    test_loader = h2o_build_dataloader(cfg, phase='test')

    cfg.device='cpu'
    model_module = importlib.import_module('src.models.{}'.format(cfg.MODEL.arch))
    model = getattr(model_module, cfg.MODEL.arch)(cfg.MODEL, input_img_size=cfg.DATA.transform.input_size[0],sample_frame_num=cfg.DATA.max_frames,device=cfg.device)
    model = model.to(device=cfg.device)
    model, test_epoch = load_checkpoint(cfg, model)
    model = model.eval() 

    run_visualization(model, test_loader, 
                      os.path.join(cfg.output_dir, cfg.DATA.dataset, cfg.tag, 'demo_paper'),
                      candidates=['sub1_h1_4', 'pantryShelf_9_c36'])
    

 

    
        
       
        


