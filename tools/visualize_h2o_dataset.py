
import os
import random
from tqdm import tqdm
import numpy as np
import cv2
from demo import read_traj_file, read_video, read_odometry
from src.utils.util_egopat3d import video_to_gif


from src.datasets.h2o_dataset import *
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter


TRAJ_COLOR=(255, 255, 0)
PAST_COLOR=(255, 0, 0)
FUTURE_COLOR=(0, 0, 255)

def vis_frame_traj(frame, traj2d, frame_id=0, future_start=15):#traj2d是轨迹序列，frame是一张图像
   
    cv2.polylines(frame, [traj2d], False, TRAJ_COLOR, thickness=2)
    for t, uv in enumerate(traj2d):
        if t < frame_id:
            continue
        color = PAST_COLOR if  t <= future_start else FUTURE_COLOR
        cv2.circle(frame, uv, radius=2, color=color, thickness=-1)

def visualize_transformed_traj(video, traj3d_camera_i, intrinsics, ratio=0.5):#输入一条3d轨迹和对应视频帧序列
    """ video: (T, H, W, 3)
        traj3d: (T, 3)
    """
    length = len(traj3d_camera_i)
    #3D to 2D
    traj2d_i = XYZ_to_uv(traj3d_camera_i, intrinsics)
    for t in range(length):
        # visualize current frame
        vis_frame_traj(video[t], traj2d_i, frame_id=t, future_start=obs_ratio*length)#traj2d_i是轨迹序列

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

    # init a 3D figure
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_subplot(projection='3d')
    ax.view_init(views[0], views[1])  # elev: 30, azim: -120
    # Make a 3D quiver plot
    ox, oy, oz = np.zeros((3,3))
    dx, dy, dz = np.array([[xmax-xmin, 0, 0], [0, zmax-zmin, 0], [0, 0, ymax-ymin]]) * 0.2
    ax.quiver(ox, oy, oz, dx, dy, dz)
    # Setup coordinate system
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(zmin, zmax)
    ax.set_zlim(ymin, ymax)
    ax.invert_zaxis()
    ax.set_xlabel('X')  # x: rightward
    ax.set_ylabel('Z')  # z: innerward
    ax.set_zlabel('Y')  # y: downward
    plt.locator_params(axis='x', nbins=5)
    plt.locator_params(axis='y', nbins=5)
    plt.locator_params(axis='z', nbins=5)
    plt.tight_layout()

    # init video writer
    traj3d_writer = FFMpegWriter(fps=fps, metadata=dict(title='3D Trajectory', artist='Matplotlib'))
    future_start = int(len(traj3d) * ratio)
    # process
    with traj3d_writer.saving(fig, savefile, dpi=dpi):
        traj3d_past, traj_future = [], []
        for t, pt in enumerate(traj3d):
            if t <= future_start:
                traj3d_past.append(pt)
            else:
                traj_future.append(pt)
            # draw past trajectory
            xs, ys, zs = np.array(traj3d_past)[:, 0], np.array(traj3d_past)[:, 1], np.array(traj3d_past)[:, 2]
            ax.plot(xs, zs, ys, '-o', color='red',markersize=0.1)
            if t > future_start:
                # draw future trajectory
                xs, ys, zs = np.array(traj_future)[:, 0], np.array(traj_future)[:, 1], np.array(traj_future)[:, 2]
                ax.plot(xs, zs, ys, '-o', color='blue',markersize=0.1)
            # grab a frame
            traj3d_writer.grab_frame()
    plt.close()


if __name__ == '__main__':

    data_root = os.path.join(os.path.dirname(__file__), '../data', 'H2O')
    video_dir = os.path.join(data_root, 'Ego3DTraj', 'video')
    traj_dir = os.path.join(data_root, 'Ego3DTraj', 'traj')
    # odometry_dir = os.path.join(data_root, 'EgoPAT3D-postproc', 'odometry')
    # intrinsics and extra info
    
    intrinsics = {'fx': 636.6593017578125, 'fy': 636.251953125, 
              'cx': 635.283881879317, 'cy': 366.8740353496978,  #即ox,oy，图像中心点
              'width': 1280.0, 'height': 720.0}  # all samples' intrinsics actuall are the same as this!!! 坐标映射 #相机坐标转图像坐标
    
    vis_ratio = 0.355
    for k, v in intrinsics.items():
        v *= vis_ratio  # scaling the camera intrinsics
        intrinsics[k] = v
    
    obs_ratio = 0.6
    
    num_record_vis = 3  # number of records to visualize for each scene (<= 3)
    num_clip_vis = 3  # number of samples to visualize for each record (<= 6)
    subset = 'test_novel'
    random.seed(42)
    
    # result path
    result_dir = os.path.join(data_root, 'Ego3DTraj', 'visualize', subset)
    os.makedirs(result_dir, exist_ok=True)
    temp_file = os.path.join(result_dir, 'temp.mp4')

    cfg=parse_configs('config/usst_3d_h2o_v3_vis.yml')
    cfg.DATA.transform=None  #不改变图像大小
    train_loader,val_loader = h2o_build_dataloader(cfg, phase='trainval')
    #test_loader = h2o_build_dataloader(cfg, phase='test')
    
    for batch_id, batch_data in tqdm(enumerate(train_loader), total=len(train_loader), desc='Run testing'): 
        filename, clip, campose, nframes, traj_gt,temp = batch_data
        #转化成numpy
        # 在NumPy中，数组可以有两种内存布局：C顺序（row-major）和F顺序（column-major）。C顺序意味着在内存中，行中的元素是连续存储的，而F顺序则表示列中的元素是连续存储的。
        # OpenCV的一些函数，例如cv2.polylines，可能需要其输入数组是C顺序的。
        raw_video_clip=clip
        raw_video_clip = raw_video_clip.cpu().numpy().astype(np.uint8)#(batch_size,3,T,256,454)
        raw_video_clip = np.transpose(raw_video_clip,(0,2,3,4,1)) #(batch_size,T,256,454,3)
        raw_video_clip=raw_video_clip.copy()#C顺序

        campose = campose.cpu().numpy()
        nframes = nframes.cpu().numpy()
        traj_gt = traj_gt.cpu().numpy()

        #'./data/H2O/Ego3DTraj/video/sub4_h1_0.mp4'
        #截取sub4_h1_0.mp4
        try:
            #sample_name = filename[batch_id].split('/')[-1][:-4] + '.mp4'
            sample_name=[filename[i].split('/')[-1][:-4] + '.mp4' for i in range(len(filename))]
        except IndexError:
            sample_name = 'default.mp4'

        # de-centralize and de-normalize
        if cfg.MODEL.centralize: traj_gt = (traj_gt + 1.0) * 0.5  # in [0, 1]
        traj3d_world = denormalize_traj(traj_gt, target=cfg.MODEL.target, use_global=cfg.MODEL.use_global)#数据集中的gt要反归一化
               
        
        for i in range(len(raw_video_clip)):#遍历每一个样本
            traj3d_world_i = traj3d_world[i]
            x_min, x_max = np.min(traj3d_world_i[:, 0]), np.max(traj3d_world_i[:, 0])
            y_min, y_max = np.min(traj3d_world_i[:, 1]), np.max(traj3d_world_i[:, 1])
            z_min, z_max = np.min(traj3d_world_i[:, 2]), np.max(traj3d_world_i[:, 2])

            # 3D transformation from world to camera system
            traj3d_camera_i = world_to_camera(traj3d_world_i, campose[i]) #都是未归一化的轨迹

            video_i=raw_video_clip[i]
                 
            # visualize 2D trajectory
            visualize_transformed_traj(video_i, traj3d_camera_i, intrinsics, ratio=obs_ratio)
            #print('visualize_transformed_traj')
            
            # visualize 3D trajectory
            margin=0.02
            canvas_size = min(intrinsics['height'], intrinsics['width']) * 0.82
            draw_trajectory_3d(traj3d_world_i, (canvas_size, canvas_size), ratio=obs_ratio,
                fps=5, dpi=45, views=[30, -120], minmax=[(x_min-margin, y_min-margin, z_min-margin), (x_max+margin, y_max+margin,z_max+margin)], savefile=temp_file)
            video_traj3d_i = read_video(temp_file, toRGB=True)
            
            # # overlap the traj3d frame on the the original frame
            # video_vis = np.copy(video_i)
            # for t, (traj, rgb) in enumerate(zip(video_traj3d_i, video_i)):
            #     bottom_left = rgb[rgb.shape[0] - traj.shape[0]:, :traj.shape[1], :]
            #     rgb[rgb.shape[0] - traj.shape[0]:, :traj.shape[1], :] = cv2.addWeighted(bottom_left, 0.4, traj, 0.6, 0)  # bottom left
            #     video_vis[t] = rgb
                
            # or concatenate horizontally
            video_vis =[]
            for t, (traj, rgb) in enumerate(zip(video_traj3d_i, video_i)):
                traj = cv2.resize(traj, (int(rgb.shape[0] / traj.shape[0] * traj.shape[1]), rgb.shape[0]))
                rgb = cv2.hconcat([traj,rgb])
                video_vis.append(rgb)
            video_vis = np.array(video_vis)
        
            # save to GIF file
            gif_name = '{}_{}_{}.gif'.format(sample_name[i][:-4], batch_id,i)
            video_to_gif(video_vis, os.path.join(result_dir, gif_name), toBGR=True)
            
            if os.path.exists(temp_file):
                os.remove(temp_file)
           
        
       
        


