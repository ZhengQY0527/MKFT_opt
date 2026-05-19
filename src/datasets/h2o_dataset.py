from torch.utils.data import Dataset, DataLoader
import torch
import os
import pickle
import cv2
import numpy as np
from src.config import parse_configs
def world_to_camera(traj3d_world, cam2world): 
    traj3d_local = []
    for xyz, Rc2w in zip(traj3d_world, cam2world):
        extrinsics = np.linalg.inv(Rc2w)   
        xyz_homo = np.concatenate([xyz[:, np.newaxis], np.ones((1, 1))], axis=0)   
        xyz_local = extrinsics.dot(xyz_homo)[:3, 0]   
        traj3d_local.append(xyz_local)
    traj3d_local = np.array(traj3d_local)
    return traj3d_local
def XYZ_to_uv(traj3d_camera, intrinsics):  
    traj2d = np.zeros((traj3d_camera.shape[0], 2), dtype=np.float32)
    traj2d[:, 0] = traj3d_camera[:, 0] * intrinsics['fx'] / (traj3d_camera[:, 2] + 1e-6) + intrinsics['cx']
    traj2d[:, 1] = traj3d_camera[:, 1] * intrinsics['fy'] / (traj3d_camera[:, 2] + 1e-6) + intrinsics['cy']
    traj2d[:, 0] = np.clip(traj2d[:, 0], 0, intrinsics['width']-1)
    traj2d[:, 1] = np.clip(traj2d[:, 1], 0, intrinsics['height']-1)
    traj2d = np.floor(traj2d).astype(np.int32)
    return traj2d
def get_time_stamps(total_frames, chip_frames, stepsize=15): 
    time_stamps=[]  
    start=0
    end=start+chip_frames-1
    while end<total_frames:
        time_stamps.append([start, end])
        start=start+stepsize
        end = start + chip_frames - 1
    return np.array(time_stamps)
H2O_STATS = {'2d': {'min': [0, 0],
                    'max': [1280,  720],
                    'mean': [680.92605918, 349.150914]},
             '3dc': {'min': [-0.33688032, -0.3860082 ,  0.13619463],
                     'max': [0.45182842, 0.34188776, 0.76754248],
                     'mean': [ 0.02773121, -0.00888447,  0.4658583 ]},
             '3dw': {'min': [-0.32412812, -0.27855986,  0.16916465],
                     'max': [0.37120016, 0.28456741, 0.74655667],
                     'mean': [0.01147821, 0.01590901, 0.4859054 ]}} 
INTRINSICS = {'fx': 636.6593017578125, 'fy': 636.251953125, 
              'cx': 635.283881879317, 'cy': 366.8740353496978,   
              'width': 1280.0, 'height': 720.0}   
def normalize_traj(traj, target='3d', if_world_coordinate=True): 
    if target=='3d':
        if if_world_coordinate==True:
            maxvals=np.array(H2O_STATS['3dw']['max'])  
            minvals = np.array([H2O_STATS['3dw']['min']])   
        else:
            maxvals = np.array(H2O_STATS['3dc']['max'])   
            minvals = np.array([H2O_STATS['3dc']['min']])   
        traj_norm = traj - minvals / (maxvals - minvals + 1e-6) 
    else:  
        traj_norm = np.copy(traj).astype(np.float32)
        traj_norm[:, 0] = traj[:, 0] / H2O_STATS['2d']['max'][0]   
        traj_norm[:, 1] = traj[:, 1] / H2O_STATS['2d']['max'][1]   
    return traj_norm
def denormalize_traj(traj_norm, target='3d', use_global=True):
    if target == '3d':
        if use_global:
            minvals = np.array([H2O_STATS['3dw']['min']])   
            maxvals = np.array([H2O_STATS['3dw']['max']])
        else:
            minvals = np.array([H2O_STATS['3dc']['min']])   
            maxvals = np.array([H2O_STATS['3dc']['max']])
        traj = traj_norm * (maxvals - minvals + 1e-6) + minvals
    else:
        traj = np.copy(traj_norm)
        traj[:, 0] = traj_norm[:, 0] * H2O_STATS['2d']['max'][0]   
        traj[:, 1] = traj_norm[:, 1] * H2O_STATS['2d']['max'][1]   
    return traj
class H2ODataset(Dataset):
    def __init__(self,phase,root_dir,transform=None, data_cfg=None,model_cfg=None): 
        self.phase=phase
        self.root_dir=root_dir
        self.transform = transform
        self._MAX_FRAMES=getattr(data_cfg,'max_frames',-1)
        self.load_all = getattr(data_cfg, 'load_all', False)  
        self.normalize = getattr(model_cfg, 'normalize', True)
        self.target=getattr(model_cfg,'target','3d')
        self.use_global=getattr(model_cfg,'use_global',True) 
        self.centralize = getattr(model_cfg, 'centralize', False)
        self.modalities = getattr(model_cfg, 'modalities', ['rgb', 'loc'])
        self.sup_vis_module=getattr(model_cfg,'sup_vis_module','not') 
        self.file_names_to_load=self.get_split()
        self.traj_data, self.video_data = self.load_data()
        print("Number of samples in {}: {}".format(self.phase, len(self.traj_data['2d'])))
    def get_split(self):  
        def read_split_txt(txt_path): 
            samples=[]
            with open(txt_path,'r') as f:
                for line in f.readlines():
                    samples.append(line.strip())
            return samples
        split_dir=os.path.join(self.root_dir,"splits")
        if (isinstance(self.phase,str)):  
            data_names=read_split_txt(os.path.join(split_dir, self.phase+".txt"))
        else:
            data_names = []
            for item in self.phase:
                data_names.extend(read_split_txt(os.path.join(split_dir, self.phase+".txt")))
        return data_names
    def preprocess_trajdata(self,traj_file_hand,intrinsics): 
        traj_2d_all, traj_3dc_all, traj_3dw_all, timestamps_all, campose_call = [], [], [], [], []
        for data in traj_file_hand: 
            start=data['start']
            end=data['end']
            traj3d_world=data['traj3d']
            cam2world = data['cam2world']
            num_frames = end - start + 1 
            traj3d_camera = world_to_camera(traj3d_world, cam2world)
            traj2d = XYZ_to_uv(traj3d_camera, intrinsics)
            if self.normalize:
                traj2d = normalize_traj(traj2d, target='2d')
                traj3d_world = normalize_traj(traj3d_world, target='3d', if_world_coordinate=True)
                traj3d_camera = normalize_traj(traj3d_camera, target='3d', if_world_coordinate=False)
            chip_frames= self._MAX_FRAMES  
            time_stamps = get_time_stamps(num_frames, chip_frames) 
            if time_stamps.shape[0] > 0:
                for ps,pe in time_stamps:
                    traj_2d_all.append(traj2d[ps:pe+1,:])
                    traj_3dc_all.append(traj3d_camera[ps:pe+1,:])
                    traj_3dw_all.append(traj3d_world[ps:pe+1,:])
                    timestamps_all.append(np.array([start + ps, start + pe]))   
                    campose_call.append(cam2world[ps: pe + 1,:,:])
            else: 
                continue
        return traj_2d_all, traj_3dc_all, traj_3dw_all, timestamps_all, campose_call
    def read_rgb(self, video_file_path): 
        cap = cv2.VideoCapture(video_file_path)
        success, frame = cap.read()
        videos = []
        while success:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            videos.append(frame)
            success, frame = cap.read()
        cap.release()
        cv2.destroyAllWindows()
        videos = np.array(videos)
        return videos
    def load_data(self): 
        traj_data={'2d':[], '3dc':[], '3dw':[]} 
        video_data = {'data': [], 'file_path': [], 'timestamps': [], 'campose': []}
        for item in self.file_names_to_load:
            traj_file_path = os.path.join(self.root_dir, 'traj', item + '.pkl') 
            with open(traj_file_path,"rb") as f:
                traj_file = pickle.load(f)
            traj2d_l, traj3d_lc, traj3d_lw, timestamps_l, campose_l = self.preprocess_trajdata(traj_file['left_hand'],traj_file['intrinsics'])
            traj2d_r, traj3d_rc, traj3d_rw, timestamps_r, campose_r = self.preprocess_trajdata(traj_file['right_hand'],traj_file['intrinsics'])
            traj_data['2d'].extend(traj2d_l+traj2d_r) 
            traj_data['3dc'].extend(traj3d_lc+traj3d_rc)
            traj_data['3dw'].extend(traj3d_lw+traj3d_rw)
            timestamps=timestamps_l+timestamps_r
            campose = campose_l + campose_r
            video_file_path=os.path.join(self.root_dir,'video',item+'.mp4')
            video_data['file_path'].extend([video_file_path]*len(timestamps)) 
            video_data['timestamps'].extend(timestamps) 
            video_data['campose'].extend(campose)
            if 'rgb' in self.modalities:
                if self.load_all: 
                    video = self.read_rgb(video_file_path)   
                    video = self.transform(video) if self.transform is not None else torch.from_numpy(
                        np.transpose(video, (3, 0, 1, 2)))   
                    video_data['data'].extend(video[:,ps:pe+1,:,:] for ps,pe in timestamps)  
        return traj_data, video_data
    def __getitem__(self, index):
        if self.target=='3d':
            traj_sample=self.traj_data['3dw'][index] if self.use_global==True else self.traj_data['3dc']
            dim_traj = 3
        else:
            traj_sample=self.traj_data['2d'][index]
            dim_traj=2
        if self.centralize: 
            traj_sample = traj_sample * 2.0 - 1.0   
        traj_sample=torch.from_numpy(traj_sample)
        sample_ps, sample_pe = self.video_data['timestamps'][index]
        sample_frame_num = sample_pe - sample_ps + 1
        video_sample_path=self.video_data['file_path'][index]
        cam_pose = torch.from_numpy(np.copy(self.video_data['campose'][index]) )  
        video_sample=torch.tensor([])
        if 'rgb' in self.modalities:
            if self.load_all: 
                video_sample = self.video_data['data'][index]
            else:
                video_sample=self.read_rgb(video_sample_path)
                video_sample=self.transform(video_sample) if self.transform is not None else torch.from_numpy(np.transpose(video_sample,(3,0,1,2)))  
                video_sample=video_sample[:,sample_ps:sample_pe+1,:,:]
        if self.sup_vis_module=='not':
            return video_sample_path, video_sample.float(), cam_pose.float(), sample_frame_num, traj_sample.float(), []
        elif self.sup_vis_module=='2d':
            temp=self.target
            self.target='2d'
            sup_vis_module_gt=self.traj_data['2d'][index]  
            if self.centralize: 
                sup_vis_module_gt = sup_vis_module_gt * 2.0 - 1.0   
            self.target = temp  
            return video_sample_path, video_sample.float(), cam_pose.float(), sample_frame_num, traj_sample.float(),torch.from_numpy(sup_vis_module_gt).float()
        elif self.sup_vis_module=='3d':
            sup_vis_module_gt=self.traj_data['3d'][index]  
            if self.centralize: 
                sup_vis_module_gt = sup_vis_module_gt * 2.0 - 1.0   
            return video_sample_path, video_sample.float(), cam_pose.float(), sample_frame_num, traj_sample.float(), sup_vis_module_gt.float()
    def __len__(self):
        return  len(self.traj_data['2d'])
def h2o_build_dataloader(cfg,phase='trainval',trainval_ratio=0.7):
    from gluoncv.torch.data.transforms.videotransforms.video_transforms import Compose, Resize, Normalize
    from gluoncv.torch.data.transforms.videotransforms.volume_transforms import ClipToTensor
    data_path=os.path.join(cfg.DATA.data_path, cfg.DATA.data_sub_path) 
    transform = None
    if cfg.DATA.transform is not None:
        input_size = cfg.DATA.transform.input_size
        transform= Compose([Resize(input_size), ClipToTensor(), Normalize(mean=cfg.DATA.transform.means, std=cfg.DATA.transform.stds)])
    if phase!='test':
        trainval_dataset=H2ODataset(phase=phase,root_dir=data_path,transform=transform,data_cfg=cfg.DATA,model_cfg=cfg.MODEL)
        train_size = int(trainval_dataset.__len__() * trainval_ratio)
        val_size = len(trainval_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(trainval_dataset, [train_size, val_size])
        train_loader=DataLoader(train_dataset,batch_size=cfg.TRAIN.batch_size,shuffle=True,num_workers=cfg.num_workers,pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=cfg.TRAIN.batch_size, shuffle=True,num_workers=cfg.num_workers, pin_memory=True)
        val_dataset = H2ODataset(phase='val',root_dir=data_path,transform=transform,data_cfg=cfg.DATA,model_cfg=cfg.MODEL)
        val_loader = DataLoader(val_dataset, batch_size=cfg.TEST.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
        return train_loader, val_loader
    else:
        test_dataset = H2ODataset(phase='test', root_dir=data_path, transform=transform, data_cfg=cfg.DATA,
                                      model_cfg=cfg.MODEL)
        test_loader = DataLoader(test_dataset, batch_size=cfg.TEST.batch_size, shuffle=False, num_workers=cfg.num_workers,
                                 pin_memory=True)
        return test_loader
