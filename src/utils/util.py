import json
import torch
import pandas as pd
from pathlib import Path
from itertools import repeat
from collections import OrderedDict
import random
import os
import numpy as np
import torch
from copy import deepcopy
from functools import reduce
import matplotlib.pyplot as plt
def ensure_dir(dirname): 
    dirname = Path(dirname)
    if not dirname.is_dir():
        dirname.mkdir(parents=True, exist_ok=True)
def read_json(fname):
    fname = Path(fname)
    with fname.open('rt') as handle:
        return json.load(handle, object_hook=OrderedDict)
def write_json(content, fname):
    fname = Path(fname)
    with fname.open('wt') as handle:
        json.dump(content, handle, indent=4, sort_keys=False)
def set_deterministic(seed):  
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed) 
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)   
    torch.backends.cudnn.benchmark = False  
    torch.backends.cudnn.deterministic = True  
def send_to_gpu(data_tuple, device, non_blocking=False):
    gpu_tensors = []
    for item in data_tuple:
        gpu_tensors.append(item.to(device, non_blocking=non_blocking))
    return tuple(gpu_tensors)
def load_checkpoint(cfg, model):
    ckpt_dir = os.path.join(cfg.output_dir, cfg.DATA.dataset, cfg.tag, 'snapshot')
    if cfg.TEST.test_epoch is None:   
        all_ckpts = list(filter(lambda x: x.endswith('.pth'), os.listdir(ckpt_dir)))
        all_epochs = [int(filename.split('.')[-2].split('_')[-1]) for filename in all_ckpts]   
        fids = np.argsort(all_epochs)
        ckpt_file = os.path.join(ckpt_dir, all_ckpts[fids[-1]])
        test_epoch = all_epochs[fids[-1]]
    else:
        assert isinstance(cfg.TEST.test_epoch, int)
        ckpt_file = os.path.join(ckpt_dir, cfg.TRAIN.snapshot_prefix + '%02d.pth'%(cfg.TEST.test_epoch))
        test_epoch = cfg.TEST.test_epoch
    print('Loading the model checkpoint: {}'.format(ckpt_file))
    checkpoint = torch.load(ckpt_file,map_location=cfg.device)
    model.load_state_dict(checkpoint['model'])
    return model, test_epoch
def save_the_latest(data, ckpt_file, topK=3, ignores=[]):
    folder = os.path.dirname(ckpt_file) 
    num_exist = len(os.listdir(folder)) 
    if num_exist >= topK + len(ignores):
        ext = ckpt_file.split('.')[-1]
        all_ckpts = list(filter(lambda x: x.endswith('.' + ext), os.listdir(folder)))
        all_epochs = [int(filename.split('.')[-2].split('_')[-1]) for filename in all_ckpts]
        fids = np.argsort(all_epochs)   
        for i in fids[:(num_exist - topK + 1)]:
            if all_epochs[i] in ignores:
                continue
            file_to_remove = os.path.join(folder, all_ckpts[i])
            if os.path.isfile(file_to_remove):
                os.remove(file_to_remove)
    torch.save(data, ckpt_file)
import shutil
def delete_all_files_in_directory(directory): 
    for filename in os.listdir(directory):
        file_path = os.path.join(directory, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print('Failed to delete %s. Reason: %s' % (file_path, e))
