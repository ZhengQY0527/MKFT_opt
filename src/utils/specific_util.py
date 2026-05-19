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
from terminaltables import AsciiTable
def get_test_ratios(test_ratios, nframes):
        valid_ratios = [r for r in test_ratios if all(nframes * r >= 1)]
    ratios = torch.tensor([valid_ratios]).repeat(nframes.size(0), 1)  
    return ratios
def random_ratios_batch(nframes, cfg, min_obs=2):
        if hasattr(cfg, 'ratios'):  
        ratios_batch = torch.tensor([cfg.ratios], dtype=torch.float32).repeat(nframes.size(0), 1)
        return ratios_batch 
    assert cfg.num_ratios <= 9 and cfg.num_ratios >= 1, "invalid number of ratios!"
    ratios_batch = torch.zeros((nframes.size(0), cfg.num_ratios), dtype=torch.float32)
    for b, len_valid in enumerate(nframes):
        ratios = []
        while len(ratios) != cfg.num_ratios:
            r = np.random.choice(np.arange(1, 10)/10, 1, replace=False)[0]
            if r * int(len_valid) >= min_obs and r not in ratios:  
                ratios.append(r)
        ratios_batch[b] = torch.tensor(ratios, dtype=torch.float32)
    return ratios_batch 
def print_eval_results(logger, writer, all_ades_val, all_fdes_val, all_ades_train=None, all_fdes_train=None, epoch=0, loss_train=0):
    mADE_val = np.mean(list(all_ades_val.values()))
    mFDE_val = np.mean(list(all_fdes_val.values()))
    writer.add_scalars('test/DE_val_epoch', {'mADE': mADE_val, 'mFDE': mFDE_val}, epoch)
    info = "  ==> [Epoch {}]: Loss(train) = {:.9f}, mADE(val) = {:.3f}, mFDE(val) = {:.3f}".format(epoch + 1, loss_train, mADE_val, mFDE_val)
    if all_ades_train and all_fdes_train:
        mADE_train = np.mean(list(all_ades_train.values()))
        mFDE_train = np.mean(list(all_fdes_train.values()))
        writer.add_scalars('test/DE_train_epoch', {'mADE': mADE_train, 'mFDE': mFDE_train}, epoch)
        info += ', mADE(train) = {:.3f}, mFDE(train)'.format(mADE_train, mFDE_train)
    print(info)
    logger.info(info)
def print_test_results(logger,writer, all_ades_val, all_fdes_val, epoch=0, loss_train=0):
    mADE_test = np.mean(list(all_ades_val.values()))
    mFDE_test = np.mean(list(all_fdes_val.values()))
    writer.add_scalars('test/DE_test', {'mADE': mADE_test, 'mFDE': mFDE_test}, epoch)
    info = "  ==> [Epoch {}]: Loss(train) = {:.9f}, mADE(test) = {:.3f}, mFDE(test) = {:.3f}".format(epoch + 1, loss_train, mADE_test, mFDE_test)
    print(info)
    logger.info(info)
def print_test_results_egopat3d_novel(logger,writer, all_ades_val, all_fdes_val, epoch=0, loss_train=0):
    mADE_test = np.mean(list(all_ades_val.values()))
    mFDE_test = np.mean(list(all_fdes_val.values()))
    writer.add_scalars('test/DE_test', {'mADE': mADE_test, 'mFDE': mFDE_test}, epoch)
    info = "  ==> [Epoch {}]: Loss(train) = {:.9f}, novel_mADE(test) = {:.3f}, novel_mFDE(test) = {:.3f}".format(epoch + 1, loss_train, mADE_test, mFDE_test)
    print(info)
    logger.info(info)
def print_de_table(all_ades, all_fdes, subset):
    mADE = np.mean(list(all_ades.values()))
    mFDE = np.mean(list(all_fdes.values()))
    print("mADE({}) = {:.3f}, mFDE({}) = {:.3f}".format(subset, mADE, subset, mFDE))
    display = [list(all_ades.keys()), ["{:.3f} / {:.3f}".format(v1, v2) for v1, v2 in zip(all_ades.values(), all_fdes.values())]]
    table = AsciiTable(display)
    table.inner_footing_row_border = True
    table.justify_columns = {i: 'center' for i in range(len(all_ades))}
    print(table.table)
def print_delta_table(all_dxs, all_dys, all_dzs, subset):
    mDX = np.mean(list(all_dxs.values()))
    mDY = np.mean(list(all_dys.values()))
    print_str = "mDX({}) = {:.3f}, mDY({}) = {:.3f}".format(subset, mDX, subset, mDY)
    if len(all_dzs) > 0:
        mDZ = np.mean(list(all_dzs.values()))
        print_str += ", mDZ({}) = {:.3f}".format(subset, mDZ)
    print(print_str)
    if len(all_dzs) > 0:
        display = [list(all_dxs.keys()), ["{:.3f} / {:.3f} / {:.3f}".format(v1, v2, v3) 
                                      for v1, v2, v3 in zip(all_dxs.values(), all_dys.values(), all_dzs.values())]]
    else:  
        display = [list(all_dxs.keys()), ["{:.3f} / {:.3f}".format(v1, v2) 
                                      for v1, v2 in zip(all_dxs.values(), all_dys.values())]]
    table = AsciiTable(display)
    table.inner_footing_row_border = True
    table.justify_columns = {i: 'center' for i in range(len(all_dxs))}
    print(table.table)