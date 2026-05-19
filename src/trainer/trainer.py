import numpy as np
import torch
from torchvision.utils import make_grid
from tqdm import tqdm
from src.utils.util_h2o import *
import src.utils.util_h2o as util_h2o
import src.utils.util_egopat3d as util_egopat3d
from src.utils.specific_util import *
from src.utils.util import *
from src.models.LearnedLoss import *
from torch import Tensor, nn
def train_one_epoch(cfg, model, traindata_loader, criterion, optimizer, writer, epoch):
    model.training = True
    model.train()
    pbar = tqdm(total=len(traindata_loader), ncols=0, desc='train epoch {}/{}'.format(epoch + 1, cfg.TRAIN.epoch))
    loss = 0
    for batch_id, batch_data in enumerate(traindata_loader):
        _, clip, _, nframes, traj_gt, sup_vis_module_gt= batch_data
        clip, traj_gt = send_to_gpu((clip, traj_gt), cfg.device, non_blocking=False)
        ratios = random_ratios_batch(nframes, cfg.TRAIN)
        outputs = model(clip,traj_gt,nframes,ratios)
        if cfg.MODEL.sup_vis_module=='not':
            output_predict,output_observed,_,_ = outputs
            losses = criterion(output_predict,output_observed, nframes, traj_gt)
            loss += losses['total_loss'].item()
            pbar.set_postfix({"this_batch_per_timestep_train loss": losses['total_loss'].item()})
            pbar.update()
        optimizer.zero_grad()
        losses['total_loss'].backward() 
        optimizer.step()
        total_batch_num=epoch * len(traindata_loader) + batch_id
        writer.add_scalar('lr_batch', optimizer.state_dict()['param_groups'][0]['lr'], total_batch_num)
        for k, v in losses.items():
            writer.add_scalars('train/{}_batch'.format(k), {k: v}, total_batch_num)
    avg_batch_loss = loss/len(traindata_loader)
    pbar.close()
    return avg_batch_loss
def eval_egopat3d(cfg, model, valdata_loader, criterion, writer, epoch,logger):
    model.training = False
    model.eval()
    total = sum([param.nelement() for param in model.parameters()])
    print("Number of parameter: %.2fM" % (total/1e6))
    all_preds, all_gts = {}, {}
    pbar = tqdm(total=len(valdata_loader), ncols=0, desc='eval epoch {}'.format(epoch + 1))
    epoch_loss = 0
    for batch_id, batch_data in enumerate(valdata_loader):
        _, clip, _, nframes, traj_gt,sup_vis_module_gt = batch_data
        clip, traj_gt = send_to_gpu((clip, traj_gt), cfg.device, non_blocking=False)
        ratios = get_test_ratios(cfg.TEST.ratios, nframes)
        import time 
        import logging
        torch.cuda.synchronize()
        start = time.time()
        outputs = model(clip, traj_gt,nframes, ratios)
        torch.cuda.synchronize()
        end = time.time()
        if batch_id == 0:
            logger.info(f'infer_time: %.2f' % (end-start))
            total2 = sum([param.nelement() for param in model.parameters()])
            logger.info(f"Number of parameter: %.2fM" % (total2/1e6))
        if cfg.MODEL.sup_vis_module=='not':
            output_predict,output_observed,_,_ = outputs
            losses = criterion(output_predict,output_observed, nframes, traj_gt)
            epoch_loss += losses['total_loss'].item()
            pbar.set_postfix({"this_batch_per_timestep_val_loss": losses['total_loss'].item()})
            pbar.update()
        preds, gts = util_egopat3d.gather_eval_results(outputs[0], nframes, traj_gt, 
                                                ignore_depth=model.ignore_depth, centralize=model.centralize)
        if batch_id == 0:
            all_preds.update(preds)
            all_gts.update(gts)
        else:
            for r in list(preds.keys()):
                all_preds[r].extend(preds[r])
                all_gts[r].extend(gts[r])
        pbar.set_postfix({"batch_val loss": losses['total_loss'].item()})
        pbar.update()
    for r in list(all_preds.keys()):
        all_preds[r] = np.vstack(all_preds[r])
        all_gts[r] = np.vstack(all_gts[r])
    pbar.close()
    return all_preds, all_gts
def test_egopat3d(cfg, model, data_loader,result_file):
    model.training = False
    if not os.path.exists(result_file):
        with torch.no_grad():
            all_preds, all_gts = {}, {}
            for batch_id, batch_data in tqdm(enumerate(data_loader), total=len(data_loader), desc='Run testing'):
                filename, clip, odometry, nframes, traj_gt,_ = batch_data
                clip, traj_gt = send_to_gpu((clip, traj_gt), cfg.device, non_blocking=True)
                ratios = get_test_ratios(cfg.TEST.ratios, nframes)
                outputs = model(clip, traj_gt,nframes, ratios)
                preds, gts = util_egopat3d.gather_eval_results(outputs[0], nframes, traj_gt, 
                                                    ignore_depth=model.ignore_depth, centralize=model.centralize)
                if batch_id == 0:
                    all_preds.update(preds)
                    all_gts.update(gts)
                else:
                    for r in list(preds.keys()):
                        all_preds[r].extend(preds[r])
                        all_gts[r].extend(gts[r])
            for r in list(all_preds.keys()):
                all_preds[r] = np.vstack(all_preds[r])
                all_gts[r] = np.vstack(all_gts[r])
        np.savez(result_file[:-4], pred=all_preds, gt=all_gts)
    else:
        print("Result file exists. Loaded from file: %s."%(result_file))
        all_results = np.load(result_file, allow_pickle=True)
        all_preds, all_gts = all_results['pred'][()], all_results['gt'][()]
    return all_preds, all_gts
def eval_h2o(cfg, model, valdata_loader, criterion, writer, epoch,logger):
    model.training = False
    model.eval()
    pbar = tqdm(total=len(valdata_loader), ncols=0, desc='  eval epoch {}'.format(epoch + 1))
    total = sum([param.nelement() for param in model.parameters()])
    print("Number of parameter: %.2fM" % (total/1e6))
    all_preds, all_gts, all_poses = {}, {}, {}
    epoch_loss = 0
    for batch_id, batch_data in enumerate(valdata_loader):
        filename, clip, campose, nframes, traj_gt , sup_vis_module_gt= batch_data
        clip, traj_gt = send_to_gpu((clip, traj_gt), cfg.device, non_blocking=False)
        if cfg.MODEL.sup_vis_module !='not':
            sup_vis_module_gt=sup_vis_module_gt.to(cfg.device, non_blocking=False)
        ratios = get_test_ratios(cfg.TEST.ratios, nframes)
        import time 
        import logging
        torch.cuda.synchronize()
        start = time.time()
        outputs = model(clip,traj_gt,nframes,ratios)
        torch.cuda.synchronize()
        end = time.time()
        if batch_id == 0:
            logger.info(f'infer_time: %.2f' % (end-start))
            total2 = sum([param.nelement() for param in model.parameters()])
            logger.info(f"Number of parameter: %.2fM" % (total2/1e6))
        import time 
        import logging
        torch.cuda.synchronize()
        start = time.time()
        outputs = model(clip, traj_gt,nframes, ratios)
        torch.cuda.synchronize()
        end = time.time()
        if batch_id == 0:
            logger.info(f'infer_time: %.2f' % (end-start))
            total2 = sum([param.nelement() for param in model.parameters()])
            logger.info(f"Number of parameter: %.2fM" % (total2/1e6))
        if cfg.MODEL.sup_vis_module=='not':
            output_predict,output_observed,_,_ = outputs
            losses = criterion(output_predict,output_observed, nframes, traj_gt)
            epoch_loss += losses['total_loss'].item()
            pbar.set_postfix({"this_batch_per_timestep_val_loss": losses['total_loss'].item()})
            pbar.update()
        total_batch_num = epoch * len(valdata_loader) + batch_id
        for k, v in losses.items():
            writer.add_scalars('test/{} _batch'.format(k), {k: v}, total_batch_num)
        preds, gts, poses = util_h2o.gather_eval_results(outputs[0], nframes, traj_gt, campose, ignore_depth=model.ignore_depth,  
                                                        use_global=cfg.MODEL.use_global, centralize=model.centralize)
        if batch_id == 0:
            all_preds.update(preds)
            all_gts.update(gts)
            all_poses.update(poses)
        else:
            for r in list(preds.keys()):
                all_preds[r].extend(preds[r])
                all_gts[r].extend(gts[r])
                all_poses[r].extend(poses[r])
    for r in list(all_preds.keys()):
        all_preds[r] = np.vstack(all_preds[r])
        all_gts[r] = np.vstack(all_gts[r])
        all_poses[r] = np.concatenate(all_poses[r])
    pbar.close()
    return all_preds, all_gts, all_poses
def test_h2o(cfg, model, test_loader, result_file):
    model.training = False
    if not os.path.exists(result_file):
        with torch.no_grad():
            all_preds, all_gts, all_poses = {}, {}, {}
            for batch_id, batch_data in tqdm(enumerate(test_loader), total=len(test_loader), desc='Run testing'):
                filename, clip, campose, nframes, traj_gt,_ = batch_data
                clip, traj_gt = send_to_gpu((clip, traj_gt), cfg.device, non_blocking=True)
                ratios = get_test_ratios(cfg.TEST.ratios, nframes)
                outputs = model(clip,traj_gt,nframes,ratios)
                preds, gts, poses = util_h2o.gather_eval_results(outputs[0], nframes, traj_gt, campose, ignore_depth=model.ignore_depth, 
                                                            use_global=cfg.MODEL.use_global, centralize=model.centralize)
                if batch_id == 0:
                    all_preds.update(preds)
                    all_gts.update(gts)
                    all_poses.update(poses)
                else:
                    for r in list(preds.keys()):
                        all_preds[r].extend(preds[r])
                        all_gts[r].extend(gts[r])
                        all_poses[r].extend(poses[r])
            for r in list(all_preds.keys()):
                all_preds[r] = np.vstack(all_preds[r])
                all_gts[r] = np.vstack(all_gts[r])
                all_poses[r] = np.concatenate(all_poses[r])
        np.savez(result_file[:-4], pred=all_preds, gt=all_gts, campose=all_poses)
    else:
        print("Result file exists. Loaded from file: %s."%(result_file))
        all_results = np.load(result_file, allow_pickle=True)
        all_preds, all_gts, all_poses = all_results['pred'][()], all_results['gt'][()], all_results['campose'][()]
    return all_preds, all_gts, all_poses