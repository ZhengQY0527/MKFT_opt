import importlib
import torch
import numpy as np

from src.config import parse_configs
from src.models.optimizers import *
from src.datasets.egopat3d_dataset import egopat3d_build_dataloader
from src.utils.util import *
import src.utils.util_egopat3d as util_egopat3d
from src.utils.specific_util import *
from src.trainer.trainer import *

from tensorboardX import SummaryWriter

import logging


intrinsics = {'fx': 1.80820276e+03, 'fy': 1.80794556e+03, 
                'ox': 1.94228662e+03, 'oy': 1.12382178e+03,
                'w': 3840, 'h': 2160}
def test (cfg):
    
    print("Loading dataset...")
    test_loader, testnovel_loader = egopat3d_build_dataloader(cfg, phase='test')

    model_module = importlib.import_module('src.models.{}'.format(cfg.MODEL.arch))
    model = getattr(model_module, cfg.MODEL.arch)(cfg.MODEL, input_img_size=cfg.DATA.transform.input_size[0],sample_frame_num=cfg.DATA.max_frames,device=cfg.device)
    model = model.to(device=cfg.device)
    model, test_epoch = load_checkpoint(cfg, model)
    model = model.eval()
    
    result_path = os.path.join(cfg.output_dir, cfg.DATA.dataset, cfg.tag, 'test-e{}'.format(test_epoch))
    os.makedirs(result_path, exist_ok=True)
    eval_space = getattr(cfg.TEST, 'eval_space', '3d')

    all_preds, all_gt = test_egopat3d(cfg, model, test_loader, os.path.join(result_path, 'test_seen.npz'))
    
    all_ades_seen, all_fdes_seen = util_egopat3d.compute_displacement_errors(all_preds, all_gt,target=model.target, eval_space=eval_space, intrinsics=intrinsics)

    all_dxs_seen, all_dys_seen, all_dzs_seen = util_egopat3d.compute_block_distances(all_preds, all_gt, 
                                                               target=model.target, eval_space=eval_space, intrinsics=intrinsics)
    
    
    print_de_table(all_ades_seen, all_fdes_seen, subset='Seen')
    print_delta_table(all_dxs_seen, all_dys_seen, all_dzs_seen, subset='Seen')

    print("\nDone!")

    print("\nUnseen secenes...")
    all_preds, all_gt = test_egopat3d(cfg, model, testnovel_loader, os.path.join(result_path, 'test_unseen.npz'))
    all_ades_unseen, all_fdes_unseen = util_egopat3d.compute_displacement_errors(all_preds, all_gt, 
                                                               target=model.target, eval_space=eval_space, intrinsics=intrinsics)
    all_dxs_unseen, all_dys_unseen, all_dzs_unseen = util_egopat3d.compute_block_distances(all_preds, all_gt, 
                                                               target=model.target, eval_space=eval_space, intrinsics=intrinsics)
    
    print_de_table(all_ades_unseen, all_fdes_unseen, subset='Unseen')
    print_delta_table(all_dxs_unseen, all_dys_unseen, all_dzs_unseen, subset='Unseen')

    print("\nDone!")



def train(cfg):
    model_dir=os.path.join(cfg.output_dir, cfg.DATA.dataset, cfg.tag, 'snapshot')
    ensure_dir(model_dir)

    logs_dir=os.path.join(cfg.output_dir, cfg.DATA.dataset, cfg.tag, 'logs')
    ensure_dir(logs_dir)

    logger = logging.getLogger('my_train_log')
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(f'{logs_dir}/train_log.log',mode='w')
    fh.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    writer=SummaryWriter(logs_dir)


    print("Loading dataset...")
    traindata_loader,valdata_loader=egopat3d_build_dataloader(cfg=cfg,phase='trainval')
    testdata_loader, testnovel_loader = egopat3d_build_dataloader(cfg, phase='test')


    model_module = importlib.import_module('src.models.{}'.format(cfg.MODEL.arch))
    model = getattr(model_module, cfg.MODEL.arch)(cfg, input_img_size=cfg.DATA.transform.input_size[0],sample_frame_num=cfg.DATA.max_frames,device=cfg.device)
    model.train()
    model.to(cfg.device)

    import src.models.Losses as loss_module
    criterion = getattr(loss_module, cfg.TRAIN.loss.type)(cfg_train_loss=cfg.TRAIN.loss)
    criterion = criterion.to(device=cfg.device)

    optimizer=get_optimizer(cfg.TRAIN, model.parameters())
    scheduler = get_scheduler(cfg.TRAIN, optimizer)



    for epoch in range(cfg.TRAIN.epoch):
        avg_batch_loss=train_one_epoch(cfg, model, traindata_loader, criterion, optimizer, writer, epoch)
        
        writer.add_scalar('avg_batch_loss_epoch', avg_batch_loss, epoch)
        logger.info(f'Epoch {epoch}: Loss per batch per sample per timestep= {avg_batch_loss}')

        if (epoch + 1) % cfg.TRAIN.eval_interval == 0 or epoch  == cfg.TRAIN.epoch-1:
            print('==============================================================================')
            with torch.no_grad(): 
                all_preds_val, all_gt_val = eval_egopat3d(cfg, model, valdata_loader, criterion, writer, epoch,logger)
                all_ades_val, all_fdes_val = util_egopat3d.compute_displacement_errors(all_preds_val, all_gt_val,
                                                                                       target=model.target, eval_space=cfg.TEST.eval_space, intrinsics=intrinsics)
        
                print_eval_results(logger, writer, all_ades_val, all_fdes_val, epoch=epoch, loss_train=avg_batch_loss)

                all_preds_val, all_gt_val = eval_egopat3d(cfg, model, testdata_loader, criterion, writer, epoch,logger)
                all_ades_val, all_fdes_val = util_egopat3d.compute_displacement_errors(all_preds_val, all_gt_val,
                                                                                       target=model.target, eval_space=cfg.TEST.eval_space, intrinsics=intrinsics)
                print_test_results(logger,writer, all_ades_val, all_fdes_val, epoch=epoch, loss_train=avg_batch_loss)

                all_preds_val_novel, all_gt_val_novel = eval_egopat3d(cfg, model, testnovel_loader, criterion, writer, epoch,logger)
                all_ades_val_novel, all_fdes_val_novel = util_egopat3d.compute_displacement_errors(all_preds_val_novel, all_gt_val_novel,
                                                                                       target=model.target, eval_space=cfg.TEST.eval_space, intrinsics=intrinsics)
                print_test_results_egopat3d_novel(logger,writer, all_ades_val_novel, all_fdes_val_novel, epoch=epoch, loss_train=avg_batch_loss)
            print('==============================================================================')


        if (epoch+1)%cfg.TRAIN.snapshot_interval==0 or epoch==cfg.TRAIN.epoch-1:
            save_dict={'epoch':epoch+1,'model':model.state_dict(),'optimizer':optimizer.state_dict()}
            model_file_path=os.path.join(model_dir,cfg.TRAIN.snapshot_prefix + '%02d.pth'%(epoch + 1))
            save_the_latest(save_dict, model_file_path, topK=500, ignores=getattr(cfg.TRAIN.scheduler, 'lr_decay_epoch', []))


        scheduler.step(epoch=epoch)

    writer.close()   



if __name__ == '__main__':
    cfg=parse_configs()

    set_deterministic(cfg.seed)

    if cfg.test:
        test(cfg)
        
    else:
        train(cfg)