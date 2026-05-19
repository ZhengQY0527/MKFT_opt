import importlib
import torch
import numpy as np

from src.config import parse_configs
from src.models.optimizers import *
from src.datasets.h2o_dataset import h2o_build_dataloader
from src.utils.util import *
from src.utils.util_h2o import *
from src.utils.specific_util import *
from src.trainer.trainer import *
from tensorboardX import SummaryWriter

import logging

def test (cfg):
    print("Loading dataset...")
    testdata_loader = h2o_build_dataloader(cfg, phase='test')

    model_module = importlib.import_module('src.models.{}'.format(cfg.MODEL.arch))
    model = getattr(model_module, cfg.MODEL.arch)(cfg.MODEL, input_img_size=cfg.DATA.transform.input_size[0],sample_frame_num=cfg.DATA.max_frames,device=cfg.device)
    model = model.to(device=cfg.device)
    model, test_epoch = load_checkpoint(cfg, model)
    model = model.eval()
    
    result_path = os.path.join(cfg.output_dir, cfg.DATA.dataset, cfg.tag, 'test-e{}'.format(test_epoch))
    os.makedirs(result_path, exist_ok=True)
    eval_space = getattr(cfg.TEST, 'eval_space', '3d')

    all_preds, all_gt, all_cam_poses = test_h2o(cfg, model, testdata_loader, os.path.join(result_path, 'test_results.npz'))
    
    all_ades, all_fdes = util_h2o.compute_displacement_errors(all_preds, all_gt, all_cam_poses,
                                                               target=model.target, eval_space=eval_space, use_global=cfg.MODEL.use_global)
    all_dxs, all_dys, all_dzs = util_h2o.compute_block_distances(all_preds, all_gt, all_cam_poses,
                                                               target=model.target, eval_space=eval_space, use_global=cfg.MODEL.use_global)
    
    print_de_table(all_ades, all_fdes, subset='test')
    print_delta_table(all_dxs, all_dys, all_dzs, subset='test')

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
    traindata_loader,valdata_loader=h2o_build_dataloader(cfg,phase='train',trainval_ratio=0.99)
    testdata_loader = h2o_build_dataloader(cfg, phase='test')
   

    model_module = importlib.import_module('src.models.{}'.format(cfg.MODEL.arch))
    model = getattr(model_module, cfg.MODEL.arch)(cfg, input_img_size=cfg.DATA.transform.input_size[0],sample_frame_num=cfg.DATA.max_frames,device=cfg.device)
    model.train()
    model.to(cfg.device)

    import src.models.Losses as loss_module
    criterion = getattr(loss_module, cfg.TRAIN.loss.type)(cfg_train_loss=cfg.TRAIN.loss)
    criterion = criterion.to(device=cfg.device)

    optimizer=get_optimizer(cfg.TRAIN, model.parameters())
    scheduler = get_scheduler(cfg.TRAIN, optimizer)

    min_ade = 1000

    for epoch in range(cfg.TRAIN.epoch):
        avg_batch_loss=train_one_epoch(cfg, model, traindata_loader, criterion, optimizer, writer, epoch)
        
        writer.add_scalar('avg_batch_loss_epoch', avg_batch_loss, epoch)
        logger.info(f'Epoch {epoch}: Loss per batch per sample per timestep= {avg_batch_loss}')

        if (epoch + 1) % cfg.TRAIN.eval_interval == 0 or epoch  == cfg.TRAIN.epoch-1:
            print('==============================================================================')
            with torch.no_grad(): 
                all_preds_val, all_gt_val, all_cam_poses = eval_h2o(cfg, model, valdata_loader, criterion, writer, epoch,logger)
                all_ades_val, all_fdes_val = util_h2o.compute_displacement_errors(all_preds_val, all_gt_val, all_cam_poses, 
                                                                                  target=model.target, eval_space=cfg.TEST.eval_space, use_global=cfg.MODEL.use_global)
        
                print_eval_results(logger, writer, all_ades_val, all_fdes_val, epoch=epoch, loss_train=avg_batch_loss)

                all_preds_val, all_gt_val, all_cam_poses = eval_h2o(cfg, model, testdata_loader, criterion, writer, epoch,logger)
                all_ades_val, all_fdes_val = util_h2o.compute_displacement_errors(all_preds_val, all_gt_val, all_cam_poses, 
                                                                                  target=model.target, eval_space=cfg.TEST.eval_space, use_global=cfg.MODEL.use_global)
        
                print_test_results(logger,writer, all_ades_val, all_fdes_val, epoch=epoch, loss_train=avg_batch_loss)
            print('==============================================================================')



        if (epoch+1)%cfg.TRAIN.snapshot_interval==0 or epoch==cfg.TRAIN.epoch-1:
            mADE_test = np.mean(list(all_ades_val.values()))
            if(mADE_test<min_ade):
                min_ade=mADE_test
                save_dict={'epoch':epoch+1,'model':model.state_dict(),'optimizer':optimizer.state_dict()}
                model_file_path=os.path.join(model_dir,cfg.TRAIN.snapshot_prefix + '%02d.pth'%(epoch + 1))
                save_the_latest(save_dict, model_file_path, topK=30, ignores=getattr(cfg.TRAIN.scheduler, 'lr_decay_epoch', []))


        scheduler.step(epoch=epoch)

    writer.close()   



if __name__ == '__main__':
    cfg=parse_configs()

    set_deterministic(cfg.seed)

    if cfg.test:
        test(cfg)
        
    else:
        train(cfg)