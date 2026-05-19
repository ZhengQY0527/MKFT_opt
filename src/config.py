import argparse
import yaml
from easydict import EasyDict
from pprint import pformat
import os
import torch
import datetime
def parse_configs(phase='train'):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='',
                        help='The relative path of dataset.')
    parser.add_argument('--gpus', type=str, default="2",
                        help="The delimited list of GPU IDs separated with comma. Default: '0'.")
    parser.add_argument('--num_workers', type=int, default=0, metavar='N',
                        help='The number of workers to load dataset. Default: 4')
    parser.add_argument('--test', action='store_true',
                        help='If specified, run the evaluation only.')
    parser.add_argument('--tag', type=str, default=datetime.datetime.now().strftime('%Y%m%d%H%M%S'),
                        help='The tag to save model results')
    args = parser.parse_args()
    if args.test:
        phase = 'test'
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = EasyDict(yaml.safe_load(f))
    cfg.update(vars(args))
    device = torch.device(f'cuda:{cfg.gpus}') if torch.cuda.is_available() else torch.device('cpu')
    cfg.update(device=device)
    cfg.MODEL.update(device=device)
    root_path = os.path.dirname(__file__)
    cfg.update(root_path=root_path)
    if phase == 'train':
        exp_dir = os.path.join(cfg.output_dir, cfg.DATA.dataset, cfg.tag)
        os.makedirs(exp_dir, exist_ok=True)
        import shutil
        try:
            shutil.copy(args.config, exp_dir)
        except shutil.SameFileError:
            print("Source and destination represents the same file.")
    if phase == 'test' and hasattr(cfg.DATA, 'load_all'):
        pass
    return cfg
if __name__ == '__main__':
    cfg=parse_configs()
    print(111)