import torch
import yacs.config
# from .model import gaze_network
from .causal_model import gaze_causal_network
import os
os.environ['CUDA_VISIBLE_DEVICES'] = "0"

def create_model(config: yacs.config.CfgNode) -> torch.nn.Module:
    # dataset_name = config.mode.lower()  # option: MPIIGaze, MPIIFaceGaze
    # module = importlib.import_module(  # 动态导入指定模块
    #     f'gaze_estimation.models.{dataset_name}.{config.model.name}')
    # model = module.Model(config)
    model = gaze_causal_network()
    model = torch.nn.DataParallel(model)
    device = torch.device(config.device)
    model.to(device)
    return model
