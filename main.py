import os
import sys
import torch
from tools import train_net
from utils import parser
import numpy as np
import random
import torch.distributed as dist

def main():

    args = parser.get_args()
    parser.setup(args)    
    print(args)
    
    train_net(args, world_size, rank)

def init_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'

    torch.use_deterministic_algorithms(True, warn_only=True)
    

if __name__ == '__main__':
    rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    init_seed(10086+rank)
    main()