import os, sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "../"))

import torch
import torch.optim as optim
from models import I3D_backbone, ActionDecoder, PairEncoder
from utils.misc import import_class
from torchvideotransforms import video_transforms, volume_transforms
from models import MLP_score
from timm.scheduler.cosine_lr import CosineLRScheduler
import random, PIL

def get_video_trans():
    train_trans = DualCompose([
        DualRandomHorizontalFlip(),
        DualResize((455, 256)),
        DualRandomCrop(224),
        DualClipToTensor(),
        DualNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_trans = DualCompose([
        DualResize((455, 256)),
        DualCenterCrop(224),
        DualClipToTensor(),
        DualNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_trans, test_trans

def dataset_builder(args):
    train_trans, test_trans = get_video_trans()
    Dataset = import_class("datasets." + args.benchmark)
    train_dataset = Dataset(args, transform=train_trans, subset='train')
    test_dataset = Dataset(args, transform=test_trans, subset='test')
    return train_dataset, test_dataset

def model_builder(args):
    base_model = I3D_backbone(I3D_class=400)
    base_model.load_pretrain(args.pretrained_i3d_weight)
    PSNet_model = ActionDecoder(num_cluster=6+args.num_cluster, d_model=args.d_model, d_ffn=512)
    Decoder_vit = PairEncoder(256)
    group_model = MLP_score(in_channel=256, out_channel=1)
    return base_model, PSNet_model, Decoder_vit, group_model

def build_opti_sche(base_model, psnet_model, decoder, group_model, args, n_iter_per_epoch):
    if args.optimizer == 'Adam':
        optimizer = optim.Adam([
            {'params': base_model.parameters(), 'lr': args.base_lr * args.lr_factor},
            {'params': psnet_model.parameters(),  'lr': args.base_lr * args.lr_factor},
            {'params': decoder.parameters(),'lr': args.base_lr * args.lr_factor},
            {'params': group_model.parameters()}
        ], lr=args.base_lr, weight_decay=args.weight_decay)
    else:
        raise NotImplementedError()

    if not args.resume:
        scheduler = CosineLRScheduler(
                optimizer,
                t_initial=args.cycle_epoch * n_iter_per_epoch,
                lr_min=args.base_lr * args.lr_factor,
                warmup_lr_init=0.5 * args.base_lr * args.lr_factor,
                warmup_t=args.warmup_epochs * n_iter_per_epoch,
                cycle_limit=args.cycle_limit,
                t_in_epochs=False,
        )
    else:
        scheduler = CosineLRScheduler(
                optimizer,
                t_initial=args.cycle_epoch * n_iter_per_epoch,
                lr_min=args.base_lr * args.lr_factor,
                cycle_limit=args.cycle_limit,
                t_in_epochs=False,
        )
    return optimizer, scheduler


def resume_train(base_model, psnet_model, decoder, group_model, optimizer, args):
    ckpt_path = os.path.join(args.experiment_path, 'best.pth')
    if not os.path.exists(ckpt_path):
        print('no checkpoint file from path %s...' % ckpt_path)
        return 0, 0, 0, 1000, 1000
    print('Loading weights from %s...' % ckpt_path)

    # load state dict
    state_dict = torch.load(ckpt_path, map_location='cpu')

    # parameter resume of base model
    base_ckpt = {k: v for k, v in state_dict['base_model'].items()}
    base_model.load_state_dict(base_ckpt)

    psnet_ckpt = {k: v for k, v in state_dict['psnet_model'].items()}
    psnet_model.load_state_dict(psnet_ckpt)

    decoder_ckpt = {k: v for k, v in state_dict['decoder'].items()}
    decoder.load_state_dict(decoder_ckpt)
    
    group_model_ckpt = {k: v for k, v in state_dict['group_model'].items()}
    group_model.load_state_dict(group_model_ckpt)

    # optimizer
    optimizer.load_state_dict(state_dict['optimizer'])

    # parameter
    start_epoch = state_dict['epoch'] + 1
    epoch_best_aqa = state_dict['epoch_best_aqa']
    rho_best = state_dict['rho_best']
    L2_min = state_dict['L2_min']
    RL2_min = state_dict['RL2_min']

    return start_epoch, epoch_best_aqa, rho_best, L2_min, RL2_min


def load_model(base_model, psnet_model, decoder, regressor_delta, args):
    ckpt_path = args.ckpts
    if not os.path.exists(ckpt_path):
        raise NotImplementedError('no checkpoint file from path %s...' % ckpt_path)
    print('Loading weights from %s...' % ckpt_path)

    # load state dict
    state_dict = torch.load(ckpt_path,map_location='cpu')

    # parameter resume of base model
    base_ckpt = {k.replace("module.", ""): v for k, v in state_dict['base_model'].items()}
    base_model.load_state_dict(base_ckpt)
    psnet_model_ckpt = {k.replace("module.", ""): v for k, v in state_dict['psnet_model'].items()}
    psnet_model.load_state_dict(psnet_model_ckpt)
    decoder_ckpt = {k.replace("module.", ""): v for k, v in state_dict['decoder'].items()}
    decoder.load_state_dict(decoder_ckpt)
    regressor_delta_ckpt = {k.replace("module.", ""): v for k, v in state_dict['regressor_delta'].items()}
    regressor_delta.load_state_dict(regressor_delta_ckpt)

    epoch_best_aqa = state_dict['epoch_best_aqa']
    rho_best = state_dict['rho_best']
    L2_min = state_dict['L2_min']
    RL2_min = state_dict['RL2_min']
    print('ckpts @ %d epoch(rho = %.4f, L2 = %.4f , RL2 = %.4f)' % (epoch_best_aqa - 1, rho_best,  L2_min, RL2_min))
    return



class DualRandomHorizontalFlip:
    def __call__(self, img, mask):
        if random.random() < 0.5:
            return [
                    img_.transpose(PIL.Image.FLIP_LEFT_RIGHT) for img_ in img
                ], [ mask_.transpose(PIL.Image.FLIP_LEFT_RIGHT) for mask_ in mask]
            
        return img, mask

class DualCenterCrop:
    def __init__(self, size):
        self.trans = video_transforms.CenterCrop(size)

    def __call__(self, img, mask):
        cropped_img = self.trans(img)
        cropped_mask = self.trans(mask)

        return cropped_img, cropped_mask

class DualResize:
    def __init__(self, size):
        self.trans = video_transforms.Resize(size)

    def __call__(self, img, mask):
        return self.trans(img), self.trans(mask)


class DualRandomCrop:
    def __init__(self, size):
        self.size = (size, size)

    def __call__(self, img, mask):
        im_w, im_h = img[0].size
        h, w = self.size 
        x1 = random.randint(0, im_w - w)
        y1 = random.randint(0, im_h - h)

        return  [img_.crop((x1, y1, x1+w, y1+h)) for img_ in img],\
              [mask_.crop((x1, y1, x1+w, y1+h)) for mask_ in mask]

class DualNormalize:
    def __init__(self, mean, std):
        self.trans =  video_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.trans_mask = video_transforms.Normalize(mean=[0.5], std=[0.5])

    def __call__(self, img, mask):
        return self.trans(img), mask # self.trans_mask(mask)

class DualClipToTensor:
    def __init__(self):
        self.trans = volume_transforms.ClipToTensor()
        self.trans_mask = volume_transforms.ClipToTensor(channel_nb=1)
    def __call__(self, img, mask):
        return self.trans(img), self.trans_mask(mask)

class DualCompose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, mask):
        for t in self.transforms:
            img, mask = t(img, mask)
        return img, mask
