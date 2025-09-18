import torch.nn as nn
import torch
from .i3d import I3D
import logging
import torchvision

class VideoEncoder(nn.Module):
    def __init__(self, in_channel=3, out_channel=64):
        super(VideoEncoder, self).__init__()
        resnet = torchvision.models.resnet34(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

    def forward(self, x):
        x1 = x[:, :, :, x.shape[3]//2-1] # [2, 20, 3, 112, 112]
        BS, L, C, H, W = x1.shape
        out1 = self.backbone(x1.view(-1, C, H, W)) # [40, 512, 1, 1]
        N, C, H, W = out1.shape
        out1 = out1.view(BS, L, C) # [2, 20, 512]
        
        x2 = x[:, :, :, x.shape[3]//2] # [2, 20, 3, 112, 112]
        BS, L, C, H, W = x2.shape
        out2 = self.backbone(x2.view(-1, C, H, W)) # [40, 512, 1, 1]
        N, C, H, W = out2.shape
        out2 = out2.view(BS, L, C) # [2, 20, 512]
        
        return torch.cat([out1, out2], dim=-1)

class I3D_backbone(nn.Module):
    def __init__(self, I3D_class):
        super(I3D_backbone, self).__init__()
        print('Using I3D backbone')
        self.backbone = I3D(num_classes=I3D_class, modality='rgb', dropout_prob=0.5)
        self.frame_encoder = VideoEncoder()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
    def load_pretrain(self, I3D_ckpt_path):
        state_dict = (torch.load(I3D_ckpt_path))
        ks = ["conv3d_0c_1x1.conv3d.weight", "conv3d_0c_1x1.conv3d.bias"]
        for k in ks:
            del state_dict[k]
        self.backbone.load_state_dict(state_dict, strict=False)
        print('loading ckpt done')

    def forward(self, video_1, video_2):

        video_pack = torch.cat([video_1, video_2], dim=0) # ([2, 20, 3, 8, 112, 112])
        bs, len_video, C, F, H, W = video_pack.size()
        _, total_feature, tol_attn = self.backbone(video_pack.view((-1, C, F, H, W))) # [160, 1024, 1, 4, 4], [160, 1024, 1, 1, 1]

        total_feature = total_feature.view((bs, len_video, -1)) # [2, 20, 1024] 
        static_fea = self.frame_encoder(video_pack) # # [2, 20, 1024]
        
        total_feamap_h = total_feature+static_fea
                
        return total_feamap_h.view((bs, len_video, -1)), None, tol_attn