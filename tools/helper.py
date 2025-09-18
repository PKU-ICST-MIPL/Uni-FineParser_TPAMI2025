import os, sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "../"))

import torch
import torch.nn as nn
import time
import numpy as np
import wandb
import torch.distributed as dist
import torch.nn.functional as F


def reduce_tensor(tensor):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= dist.get_world_size()
    return rt

mse_for_mask = nn.MSELoss()
kl_for_mask = nn.KLDivLoss(reduction='batchmean')
end = time.time()

def get_attn_mask(transit_step, args):
    attn_mask = torch.ones((transit_step.shape[0], 6+args.num_cluster, 20)).bool()
    
    st_ed = transit_step // 5
    st = torch.clamp(st_ed[:,0], min=1)
    ed = torch.clamp(st_ed[:,1], max=18)
    idx = [(1+st)//2, st, (st+ed)//2, ed, (ed+19)//2]
    transit_idx = torch.cat([i.unsqueeze(0) for i in idx], dim=0).transpose(0,1)  
        
    for bidx in range(transit_step.shape[0]):
        idx = [int(transit_idx[bidx, i].item()) for i in range(transit_idx.shape[-1])]
        for i in range(1,5):
            if idx[i] == idx[i-1]:
                idx[i] += 1
        
        for i in range(idx[0]):
            attn_mask[bidx, 0, i] = False
        for i in range(idx[0], idx[1]):
            attn_mask[bidx, 1, i] = False
        for i in range(idx[1], idx[2]):
            attn_mask[bidx, 2, i] = False
        for i in range(idx[2], idx[3]):
            attn_mask[bidx, 3, i] = False
        for i in range(idx[3], idx[4]):
            attn_mask[bidx, 4, i] = False
        for i in range(idx[4], 20):
            attn_mask[bidx, 5, i] = False
    return attn_mask.cuda()

def get_attn_mask_loss(mask, attn): # [8, 20, 1, 8, 112, 112]
    h, w = attn.shape[-2], attn.shape[-1]
    start_idx = [0,2,4,6]
    mask = torch.cat([(mask[:,:,:,i]+mask[:,:,:,i+1]).unsqueeze(3) for i in start_idx], dim=3) # [8, 20, 1, 4, 112, 112]
    mask = torch.clamp(mask, min=0, max=1)
    B, L, C, T, H, W = mask.shape
    mask = mask.view((-1, H, W))
    mask_re = F.adaptive_avg_pool2d(mask, (h, w))
    mask_re = mask_re.view(mask.shape[0], -1)
    attn = attn.view(mask.shape[0], -1)
    
    mask_re += 1e-12
    max_ele = torch.max(mask_re, dim=1)[0].unsqueeze(1) # [160, 1]
    mask_re = mask_re/max_ele
    return mse_for_mask(attn, mask_re)

def generate_gaussian_tensor(mask, std_dev=1):
    mask = mask.transpose(-1,-2)
    bs, seq_len, _ = mask.shape
    new_tensor = np.zeros_like(mask, dtype=float)  

    for b in range(bs):  
        for number in range(mask.shape[2]):  
            false_indices = np.where(mask[b, :, number] == False)[0] 
            if false_indices.size > 0: 
                start = false_indices[0]
                end = false_indices[-1]
                mid_point = (start + end) / 2.0  
                tmp = []
                for i in range(start, end + 1):
                    distance = i - mid_point

                    gaussian_value = np.exp(-distance**2 / (2 * std_dev**2))
                    new_tensor[b, i, number] = gaussian_value
                    tmp.append(gaussian_value)
    return torch.tensor(new_tensor).transpose(-1,-2)

# 时间维度的attn mask
def get_kl_mask_loss(mask, attn):
    label = generate_gaussian_tensor(mask.cpu()).cuda()
    label = label.masked_fill(mask, -1e5)
    label = F.softmax(label, dim=-1)

    re_mask = torch.cat([label, label], dim=0)
    return kl_for_mask(attn.transpose(-1,-2).log(), re_mask)

def network_forward_train(base_model, psnet_model, decoder, pred_scores,
                          video_1, label_1_score, video_2, label_2_score, mse, optimizer, opti_flag,
                          epoch, batch_idx, batch_num, args, label_1_tas, label_2_tas, bce,
                          rank, group_model, scheduler, n_iter_per_epoch, 
                          video_1_mask, video_2_mask):

    global end
    start = time.time()
    data_time = start - end

    com_feature_12, com_feamap_12, com_attn_12 = base_model(video_1, video_2)
    video_1_fea, video_2_fea = torch.chunk(com_feature_12, 2)
    
    attn_mask1 = get_attn_mask(label_1_tas,args) # [4, 3, 20]
    attn_mask2 = get_attn_mask(label_2_tas,args)
    video_1_fea, attn1 = psnet_model(video_1_fea) # [4, 3, 512],[4, 40, 3]
    video_2_fea, attn2 = psnet_model(video_2_fea)
    query_attn = torch.cat([attn1, attn2], dim=0)
    
    decoder_12 = decoder(video_1_fea, video_2_fea) # [1,512]
    decoder_21 = decoder(video_2_fea, video_1_fea)
    
    decoder_12_21 = torch.cat([decoder_12, decoder_21], 0) # [2, 15, 64]
    
    delta = group_model(decoder_12_21)
    delta = delta.mean(1)
    
    loss_aqa = mse(delta[:delta.shape[0] // 2], (label_1_score - label_2_score)) \
        + mse(delta[delta.shape[0] // 2:], (label_2_score - label_1_score))
            
    attn_mask_loss = 0.0
    attn_mask_loss = get_attn_mask_loss(torch.cat([video_1_mask, video_2_mask], dim=0), com_attn_12)
    
    attn_mask_kl_loss = 0.0
    attn_mask_kl_loss = get_kl_mask_loss(attn_mask1, attn1)
    attn_mask_kl_loss += get_kl_mask_loss(attn_mask2, attn2)

    loss = loss_aqa + attn_mask_loss + attn_mask_kl_loss

    loss.backward()
    if  ((batch_idx) % args.update_iter == 0 or batch_idx==batch_num):
        optimizer.step()
        optimizer.zero_grad()    
        
    if scheduler:
        scheduler.step_update(epoch * n_iter_per_epoch + batch_idx)

    score = (delta[:delta.shape[0] // 2].detach() + label_2_score)  
    pred_scores.extend([i.item() for i in score])

    end = time.time()
    batch_time = end - start
    
    if batch_idx % args.log_freq == 0:
        l_reg = reduce_tensor(loss_aqa)
        l_kl = reduce_tensor(attn_mask_kl_loss)
        l_mask = reduce_tensor(attn_mask_loss)
        l = reduce_tensor(loss)
        
        if rank == 0:
            if args.wandb:
                wandb.log({
                    'training/lr1': optimizer.param_groups[0]['lr'],
                    'training/lr2': optimizer.param_groups[-1]['lr'],
                    'training/loss_aqa': l_reg,
                    'training/loss_mask': l_mask,
                    'training/loss_mask_kl': l_kl,
                    'training/loss': l,
                    'training/batch_time': batch_time,
                    'training/data_time': data_time,
                })
            if batch_idx % args.print_freq == 0:
                
                print('[Training][%d/%d][%d/%d] \t Batch_time: %.2f \t Batch_loss: %.4f \t '
                    'lr1 : %0.5f \t lr2 : %0.5f'
                    % (epoch, args.max_epoch, batch_idx, batch_num, batch_time, l, 
                        optimizer.param_groups[0]['lr'], optimizer.param_groups[-1]['lr']))
                print('[Loss] \t loss_aqa: %.4f \t'
                    'loss_mask : %0.4f \t loss_kl : %0.4f'
                    % ( l_reg, l_mask, l_kl))
    return loss_aqa.item(), attn_mask_loss.item(), attn_mask_kl_loss.item()


def network_forward_test(base_model, psnet_model, decoder, pred_scores,
                         video_1, video_2, label_2_score,
                         args, label_1_tas, label_2_tas,
                         rank, group_model, mse, 
                         bce, label_1_score, video_1_mask, video_2_mask):
    t_loss_reg, t_loss_mask, t_loss_kl = 0.0, 0.0, 0.0

    com_feature_12, com_feamap_12, com_attn_12 = base_model(video_1, video_2) 
    video_1_fea, video_2_fea = torch.chunk(com_feature_12, 2)
    
    attn_mask1 = get_attn_mask(label_1_tas,args)
    attn_mask2 = get_attn_mask(label_2_tas,args)
    video_1_fea, attn1 = psnet_model(video_1_fea) # [4, 5, 256]
    video_2_fea, attn2 = psnet_model(video_2_fea)
    
    decoder_21 = decoder(video_1_fea, video_2_fea)

    delta = group_model(decoder_21)
    
    delta = delta.mean(1)
    
    attn_mask_loss = 0.0
    attn_mask_loss = get_attn_mask_loss(torch.cat([video_1_mask, video_2_mask], dim=0), com_attn_12)
    
    attn_mask_kl_loss = 0.0
    attn_mask_kl_loss = get_kl_mask_loss(attn_mask1, attn1)
    attn_mask_kl_loss += get_kl_mask_loss(attn_mask2, attn2)

    loss_aqa = mse(delta, (label_1_score - label_2_score))
    t_loss_reg += loss_aqa.item()
    
    t_loss_mask += attn_mask_loss.item()
    t_loss_kl += attn_mask_kl_loss.item()
           
    score = (delta.detach() + label_2_score)   # [4, 1]
    pred_scores.append(score)
    
    
    return [t_loss_reg, t_loss_mask, t_loss_kl]


def save_checkpoint(base_model, psnet_model, decoder, group_model, optimizer, epoch,
                    epoch_best_aqa, rho_best, L2_min, RL2_min, prefix, args):
    if args.test:
        return
    torch.save({
        'base_model': base_model.state_dict(),
        'psnet_model': psnet_model.state_dict(),
        'decoder': decoder.state_dict(),
        'group_model': group_model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'epoch_best_aqa': epoch_best_aqa,
        'rho_best': rho_best,
        'L2_min': L2_min,
        'RL2_min': RL2_min,
    }, os.path.join(args.experiment_path, prefix + '.pth'))


def save_outputs(pred_scores, true_scores, args, epoch):
    save_path_pred = os.path.join(args.experiment_path, f'pred_{epoch}.npy')
    save_path_true = os.path.join(args.experiment_path, f'true_{epoch}.npy')
    np.save(save_path_pred, pred_scores)
    np.save(save_path_true, true_scores)