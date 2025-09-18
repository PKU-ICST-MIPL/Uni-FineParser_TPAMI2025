import numpy as np
import torch
import torch.nn as nn

from scipy import stats
from tools import builder, helper
from utils import misc
import time
import pickle

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import wandb
from torch.distributed import all_reduce, ReduceOp
import socket, os


def setup(rank, world_size, args):
    dist.init_process_group(backend='nccl',  init_method='env://', rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    print('world_size: {}, rank: {}'.format(dist.get_world_size(), rank))
    if rank == 0 and args.wandb:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))  
        local_ip = s.getsockname()[0]
        s.close()
        ip_last_segment = local_ip.split('.')[-1]
        
        current_directory = os.getcwd()
        folder_name = os.path.basename(current_directory)
        run_name = f"{ip_last_segment}_{folder_name}"
        
        if args.suffix:
            run_name += '_'+args.suffix
        
        wandb.init(project='TPAMI', name=run_name)
      
    
def train_net(args, world_size, rank):
    setup(rank, world_size,args)
    print('Trainer {} start ... '.format(rank))
    # build dataset
    train_dataset, test_dataset = builder.dataset_builder(args)
    
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset,
                                                                    num_replicas=world_size, rank=rank)
    test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, 
                                                                   num_replicas=world_size, rank=rank, shuffle=False)
    

    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=args.bs_train,
                                                   shuffle=False, num_workers=args.workers,
                                                   pin_memory=False, sampler=train_sampler,
                                                   worker_init_fn=misc.worker_init_fn)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.bs_test,
                                                  shuffle=False, num_workers=args.test_workers,
                                                  pin_memory=False, sampler=test_sampler)

    # build model
    base_model, psnet_model, decoder, group_model = builder.model_builder(args)

    # CUDA
    global use_gpu
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        base_model = base_model.cuda()
        psnet_model = psnet_model.cuda()
        decoder = decoder.cuda()
        group_model = group_model.cuda()
        torch.backends.cudnn.benchmark = True

    base_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(base_model)
    psnet_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(psnet_model)
    decoder = torch.nn.SyncBatchNorm.convert_sync_batchnorm(decoder)
    group_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(group_model)
    

    base_model = torch.nn.parallel.DistributedDataParallel(base_model, device_ids=[rank])
    psnet_model = torch.nn.parallel.DistributedDataParallel(psnet_model, device_ids=[rank])
    decoder = torch.nn.parallel.DistributedDataParallel(decoder, device_ids=[rank]) 
    group_model = torch.nn.parallel.DistributedDataParallel(group_model, device_ids=[rank])

    n_iter_per_epoch = len(train_dataloader)
    optimizer, scheduler = builder.build_opti_sche(base_model, psnet_model, decoder, group_model, args, n_iter_per_epoch)

    start_epoch = 0
    global epoch_best_tas, epoch_best_aqa, rho_best, L2_min, RL2_min
    epoch_best_tas = 0
    epoch_best_aqa = 0
    rho_best = 0
    L2_min = 1000
    RL2_min = 1000

    # resume ckpts
    if args.resume:
        start_epoch, epoch_best_aqa, rho_best, L2_min, RL2_min = builder.resume_train(base_model, psnet_model, decoder, group_model, optimizer, args)
        print('resume ckpts @ %d epoch(rho = %.4f, L2 = %.4f , RL2 = %.4f)'
              % (start_epoch - 1, rho_best, L2_min, RL2_min))

    # loss
    mse = nn.MSELoss().cuda()
    bce = nn.BCELoss().cuda()

    # training phase

    for epoch in range(start_epoch, args.max_epoch):
        train_sampler.set_epoch(epoch)
        
        true_scores = []
        pred_scores = []

        base_model.train()  
        psnet_model.train()
        decoder.train()
        group_model.train()

        if args.fix_bn:
            base_model.apply(misc.fix_bn)
        
        score_key = args.score_key
        difficulties_all = []
        total_loss = [0.0, 0.0, 0.0]
        for idx, (data, target) in enumerate(train_dataloader):
            # num_iter += 1
            opti_flag = True

            # video_1 is query and video_2 is exemplar
            video_1 = data['video'].float().cuda() #[2, 3, 103, 112, 112]
            video_2 = target['video'].float().cuda()
            label_1_tas = data['transits'].float().cuda() + 1
            label_2_tas = target['transits'].float().cuda() + 1
            label_1_score = data[score_key].float().reshape(-1, 1).cuda()
            label_2_score = target[score_key].float().reshape(-1, 1).cuda()
            video_1_mask = data['mask'].float().cuda()
            video_2_mask = target['mask'].float().cuda()
            for bidx in range(len(data['difficulty'])):
                difficulties_all.append(data['difficulty'][bidx].numpy())
            # forward
            
            res = helper.network_forward_train(base_model, psnet_model, decoder, pred_scores,
                                         video_1, label_1_score, video_2, label_2_score, mse, optimizer,
                                         opti_flag, epoch, idx+1, len(train_dataloader),
                                         args, label_1_tas, label_2_tas, bce, rank, group_model, 
                                         scheduler, n_iter_per_epoch, video_1_mask, video_2_mask)
            
            true_scores.extend(data['final_score'].numpy())
            for t in range(len(res)):
                total_loss[t] += res[t]
            
        t_loss = []
        for l in total_loss:
            loss_tensor = torch.tensor(l).cuda()
            dist.all_reduce(loss_tensor, op=ReduceOp.SUM)
            t_loss.append(loss_tensor)
        
        # evaluation results
        if not args.score_key == 'final_score':
            for i in range(len(difficulties_all)):
                pred_scores[i] = pred_scores[i]*difficulties_all[i]
            assert len(pred_scores) == len(difficulties_all)

        pred_scores_tensor = torch.tensor(pred_scores).cuda()
        true_scores_tensor = torch.tensor(true_scores).cuda()
        
        gathered_pred_scores = [torch.zeros_like(pred_scores_tensor) for _ in range(dist.get_world_size())]
        gathered_true_scores = [torch.zeros_like(true_scores_tensor) for _ in range(dist.get_world_size())]
        
        dist.all_gather(gathered_pred_scores, pred_scores_tensor)
        dist.all_gather(gathered_true_scores, true_scores_tensor)

        if rank == 0:
            gathered_pred_scores = torch.cat(gathered_pred_scores).cpu().numpy()
            gathered_true_scores = torch.cat(gathered_true_scores).cpu().numpy()
            rho, p = stats.spearmanr(gathered_pred_scores, gathered_true_scores)
            L2 = np.power(gathered_pred_scores - gathered_true_scores, 2).sum() / gathered_true_scores.shape[0]
            RL2 = np.power((gathered_pred_scores - gathered_true_scores) / (gathered_true_scores.max() - gathered_true_scores.min()), 2).sum() / gathered_true_scores.shape[0]

            print('[Training] EPOCH: %d, correlation: %.4f, L2: %.4f, RL2: %.4f, lr1: %.4f, lr2: %.4f'%(epoch, rho, L2, RL2, 
                optimizer.param_groups[0]['lr'],  optimizer.param_groups[1]['lr']))
            print('[Training] EPOCH: %d, Loss_aqa: %.6f, Loss_mask: %.6f, Loss_mask: %.6f' % (epoch, t_loss[0], t_loss[1], t_loss[2]))
            
            if args.wandb:
                wandb.log({
                    'train/correlation': rho,
                    'train/L2': L2,
                    'train/RL2': RL2,
                    'train/Epoch_Loss_aqa': t_loss[0],
                    'train/Epoch_Loss_mask': t_loss[3],
                    'train/Epoch_Loss_mask_kl': t_loss[4],
                    'train/Epoch_Loss': sum(t_loss)
                })

        if epoch == 0 or 10<=epoch<89 and (epoch+1)%3==0 or epoch >= 89:
            validate(base_model, psnet_model, decoder, group_model, test_dataloader, 
                     epoch, optimizer, args, rank)
            if rank == 0:
                print('[TEST] EPOCH: %d, best correlation: %.6f, best L2: %.6f, best RL2: %.6f' % (epoch_best_aqa,
                                                                                                rho_best, L2_min, RL2_min))

        if rank == 0:
            helper.save_checkpoint(base_model, psnet_model, decoder, group_model, optimizer, epoch,
                               epoch_best_aqa, rho_best, L2_min, RL2_min, 'last', args)
        # scheduler lr
        if scheduler:
            scheduler.step(epoch)


def validate(base_model, psnet_model, decoder, group_model,test_dataloader, 
             epoch, optimizer, args, rank):

    if rank == 0:
        print("Start validating epoch {}, torch.barrier... ".format(epoch))
    torch.distributed.barrier()
    global use_gpu
    global epoch_best_aqa, rho_best, L2_min, RL2_min, epoch_best_tas

    true_scores = []
    pred_scores = []

    base_model.eval()  
    psnet_model.eval()
    decoder.eval()
    group_model.eval()
    
    mse = nn.MSELoss().cuda()
    bce = nn.BCELoss().cuda()

    batch_num = len(test_dataloader)
    tol_loss = [0.0,0.0,0.0]
    with torch.no_grad():
        datatime_start = time.time()
        score_key = args.score_key
        difficulties_all = []
        for batch_idx, (data, targets) in enumerate(test_dataloader, 0): 
            datatime = time.time() - datatime_start
            start = time.time()

            pred_score_list = []
            difficulties_all.extend(data['difficulty'].numpy())
            
            for target_idx, target in enumerate(targets):
                video_1 = data['video'].float().cuda()
                video_2_list = target['video'].float().cuda()
                label_1_tas = data['transits'].float().cuda() + 1
                label_2_tas_list = target['transits'].float().cuda() + 1
                label_1_score = data[score_key].float().reshape(-1, 1).cuda()
                label_2_score_list = target[score_key].float().reshape(-1, 1).cuda() 
                video_1_mask = data['mask'].float().cuda()
                video_2_mask_list = target['mask'].float().cuda()

                res = helper.network_forward_test(base_model, psnet_model, decoder, pred_score_list,
                                            video_1, video_2_list, label_2_score_list,
                                            args, label_1_tas, label_2_tas_list,
                                            rank, group_model, mse, bce, label_1_score,
                                            video_1_mask, video_2_mask_list)
                for t in range(len(res)):
                    tol_loss[t] += res[t]
        
            pred_scores.extend(torch.cat(pred_score_list, dim=-1).mean(1).detach().cpu().numpy().tolist())
            
            true_scores.extend(data['final_score'].numpy())
            
            batch_time = time.time() - start
            if rank == 0 and batch_idx % args.print_freq == 0:
                print('[TEST][%d/%d][%d/%d] \t Batch_time %.2f \t Data_time %.2f'
                    % (epoch, args.max_epoch, batch_idx, batch_num, batch_time, datatime))
            datatime_start = time.time()
        
        # evaluation results
        if not args.score_key == 'final_score':
            for i in range(len(difficulties_all)):
                pred_scores[i] = pred_scores[i]*difficulties_all[i].item()
            assert len(pred_scores) == len(difficulties_all)
        
        pred_scores = np.array(pred_scores)
        true_scores = np.array(true_scores)
        
        pred_scores_tensor = torch.tensor(pred_scores).cuda()
        true_scores_tensor = torch.tensor(true_scores).cuda()
        
        gathered_pred_scores = [torch.zeros_like(pred_scores_tensor) for _ in range(dist.get_world_size())]
        gathered_true_scores = [torch.zeros_like(true_scores_tensor) for _ in range(dist.get_world_size())]
        
        dist.all_gather(gathered_pred_scores, pred_scores_tensor)
        dist.all_gather(gathered_true_scores, true_scores_tensor)
        
            
        t_loss = []
        for l in tol_loss:
            loss_tensor = torch.tensor(l).cuda()
            dist.all_reduce(loss_tensor, op=ReduceOp.SUM)
            t_loss.append(loss_tensor)
        
        if rank == 0:
            gathered_pred_scores = torch.cat(gathered_pred_scores).cpu().numpy()
            gathered_true_scores = torch.cat(gathered_true_scores).cpu().numpy()
            rho, p = stats.spearmanr(gathered_pred_scores, gathered_true_scores)
            L2 = np.power(gathered_pred_scores - gathered_true_scores, 2).sum() / gathered_true_scores.shape[0]
            RL2 = np.power((gathered_pred_scores - gathered_true_scores) / (gathered_true_scores.max() - gathered_true_scores.min()), 2).sum() / gathered_true_scores.shape[0]

            if L2_min > L2:
                L2_min = L2
            if RL2_min > RL2:
                RL2_min = RL2
            if rho > rho_best:
                rho_best = rho
                epoch_best_aqa = epoch
                print('-----New best found!-----')
                helper.save_checkpoint(base_model, psnet_model, decoder, group_model, optimizer, epoch, epoch_best_aqa,
                                    rho_best, L2_min, RL2_min, 'best', args)
            helper.save_outputs(gathered_pred_scores, gathered_true_scores, args, epoch)
            print('gathered pred length: {}, true length: {}'.format(gathered_pred_scores.shape[0], gathered_true_scores.shape[0]))
            print('[TEST] EPOCH: %d, correlation: %.6f, L2: %.6f, RL2: %.6f' % (epoch, rho, L2, RL2))
            print('[TEST] EPOCH: %d, loss_aqa: %.4f \t '
              'loss_mask: %0.4f \t loss_kl: %0.4f'
              % (epoch, tol_loss[0], tol_loss[1], tol_loss[2]))
            if args.wandb:
                wandb.log({
                    'test/correlation': rho,
                    'test/L2': L2,
                    'test/RL2': RL2,
                    'test/loss_aqa': tol_loss[0],
                    'test/loss_mask': tol_loss[3],
                    'test/loss_kl': tol_loss[4],
                    'test/loss':sum(tol_loss),
                    'test/best_correlation': rho_best,
                    'test/best_RL2': RL2_min
                })
            
