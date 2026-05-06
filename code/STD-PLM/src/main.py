import numpy as np
import torch
import torch.nn as nn
import argparse
import yaml
import os
import shutil
import sys
from utils.utils import get_time_str,check_dir,draw_loss_line,draw_mape_node,get_randmask,get_block_mask, cal_shortest_path_length
from logger import getlogger
from model.model import STALLM
from model.llm import Phi2,GPT2,LLAMA3,Transformer
from data.data import load_data
from utils.metrics import MAE_torch,RMSE_torch,MAPE_torch,MAPE_torch_node,cal_metrics
from utils.argsinit import InitArgs
import copy
from torch.optim.lr_scheduler import ExponentialLR
import nni
import random
import uuid

random_str = lambda : uuid.uuid4().hex[:6]

def format_metric_dict(metric_dict):
    if not metric_dict:
        return ""
    items = [f"{k}:{v:.6f}" for k, v in sorted(metric_dict.items())]
    return " ".join(items)

def set_random_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def snapshot_runtime_files(log_dir: str, run_script: str = None):
    src_dir = os.path.dirname(os.path.abspath(__file__))
    snapshot_src_dir = os.path.join(log_dir, 'src')
    shutil.copytree(
        src_dir,
        snapshot_src_dir,
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo')
    )

    if run_script is not None:
        run_script_path = os.path.abspath(run_script)
        if os.path.isfile(run_script_path):
            script_dir = os.path.join(log_dir, 'scripts')
            check_dir(script_dir, mkdir=True)
            shutil.copy2(run_script_path, os.path.join(script_dir, os.path.basename(run_script_path)))

    with open(os.path.join(log_dir, 'command.txt'), 'w', encoding='utf-8') as f:
        f.write(' '.join(sys.argv) + '\n')

def TrainEpoch(loader, model, optim, loss_fn,  prompt_prefix,scaler, need_step : bool):
    if need_step:
        model.train()
    else :
        model.eval()
        
    loss_item = 0
    count = 0   
    metric_sums = {}
    metric_counts = {}
    
    for input, target, timestamp,cond_mask,ob_mask in loader:  
        #(B,T,N,F)
        B,T,N,F = input.shape

        if args.task == 'prediction':
            cond_mask = ob_mask[:,:T] #get_randmask(cond_mask,0,0.1)
        if args.trainset_dynamic_missing and need_step:
            cond_mask = get_randmask(cond_mask,0,0.1)

        input = torch.where(cond_mask==0,0,input)
        input = input.permute(0,2,1,3).contiguous().view(B,N,-1)

        predict,other_loss = model(input,timestamp,prompt_prefix,cond_mask)

        predict = predict.view(B,N,-1,args.output_dim).permute(0,2,1,3).contiguous()
        predict = scaler.inverse_transform(predict)


        if args.task != 'prediction':
            cond_mask = torch.concat((cond_mask,torch.zeros(B,ob_mask.shape[1]-cond_mask.shape[1],N,F).cuda()),dim=1)
            eval_mask = (ob_mask - cond_mask).bool()[...,:args.output_dim]
        else:
            eval_mask = ob_mask[:,-args.predict_len:].bool()[...,:args.output_dim]
        
        loss = loss_fn(predict[eval_mask],target[eval_mask])

        loss_item += loss.item()
        count += 1

        aux_losses = []
        for l in other_loss:
            if isinstance(l, (tuple, list)) and len(l) == 2 and isinstance(l[0], str):
                name, value = l
                metric_sums[name] = metric_sums.get(name, 0.0) + float(value.detach().item())
                metric_counts[name] = metric_counts.get(name, 0) + 1
            else:
                aux_losses.append(l)

        if need_step:

            optim.zero_grad()

            L = loss

            for l in aux_losses:
                L += l
                
            L.backward()

            optim.step()

    if count:
        loss_item /= count

    avg_metrics = {k: metric_sums[k] / max(metric_counts[k], 1) for k in metric_sums}

    return loss_item, avg_metrics

def TestEpoch(loader, model,  prompt_prefix, scaler, save=False):
    

    with torch.no_grad():
        model.eval()
        targets = []
        predicts = []
        eval_masks = []

        for input, target, timestamp,cond_mask,ob_mask in loader:
            B,T,N,F = input.shape


            input = torch.where(cond_mask==0,0,input)
            input = input.permute(0,2,1,3).contiguous().view(B,N,-1)


            predict,_ = model(input,timestamp,prompt_prefix,cond_mask)

            predict = predict.view(B,N,-1,args.output_dim).permute(0,2,1,3).contiguous()

            if args.task != 'prediction':
                cond_mask = torch.concat((cond_mask,torch.zeros(B,ob_mask.shape[1]-cond_mask.shape[1],N,F).cuda()),dim=1)
                eval_mask = (ob_mask - cond_mask).bool()[...,:args.output_dim]
            else:
                eval_mask = ob_mask[:,-args.predict_len:].bool()[...,:args.output_dim]

            targets.append(target.detach())
            predicts.append(predict.detach())
            eval_masks.append(eval_mask.detach())

        targets = torch.concat(targets,dim = 0)
        predicts = torch.concat(predicts,dim = 0)
        eval_masks = torch.concat(eval_masks,dim = 0)

        #targets = scaler.inverse_transform(targets)
        predicts = scaler.inverse_transform(predicts)

        mae_recon, mae_pred = None, None
        rmse_recon, rmse_pred = None, None
        mape_recon, mape_pred = None, None

        if args.task in ['all','imputation']:
            eval_mask = eval_masks[:,:args.sample_len]
            # mae_recon = MAE_torch(pred=predicts[:,:args.sample_len][eval_mask],true=targets[:,:args.sample_len][eval_mask])
            # rmse_recon = RMSE_torch(pred=predicts[:,:args.sample_len][eval_mask],true=targets[:,:args.sample_len][eval_mask])
            # mape_recon = MAPE_torch(pred=predicts[:,:args.sample_len][eval_mask],true=targets[:,:args.sample_len][eval_mask])

            mae_recon, rmse_recon, mape_recon, _,_ = cal_metrics(predicts=predicts[:,:args.sample_len],targets=targets[:,:args.sample_len],eval_mask=eval_mask)
        
        if args.task in ['all','prediction']:
            eval_mask = eval_masks[:,-args.predict_len:]
            # mae_pred = MAE_torch(pred=predicts[:,-args.predict_len:][eval_mask],true=targets[:,-args.predict_len:][eval_mask])
            # rmse_pred = RMSE_torch(pred=predicts[:,-args.predict_len:][eval_mask],true=targets[:,-args.predict_len:][eval_mask])
            # mape_pred = MAPE_torch(pred=predicts[:,-args.predict_len:][eval_mask],true=targets[:,-args.predict_len:][eval_mask])

            mae_pred, rmse_pred, mape_pred, _,_ = cal_metrics(predicts=predicts[:,:args.sample_len],targets=targets[:,:args.sample_len],eval_mask=eval_mask)

    if save:
        np.savez(os.path.join(LOG_DIR,'test.npz'),targets=targets.cpu().numpy(),predicts=predicts.cpu().numpy(),mask=eval_masks.cpu().numpy())

    return mae_recon, rmse_recon, mape_recon, mae_pred, rmse_pred, mape_pred



def Train(args,mylogger,model,prompt_prefix,scaler):

    patience_count = 0

    max_epoch = args.epoch

    if args.zero_shot:
        max_epoch = 0

    lr = args.lr
    val_epoch = args.val_epoch
    test_epoch = args.test_epoch

    #optim = torch.optim.AdamW(params=filter(lambda x : x.requires_grad, model.parameters()),lr=lr,weight_decay=args.weight_decay)
    optim = torch.optim.AdamW([
        {'params': (p for name, p in model.named_parameters() if ('bias' not in name) and p.requires_grad), 'weight_decay': args.weight_decay},
        {'params': (p for name, p in model.named_parameters() if ('bias' in name) and p.requires_grad)}
    ],lr=lr)
    #scheduler = ExponentialLR(optimizer=optim, gamma=args.lr_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='min', factor=0.1, patience=10,min_lr=1e-6)

    loss_fn = torch.nn.L1Loss()

    best_loss = 1e9
    best_model = copy.deepcopy(model.grad_state_dict())

    train_loss_line = {'x':[],'y':[]}
    val_loss_line = {'x':[],'y':[]}

    for epoch in range(max_epoch):

        train_loss, train_metrics = TrainEpoch(train_loader,model,optim,loss_fn,prompt_prefix,scaler,need_step=True)

        train_loss_line['x'].append(epoch)
        train_loss_line['y'].append(train_loss)

        mylogger.info(f"epoch {epoch} train_loss:{train_loss}")
        if train_metrics:
            mylogger.info(f"[TrainMetrics] epoch {epoch} {format_metric_dict(train_metrics)}")

        if epoch % val_epoch == 0:

            val_loss, val_metrics = TrainEpoch(val_loader,model,optim,loss_fn,prompt_prefix,scaler,need_step=False)
            val_loss_line['x'].append(epoch)
            val_loss_line['y'].append(val_loss)

            if val_loss < best_loss :
                patience_count = 0
                best_loss = val_loss
                best_model = copy.deepcopy(model.grad_state_dict())
            else :
                patience_count += 1
            
            if args.nni:
                nni.report_intermediate_result(val_loss)
            mylogger.info(f"[Validation] epoch {epoch} val_loss:{val_loss}")
            if val_metrics:
                mylogger.info(f"[ValidationMetrics] epoch {epoch} {format_metric_dict(val_metrics)}")
            scheduler.step(val_loss)

        if epoch % test_epoch == 0:

            mae_recon, rmse_recon, mape_recon, mae_pred, rmse_pred, mape_pred = TestEpoch(test_loader,model,prompt_prefix,scaler=scaler)

            if args.task in ['all','imputation']:
            
                mylogger.info(f"[Test][imputation] epoch {epoch} mae:{mae_recon} rmse:{rmse_recon} mape:{mape_recon}")
            
            if args.task in ['all','prediction']:
            
                mylogger.info(f"[Test][prediction] epoch {epoch} mae:{mae_pred} rmse:{rmse_pred} mape:{mape_pred}")
        
        #scheduler.step()
        mylogger.info(f"[Scheduler] epoch {epoch} lr:{optim.param_groups[0]['lr']}")
        

        if patience_count >= args.patience:
                mylogger.info('early stop')
                break
        
    if args.nni:
        nni.report_final_result(best_loss)

    
    model.load_state_dict(best_model,strict=False)

    mae_recon, rmse_recon, mape_recon, mae_pred, rmse_pred, mape_pred = TestEpoch(test_loader,model,prompt_prefix,scaler,save=args.save_result)

    if args.task in ['all','imputation']:
    
        mylogger.info(f"[Test][imputation] best model mae:{mae_recon} rmse:{rmse_recon} mape:{mape_recon}")
    
    if args.task in ['all','prediction']:
    
        mylogger.info(f"[Test][prediction] best model mae:{mae_pred} rmse:{rmse_pred} mape:{mape_pred}")   

    draw_loss_line(train_loss_line,val_loss_line,os.path.join(LOG_DIR,'loss.png'))


def getllm(args):
    if args.model == 'phi2':
        basemodel = Phi2(args.causal, args.lora, args.ln_grad, args.llm_layers)
    elif args.model == 'gpt2':
        basemodel = GPT2(args.causal, args.lora, args.ln_grad, args.llm_layers)
    elif args.model == 'llama3':
        basemodel = LLAMA3(args.causal, args.lora, args.ln_grad, args.llm_layers)
    elif args.model == 'transformer':
        basemodel = Transformer(args.causal, args.lora, args.ln_grad, args.llm_layers)
    return basemodel

def apply_nni_params(args):
    params = nni.get_next_parameter()
    tunable_keys = {
        'mem_score_bias_alpha',
        'mem_bias_alpha',
        'mem_num',
        'mem_dim',
        'detail_topk',
        'detail_input_gate_alpha',
        'detail_residual_alpha',
        'detail_bias_alpha',
    }

    for key, value in params.items():
        if key not in tunable_keys:
            raise ValueError(f"Unsupported NNI parameter for this search: {key}")
        if key == 'mem_bias_alpha':
            key = 'mem_score_bias_alpha'
        current_value = getattr(args, key)
        setattr(args, key, type(current_value)(value))

    return params

if __name__ == '__main__':
    
    args = InitArgs()
    set_random_seed(args.seed)
    nni_params = None

    output_len = args.predict_len
    window_size = args.sample_len + args.predict_len
    if args.task == 'all':
        output_len += args.sample_len
    elif args.task == 'imputation':
        output_len = args.sample_len
        window_size -= args.predict_len

    if args.nni:
        nni_params = apply_nni_params(args)

    basemodel = getllm(args)

    train_loader, val_loader, test_loader,\
           scaler,  node_num, features , \
           adj_mx, distance_mx = load_data(dataset=args.dataset, batch_size=args.batch_size, sample_len= args.sample_len, output_len = output_len, window_size = window_size,\
                                           input_dim = args.input_dim, output_dim = args.output_dim,\
                                           train_ratio = args.train_ratio, val_ratio = args.val_ratio, \
                                            data_path = args.data_path , adj_path = args.adj_filename, \
                                            target_strategy = args.target_strategy, \
                                           few_shot = args.few_shot, node_shuffle_seed = args.node_shuffle_seed, seed = args.seed)
    #distance_mx = cal_shortest_path_length(adj_mx, distance_mx)

    prompt_prefix = None
    if not args.prompt_prefix is None:
        prompt_prefix = args.prompt_prefix

        tokenizer = basemodel.gettokenizer()

        prompt_prefix = tokenizer(prompt_prefix, 
                        return_tensors="pt", return_attention_mask=False)
        prompt_prefix = prompt_prefix['input_ids'].cuda().view(-1,1)#[:-1,:]


    LOG_DIR = os.path.join(args.log_root,f'{get_time_str()}_{args.desc}')

    check_dir(LOG_DIR,mkdir=True)

    logpath = os.path.join(LOG_DIR,f'experiments.log')
    modelpath = os.path.join(LOG_DIR,f'{get_time_str()}_{args.desc}.pth')

    mylogger = getlogger(logpath)

    snapshot_runtime_files(LOG_DIR, args.run_script)

    mylogger.info(args)
    if nni_params is not None:
        mylogger.info(f'nni params: {nni_params}')
    mylogger.info(f'random seed: {args.seed}')
    mylogger.info(f'code snapshot saved to: {LOG_DIR}')

    model = STALLM(basemodel=basemodel, sample_len= args.sample_len, output_len = output_len, \
                    input_dim = args.input_dim , output_dim = args.output_dim , \
                     node_emb_dim=args.node_emb_dim , \
                    sag_dim = args.sag_dim, sag_tokens = args.sag_tokens, \
                     adj_mx = adj_mx, dis_mx = distance_mx, \
                    use_node_embedding = args.node_embedding ,use_timetoken= args.time_token, \
                    use_sandglassAttn = args.sandglassAttn, dropout = args.dropout, trunc_k = args.trunc_k, t_dim = args.t_dim,wo_conloss=args.wo_conloss, \
                    use_memory=args.use_memory, mem_num=args.mem_num, mem_dim=args.mem_dim, \
                    mem_gate=not args.mem_no_gate, mem_lam=args.mem_lam, mem_mu=args.mem_mu, mem_margin=args.mem_margin, \
                    mem_detach_posneg=not args.mem_no_detach_posneg, mem_score_bias=args.mem_score_bias, \
                    mem_score_bias_alpha=args.mem_score_bias_alpha, mem_query_bias_frac=args.mem_query_bias_frac, \
                    rahm=args.rahm, rahm_fast_queries=args.rahm_fast_queries, rahm_fast_beta=args.rahm_fast_beta, \
                    rahm_fast_temp=args.rahm_fast_temp, rahm_bias_only=args.rahm_bias_only, \
                    selective_detail=args.selective_detail, base_sag_tokens=args.base_sag_tokens, \
                    detail_sag_tokens=args.detail_sag_tokens, detail_topk=args.detail_topk, \
                    detail_neighbor_mix=args.detail_neighbor_mix, detail_cover_lambda=args.detail_cover_lambda, \
                    detail_bias_alpha=args.detail_bias_alpha, detail_focus_weight=args.detail_focus_weight, \
                    detail_residual_alpha=args.detail_residual_alpha, detail_input_gate_alpha=args.detail_input_gate_alpha, \
                    detail_output_gate_alpha=args.detail_output_gate_alpha, detail_gate_max=args.detail_gate_max, \
                    detail_detach_selector=args.detail_detach_selector, \
                    detail_adaptive_queries=args.detail_adaptive_queries, detail_query_alpha=args.detail_query_alpha).cuda()
    
    if not args.from_pretrained_model is None:
        model.load(args.from_pretrained_model)
    
    if args.zero_shot and args.from_pretrained_model is None :
        mylogger.info(f'Please specify pretrained model when test zero-shot')
        exit()
    
    #init_model(model,lambda x : x.requires_grad)

    mylogger.info(model)
    total_params, total_trainable_params = model.params_num()
    mylogger.info(f'total_params:{total_params}    total_trainable_params:{total_trainable_params}')

    mylogger.info(model.grad_state_dict().keys())
    #mylogger.info(model.state_dict().keys())

    Train(args,mylogger,model,prompt_prefix,scaler)

    model.save(modelpath)



    



    
    
