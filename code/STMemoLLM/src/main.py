import numpy as np
import torch
import os
import shutil
import sys
from utils.utils import get_time_str,check_dir,draw_loss_line
from logger import getlogger
from model.model import STALLM
from model.llm import Phi2,GPT2,LLAMA3,Transformer
from data.data import load_data
from utils.metrics import cal_metrics
from utils.argsinit import InitArgs
import copy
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
    
    for batch in loader:
        if len(batch) == 5:
            input, target, timestamp, cond_mask, ob_mask = batch
        else:
            input, target, timestamp = batch
            cond_mask = torch.ones_like(input)
            ob_mask = torch.ones(
                input.shape[0],
                input.shape[1] + args.predict_len,
                input.shape[2],
                input.shape[3],
                device=input.device,
                dtype=input.dtype,
            )
        #(B,T,N,F)
        B,T,N,F = input.shape

        input = torch.where(cond_mask == 0, 0, input)
        input = input.permute(0,2,1,3).contiguous().view(B,N,-1)

        needs_router_training_signal = need_step and (
            args.router_calibration_weight > 0
            or args.router_selected_loss_weight > 0
            or args.detail_residual_loss_weight > 0
        )
        collect_router_analysis = (
            getattr(model, "use_memory_calibrated_router", False)
            and ((args.debug and (not need_step)) or needs_router_training_signal)
        )
        if collect_router_analysis:
            predict, other_loss, router_analysis = model(
                input,
                timestamp,
                prompt_prefix,
                cond_mask,
                return_analysis=True,
                detach_analysis=not need_step,
            )
        else:
            predict,other_loss = model(input,timestamp,prompt_prefix,cond_mask)
            router_analysis = None

        predict = predict.view(B,N,-1,args.output_dim).permute(0,2,1,3).contiguous()
        predict = scaler.inverse_transform(predict)

        eval_mask = ob_mask[:,-args.predict_len:].bool()[...,:args.output_dim]
        
        loss = loss_fn(predict[eval_mask],target[eval_mask])

        if router_analysis is not None:
            summary_predict = router_analysis["summary_pred"]
            summary_predict = summary_predict.view(B, N, -1, args.output_dim).permute(0, 2, 1, 3).contiguous()
            summary_predict = scaler.inverse_transform(summary_predict)
            routed = router_analysis["routed_mask"][:, None, :, None].bool().expand_as(eval_mask)
            selected_mask = eval_mask & routed
            nonselected_mask = eval_mask & (~routed)
            if selected_mask.any():
                summary_selected_mae = torch.abs(summary_predict[selected_mask] - target[selected_mask]).mean()
                full_selected_mae = torch.abs(predict[selected_mask] - target[selected_mask]).mean()
                other_loss.append(("metric/router_summary_selected_mae", summary_selected_mae.detach()))
                other_loss.append(("metric/router_full_selected_mae", full_selected_mae.detach()))
                other_loss.append((
                    "metric/router_selected_mae_gain",
                    (summary_selected_mae - full_selected_mae).detach(),
                ))
                if need_step and args.router_selected_loss_weight > 0:
                    other_loss.append(args.router_selected_loss_weight * full_selected_mae)
                    other_loss.append((
                        "metric/router_selected_aux_loss",
                        full_selected_mae.detach(),
                    ))
                if need_step and args.detail_residual_loss_weight > 0:
                    detail_predict = predict - summary_predict
                    residual_target = target - summary_predict.detach()
                    detail_residual_loss = torch.abs(
                        detail_predict[selected_mask] - residual_target[selected_mask]
                    ).mean()
                    other_loss.append(
                        args.detail_residual_loss_weight * detail_residual_loss
                    )
                    other_loss.append((
                        "metric/detail_residual_aux_loss",
                        detail_residual_loss.detach(),
                    ))
            if nonselected_mask.any():
                summary_nonselected_mae = torch.abs(
                    summary_predict[nonselected_mask] - target[nonselected_mask]
                ).mean()
                other_loss.append((
                    "metric/router_summary_nonselected_mae",
                    summary_nonselected_mae.detach(),
                ))

            if need_step and args.router_calibration_weight > 0:
                mask_float = eval_mask.to(summary_predict.dtype)
                node_error = (
                    torch.abs(summary_predict - target) * mask_float
                ).sum(dim=(1, 3)) / mask_float.sum(dim=(1, 3)).clamp_min(1.0)
                router_priority = router_analysis["router_priority"]
                topk = min(getattr(model, "routed_nodes", N), N)
                difficult_idx = torch.topk(node_error.detach(), k=topk, dim=-1).indices
                difficult_target = torch.zeros_like(router_priority)
                difficult_target.scatter_(1, difficult_idx, 1.0)
                if args.router_calibration_mode == "topk_bce":
                    pos_weight = router_priority.new_tensor(
                        max(N - topk, 1) / max(topk, 1)
                    )
                    router_calibration_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        router_priority,
                        difficult_target,
                        pos_weight=pos_weight,
                    )
                else:
                    temperature = max(args.router_calibration_temperature, 1e-6)
                    target_distribution = torch.softmax(node_error.detach() / temperature, dim=-1)
                    router_log_probability = torch.log_softmax(
                        router_priority / temperature,
                        dim=-1,
                    )
                    router_calibration_loss = -(
                        target_distribution * router_log_probability
                    ).sum(dim=-1).mean()
                predicted_idx = torch.topk(router_priority.detach(), k=topk, dim=-1).indices
                calibration_recall = torch.gather(
                    difficult_target,
                    1,
                    predicted_idx,
                ).mean()
                other_loss.append(args.router_calibration_weight * router_calibration_loss)
                other_loss.append((
                    "metric/router_calibration_loss",
                    router_calibration_loss.detach(),
                ))
                other_loss.append((
                    "metric/router_calibration_topk_recall",
                    calibration_recall.detach(),
                ))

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

        for batch in loader:
            if len(batch) == 5:
                input, target, timestamp, cond_mask, ob_mask = batch
            else:
                input, target, timestamp = batch
                cond_mask = torch.ones_like(input)
                ob_mask = torch.ones(
                    input.shape[0],
                    input.shape[1] + args.predict_len,
                    input.shape[2],
                    input.shape[3],
                    device=input.device,
                    dtype=input.dtype,
                )
            B,T,N,F = input.shape

            input = torch.where(cond_mask == 0, 0, input)
            input = input.permute(0,2,1,3).contiguous().view(B,N,-1)


            predict,_ = model(input,timestamp,prompt_prefix,cond_mask)

            predict = predict.view(B,N,-1,args.output_dim).permute(0,2,1,3).contiguous()

            eval_mask = ob_mask[:,-args.predict_len:].bool()[...,:args.output_dim]

            targets.append(target.detach())
            predicts.append(predict.detach())
            eval_masks.append(eval_mask.detach())

        targets = torch.concat(targets,dim = 0)
        predicts = torch.concat(predicts,dim = 0)
        eval_mask = torch.concat(eval_masks,dim = 0)

        #targets = scaler.inverse_transform(targets)
        predicts = scaler.inverse_transform(predicts)

        mae_pred, rmse_pred, mape_pred, _,_ = cal_metrics(predicts=predicts,targets=targets,eval_mask=eval_mask)

    if save:
        np.savez(os.path.join(LOG_DIR,'test.npz'),targets=targets.cpu().numpy(),predicts=predicts.cpu().numpy())

    return mae_pred, rmse_pred, mape_pred



def Train(args,mylogger,model,prompt_prefix,scaler):

    patience_count = 0

    max_epoch = args.epoch

    if args.zero_shot:
        max_epoch = 0

    lr = args.lr
    val_epoch = args.val_epoch
    test_epoch = args.test_epoch

    new_module_prefixes = (
        "detailTokenizer.",
        "detail_gate.",
        "router_fusion_delta.",
    )

    def is_new_router_detail_parameter(name):
        return name == "router_node_bias" or name.startswith(
            new_module_prefixes
        )

    grouped_params = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_new = is_new_router_detail_parameter(name)
        parameter_lr = lr
        if args.from_pretrained_model is not None and not is_new:
            parameter_lr = lr * max(args.pretrained_lr_scale, 0.0)
        weight_decay = 0.0 if "bias" in name else args.weight_decay
        grouped_params.setdefault((parameter_lr, weight_decay), []).append(parameter)

    optim = torch.optim.AdamW([
        {"params": parameters, "lr": parameter_lr, "weight_decay": weight_decay}
        for (parameter_lr, weight_decay), parameters in grouped_params.items()
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='min', factor=0.1, patience=10,min_lr=1e-6)

    loss_fn = torch.nn.L1Loss()

    best_loss = 1e9
    best_model = copy.deepcopy(model.grad_state_dict())

    train_loss_line = {'x':[],'y':[]}
    val_loss_line = {'x':[],'y':[]}

    for epoch in range(max_epoch):

        if args.memory_nce_warmup_epochs > 0:
            memory_regularization_scale = min(1.0, epoch / args.memory_nce_warmup_epochs)
        else:
            memory_regularization_scale = 1.0
        model.set_memory_regularization_scale(memory_regularization_scale)

        if args.detail_gate_warmup_epochs > 0:
            detail_gate_warmup_scale = min(1.0, epoch / args.detail_gate_warmup_epochs)
        else:
            detail_gate_warmup_scale = 1.0
        model.set_detail_gate_warmup_scale(detail_gate_warmup_scale)

        train_loss, train_metrics = TrainEpoch(train_loader,model,optim,loss_fn,prompt_prefix,scaler,need_step=True)

        train_loss_line['x'].append(epoch)
        train_loss_line['y'].append(train_loss)

        mylogger.info(f"epoch {epoch} train_loss:{train_loss}")
        if args.debug and train_metrics:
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
            if args.debug and val_metrics:
                mylogger.info(f"[ValidationMetrics] epoch {epoch} {format_metric_dict(val_metrics)}")
            scheduler.step(val_loss)

        if test_epoch > 0 and epoch % test_epoch == 0:

            mae_pred, rmse_pred, mape_pred = TestEpoch(test_loader,model,prompt_prefix,scaler=scaler)
            mylogger.info(f"[Test][prediction] epoch {epoch} mae:{mae_pred} rmse:{rmse_pred} mape:{mape_pred}")
        
        #scheduler.step()
        active_lrs = sorted({group["lr"] for group in optim.param_groups})
        mylogger.info(f"[Scheduler] epoch {epoch} lr:{active_lrs}")
        

        if patience_count >= args.patience:
                mylogger.info('early stop')
                break
        
    if args.nni:
        nni.report_final_result(best_loss)

    
    model.load_state_dict(best_model,strict=False)

    if args.skip_final_test:
        mylogger.info("[Test] skipped final evaluation")
    else:
        mae_pred, rmse_pred, mape_pred = TestEpoch(test_loader,model,prompt_prefix,scaler,save=args.save_result)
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
        'token_config',
        'total_tokens',
        'summary_tokens',
        'detail_tokens',
        'preference_bias_alpha',
        'prototype_num',
        'prototype_dim',
        'routed_nodes',
        'router_gate_alpha',
        'detail_residual_scale',
        'router_bias_alpha',
        'router_weight_deviation',
        'router_weight_alignment',
        'router_weight_coverage',
        'memory_nce_weight',
        'memory_nce_temperature',
        'memory_separation_weight',
        'memory_compact_weight',
        'memory_margin',
    }

    for key, value in params.items():
        if key not in tunable_keys:
            raise ValueError(f"Unsupported NNI parameter for this search: {key}")
        if key == 'token_config':
            if isinstance(value, str):
                parts = value.replace(',', ':').replace('_', ':').split(':')
                total_tokens, summary_tokens, detail_tokens = [int(v) for v in parts]
            elif isinstance(value, (tuple, list)) and len(value) == 3:
                total_tokens, summary_tokens, detail_tokens = [int(v) for v in value]
            elif isinstance(value, dict):
                total_tokens = int(value['total_tokens'])
                summary_tokens = int(value['summary_tokens'])
                detail_tokens = int(value['detail_tokens'])
            else:
                raise ValueError(f"Unsupported token_config value: {value}")
            if summary_tokens + detail_tokens != total_tokens:
                raise ValueError(
                    f"token_config expects summary_tokens + detail_tokens == total_tokens, "
                    f"got {summary_tokens} + {detail_tokens} != {total_tokens}"
                )
            args.total_tokens = total_tokens
            args.summary_tokens = summary_tokens
            args.detail_tokens = detail_tokens
            continue
        current_value = getattr(args, key)
        setattr(args, key, type(current_value)(value))

    if args.summary_tokens + args.detail_tokens != args.total_tokens:
        raise ValueError(
            f"NNI parameters expect summary_tokens + detail_tokens == total_tokens, "
            f"got {args.summary_tokens} + {args.detail_tokens} != {args.total_tokens}"
        )

    return params

if __name__ == '__main__':
    
    args = InitArgs()
    set_random_seed(args.seed)
    nni_params = None

    output_len = args.predict_len
    window_size = args.sample_len + args.predict_len

    if args.nni:
        nni_params = apply_nni_params(args)

    basemodel = getllm(args)

    train_loader, val_loader, test_loader,\
           scaler,  node_num, features , \
           adj_mx, distance_mx = load_data(dataset=args.dataset, batch_size=args.batch_size, sample_len= args.sample_len, output_len = output_len, window_size = window_size,\
                                           input_dim = args.input_dim, output_dim = args.output_dim,\
                                           train_ratio = args.train_ratio, val_ratio = args.val_ratio, \
                                            data_path = args.data_path , adj_path = args.adj_filename, \
                                           few_shot = args.few_shot, node_shuffle_seed = args.node_shuffle_seed, seed = args.seed)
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
                    token_dim = args.token_dim, total_tokens = args.total_tokens, \
                     adj_mx = adj_mx, dis_mx = distance_mx, \
                    use_node_embedding = args.node_embedding ,use_timetoken= args.time_token, \
                    use_memory_enhanced_tokenizer = args.memory_enhanced_tokenizer, dropout = args.dropout, trunc_k = args.trunc_k, t_dim = args.t_dim,wo_conloss=args.wo_conloss, \
                    use_memory=args.use_memory, prototype_num=args.prototype_num, prototype_dim=args.prototype_dim, \
                    memory_gate=not args.disable_memory_gate, memory_nce_weight=args.memory_nce_weight, \
                    memory_nce_temperature=args.memory_nce_temperature, \
                    memory_balance_weight=args.memory_balance_weight, \
                    memory_separation_weight=args.memory_separation_weight, memory_compact_weight=args.memory_compact_weight, \
                    memory_margin=args.memory_margin, memory_detach_posneg=not args.memory_no_detach_posneg, \
                    preference_bias=args.preference_bias, \
                    preference_bias_alpha=args.preference_bias_alpha, preference_bias_frac=args.preference_bias_frac, \
                    contextual_deviation_beta=args.contextual_deviation_beta, contextual_deviation_temp=args.contextual_deviation_temp, \
                    use_memory_calibrated_router=(args.memory_calibrated_router and not args.disable_memory_calibrated_router), summary_tokens=args.summary_tokens, \
                    detail_tokens=args.detail_tokens, routed_nodes=args.routed_nodes, \
                    compression_deficiency_lambda=args.compression_deficiency_lambda, \
                    router_bias_alpha=args.router_bias_alpha, \
                    detail_residual_scale=args.detail_residual_scale, router_gate_alpha=args.router_gate_alpha, \
                    router_gate_max=args.router_gate_max, \
                    detach_router_scores=args.detach_router_scores, \
                    adaptive_detail_queries=args.adaptive_detail_queries, detail_query_scale=args.detail_query_scale, \
                    router_mode=args.router_mode, router_use_residual=args.router_use_residual, \
                    router_weight_deviation=args.router_weight_deviation, \
                    router_weight_alignment=args.router_weight_alignment, \
                    router_weight_coverage=args.router_weight_coverage, \
                    router_fusion=args.router_fusion, \
                    router_node_bias=args.router_node_bias, \
                    router_ablate=args.router_ablate, learned_detail_gate=args.learned_detail_gate, \
                    detail_gate_scope=args.detail_gate_scope, \
                    detail_gate_init=args.detail_gate_init, detail_gate_min=args.detail_gate_min, \
                    detail_gate_max=args.detail_gate_max).cuda()
    
    if not args.from_pretrained_model is None:
        model.load(args.from_pretrained_model)
        if args.initialize_detail_from_summary:
            copied_detail_tensors = model.initialize_detail_from_summary()
            mylogger.info(
                f"initialized detail tokenizer from summary tokenizer: {copied_detail_tensors} tensors"
            )
    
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



    



    
    
