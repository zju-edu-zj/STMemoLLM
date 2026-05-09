#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "${SCRIPT_DIR}/../src" && pwd)"

cd "${SRC_DIR}"
DESC="PEMS08_llama3_1layer_sdb_input_gate" #represent the version

EXTRA_ARGS=(
    --use_memory
    --mem_num 128
    --mem_dim 64
    --mem_lam 0.05
    --mem_mu 0.05
    --mem_bias
    --mem_bias_alpha 0.3
    --rahm
    --rahm_bias_only
    --rahm_fast_queries 0
    --rahm_fast_beta 0.2
    --rahm_fast_temp 3.0
    --selective_detail
    --base_sag_tokens 112
    --detail_sag_tokens 16
    --detail_topk 48
    --detail_neighbor_mix 0.0
    --detail_cover_lambda 1.0
    --detail_bias_alpha 1.0
    --detail_focus_weight 0.0
    --detail_residual_alpha 2.0
    --detail_input_gate_alpha 1.0
    --detail_output_gate_alpha 0.0
    --detail_gate_max 2.0
    --detail_detach_selector
)
python main.py \
    --run_script '../scripts/pems08.sh' \
    --data_path '../../../data/traffic/PEMS08/PEMS08.npz' \
    --adj_filename ../../../data/traffic/PEMS08/PEMS08.csv \
    --dataset PEMS08FLOW \
    --desc "$DESC"\
    --sample_len 12 \
    --predict_len 12 \
    --train_ratio 0.6 \
    --val_ratio 0.2 \
    --epoch 500 \
    --val_epoch 1 \
    --test_epoch 5 \
    --batch_size 2\
    --lr 0.001 \
    --causal 0 \
    --model llama3 \
    --patience 50 \
    --ln_grad \
    --lora \
    --t_dim 64 \
    --node_emb_dim 64 \
    --node_embedding \
    --llm_layers 1 \
    --time_token \
    --dropout 0.05 \
    --trunc_k 64 \
    --weight_decay 0 \
    --task prediction \
    --sandglassAttn \
    --sag_dim 128 \
    --sag_tokens 128 \
    --input_dim 1\
    --output_dim 1\
    "${EXTRA_ARGS[@]}" \
    "$@"
