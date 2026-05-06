#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "${SCRIPT_DIR}/../src" && pwd)"
LOG_ROOT="${LOG_ROOT:-../../../data/logs}"
DESC="PEMSBAY_sdb_n325"

cd "${SRC_DIR}"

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
    --run_script '../scripts/pemsbay.sh' \
    --data_path '../../../data/UrbanData/pems-bay/data.h5' \
    --adj_filename '../../../data/UrbanData/pems-bay/adj_mx.pkl' \
    --dataset PEMSBAY \
    --desc "$DESC" \
    --sample_len 12 \
    --predict_len 12 \
    --train_ratio 0.7 \
    --val_ratio 0.1 \
    --epoch 200 \
    --val_epoch 1 \
    --test_epoch 5 \
    --batch_size 64 \
    --lr 0.001 \
    --causal 0 \
    --model gpt2 \
    --patience 20 \
    --ln_grad \
    --lora \
    --t_dim 64 \
    --node_emb_dim 64 \
    --node_embedding \
    --llm_layers 3 \
    --time_token \
    --dropout 0.05 \
    --trunc_k 64 \
    --weight_decay 0 \
    --task prediction \
    --sandglassAttn \
    --sag_dim 128 \
    --sag_tokens 128 \
    --input_dim 1 \
    --output_dim 1 \
    "${EXTRA_ARGS[@]}" \
    "$@"
