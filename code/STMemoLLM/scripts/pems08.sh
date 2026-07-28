#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "${SCRIPT_DIR}/../src" && pwd)"

cd "${SRC_DIR}"
DESC="PEMS08" #represent the version

EXTRA_ARGS=(
    --use_memory
    --prototype_num 96
    --prototype_dim 64
    --memory_nce_weight 0.001
    --memory_nce_temperature 0.2
    --memory_nce_warmup_epochs 10
    --preference_bias
    --preference_bias_alpha 0.3
    --memory_calibrated_router
    --router_mode tri_rule
    --router_use_residual
    --learned_detail_gate
    --learnable_router_weights
    --detail_gate_warmup_epochs 10
    --summary_tokens 72
    --detail_tokens 24
    --routed_nodes 48
    --compression_deficiency_lambda 1.0
    --router_bias_alpha 1.0
    --detail_residual_scale 2.0
    --router_gate_alpha 1.0
    --router_gate_max 2.0
    --detach_router_scores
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
    --batch_size 64\
    --lr 0.001 \
    --causal 0 \
    --model gpt2 \
    --patience 50 \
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
    --memory_enhanced_tokenizer \
    --token_dim 128 \
    --total_tokens 96 \
    --input_dim 1\
    --output_dim 1\
    "${EXTRA_ARGS[@]}" \
    "$@"
