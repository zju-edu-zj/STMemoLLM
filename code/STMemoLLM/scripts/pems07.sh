#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "${SCRIPT_DIR}/../src" && pwd)"

cd "${SRC_DIR}"
DESC="PEMS07"

EXTRA_ARGS=(
    --use_memory
    --prototype_num 128
    --prototype_dim 64
    --memory_nce_weight 0.001
    --memory_nce_temperature 0.2
    --memory_nce_warmup_epochs 10
    --preference_bias
    --preference_bias_alpha 0.3
    --memory_calibrated_router
    --router_mode tri_rule
    --router_fusion mlp
    --router_weight_deviation 1.0
    --router_weight_alignment 1.0
    --router_weight_coverage 1.0
    --summary_tokens 96
    --detail_tokens 32
    --routed_nodes 96
    --compression_deficiency_lambda 1.0
    --router_bias_alpha 1.0
    --detail_residual_scale 2.0
    --router_gate_alpha 1.0
    --router_gate_max 2.0
    --detach_router_scores
)

python main.py \
    --run_script '../scripts/pems07.sh' \
    --log_root '../../../data/logs' \
    --data_path '../../../data/traffic/PEMS07/PEMS07.npz' \
    --adj_filename ../../../data/traffic/PEMS07/PEMS07.csv \
    --dataset PEMS07FLOW \
    --desc "$DESC" \
    --sample_len 12 \
    --predict_len 12 \
    --train_ratio 0.6 \
    --val_ratio 0.2 \
    --epoch 300 \
    --val_epoch 1 \
    --test_epoch 5 \
    --batch_size 64 \
    --lr 0.001 \
    --causal 0 \
    --model gpt2 \
    --patience 10 \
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
    --token_dim 192 \
    --total_tokens 128 \
    --input_dim 1 \
    --output_dim 1 \
    "${EXTRA_ARGS[@]}" \
    "$@"
