# STMemoLLM

Official implementation for STMemoLLM, a spatial-temporal memory-augmented LLM for traffic forecasting.

STMemoLLM uses a memory-enhanced tokenizer to produce summary tokens and a memory-calibrated router to select reliable residual dynamics for detail tokens.

### Train and Test

```bash
cd ./code/STMemoLLM

# prediction
bash 'scripts/pems0x.sh'

```

Each run will save a snapshot of the current `src/` directory and the launch script used (for example `pems04.sh`) into the corresponding log directory.

### Arguments

```
--summary_tokens : Number of summary tokens
--detail_tokens : Number of detail tokens
--routed_nodes : Number of nodes selected by the memory-calibrated router
--preference_bias : Use memory-derived prototype preference bias in tokenizer attention
--prototype_num : Number of memory prototypes
--prototype_dim : Memory prototype dimension
--memory_nce_weight : Weight of the normalized memory prototype InfoNCE loss
--memory_nce_temperature : Temperature of the normalized memory prototype InfoNCE loss
--compression_deficiency_lambda : Penalty for nodes already covered by summary tokens
--contextual_deviation_beta : Strength of contextual deviation in the tokenizer preference
--router_mode : Select legacy or tri_rule router scoring
--router_use_residual : Route summary reconstruction residuals instead of full node tokens
--router_fusion : Select linear or MLP fusion for the standardized router criteria
--detach_router_scores : Detach router scores before TopK node selection
--time_token : Add time tokens
--model plm : Specify the pretrained language model
--llm_layers layers : Specify the number of pretrained language model layers
--seed 42 : Set the random seed (default: 42)
--debug : Print detailed diagnostic metrics
```
