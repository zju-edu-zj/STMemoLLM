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
--lora : Fine-tune the PLM with lora
--ln_grad : Train the layernorm of PLM
--wo_conloss  : Removing the constraint loss function
--memory_enhanced_tokenizer : Enable the memory-enhanced summary/detail tokenizer
--memory_calibrated_router : Enable the memory-calibrated router for detail tokens
--summary_tokens : Number of summary tokens
--detail_tokens : Number of detail tokens
--routed_nodes : Number of nodes selected by the memory-calibrated router
--preference_bias : Use memory-derived prototype preference bias in tokenizer attention
--prototype_num : Number of memory prototypes
--prototype_dim : Memory prototype dimension
--memory_nce_weight : Weight of the normalized memory prototype InfoNCE loss
--memory_nce_temperature : Temperature of the normalized memory prototype InfoNCE loss
--compression_deficiency_lambda : Penalty for nodes already covered by summary tokens
--contextual_deviation_beta : Strength of contextual deviation in the router preference
--time_token : Add time token
--model plm : Specify the PLM to use
--llm_layers layers : Specify the layers of PLM
--seed 42 : Set the random seed (default: 42)
--debug : Print detailed diagnostic metrics
