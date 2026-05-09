# STMemoLLM

Official implementation for STMemoLLM, a spatial-temporal memory-augmented LLM for traffic forecasting.

STMemoLLM uses a memory-enhanced tokenizer to produce summary tokens and a memory-calibrated router to select reliable residual dynamics for detail tokens.

### Train and Test

```bash
cd ./code/STD-PLM/src

# prediction
bash '../scripts/pems03.sh'

# few-shot
bash '../scripts/pems04_few.sh'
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
--memory_nce_weight : Weight of the memory prototype InfoNCE loss
--memory_nce_temperature : Temperature of the memory prototype InfoNCE loss
--memory_separation_weight : Weight of the memory separation loss
--memory_compact_weight : Weight of the memory compact loss
--memory_margin : Margin for the memory separation loss
--compression_deficiency_lambda : Penalty for nodes already covered by summary tokens
--contextual_deviation_beta : Strength of contextual deviation in the router preference
--time_token : Add time token
--model plm : Specify the PLM to use
--llm_layers layers : Specify the layers of PLM
--few_shot ratio    :   Specify the ratio of few-shot
--seed 42 : Set the random seed (default: 42)
--run_script path : Save the launch shell script into the log directory
--debug : Print detailed diagnostic metrics
--zero_shot :   zero-shot
--from_pretrained_model model.pth   : Specify the trained model weights
```
