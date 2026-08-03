import argparse

def AddModelArgs(parser):

    parser.add_argument("--lora",action="store_true", help="whether use lora fine-tunning")

    parser.add_argument("--prompt_pool",action="store_true")

    parser.add_argument("--ln_grad",action="store_true", help="whether to calculate gradient of LayerNorm ")

    parser.add_argument("--causal", default=0, type=int,
                            help="LLM causal attention")
    
    parser.add_argument("--prompt_prefix", default=None ,type=str, help="whether use prompt or not")


    parser.add_argument("--node_embedding", action="store_true")

    parser.add_argument("--time_token", action="store_true")


    parser.add_argument("--model", default="phi2" ,type=str)

    parser.add_argument("--llm_layers", default=None, type=int)

    parser.add_argument("--dropout", default=0, type=float)

    parser.add_argument("--trunc_k", default=16, type=int)

    parser.add_argument("--t_dim", default=64, type=int)

    parser.add_argument("--node_emb_dim", default=128, type=int)

    parser.add_argument("--memory_enhanced_tokenizer", dest="memory_enhanced_tokenizer",
                        action="store_true", help="enable the memory-enhanced summary/detail tokenizer")
    parser.add_argument("--wo_conloss" , action="store_true")
    parser.add_argument("--token_dim", dest="token_dim", default=128, type=int,
                        help="hidden dimension of summary/detail tokenizer queries")
    parser.add_argument("--total_tokens", dest="total_tokens", default=128, type=int,
                        help="total number of summary and detail tokens")
    parser.add_argument("--use_memory", action="store_true", help="enable parametric memory")
    parser.add_argument("--prototype_num", dest="prototype_num", default=128, type=int,
                        help="number of memory prototypes")
    parser.add_argument("--prototype_dim", dest="prototype_dim", default=64, type=int,
                        help="memory prototype dimension")
    parser.add_argument("--disable_memory_gate", dest="disable_memory_gate",
                        action="store_true", help="disable memory retrieval gating")
    parser.add_argument("--memory_nce_weight", dest="memory_nce_weight",
                        default=0.0, type=float, help="weight of the memory prototype InfoNCE loss")
    parser.add_argument("--memory_nce_temperature", dest="memory_nce_temperature",
                        default=0.2, type=float, help="temperature of the memory prototype InfoNCE loss")
    parser.add_argument("--memory_nce_warmup_epochs", dest="memory_nce_warmup_epochs",
                        default=0, type=int, help="epochs used to linearly warm up memory regularization")
    parser.add_argument("--memory_balance_weight", dest="memory_balance_weight",
                        default=0.0, type=float, help="weight of the global prototype usage balance loss")
    parser.add_argument("--memory_separation_weight", dest="memory_separation_weight",
                        default=0.0, type=float, help="weight of memory separation loss")
    parser.add_argument("--memory_compact_weight", dest="memory_compact_weight",
                        default=0.0, type=float, help="weight of memory compact loss")
    parser.add_argument("--memory_margin", dest="memory_margin",
                        default=1.0, type=float, help="margin for memory separation loss")
    parser.add_argument("--memory_no_detach_posneg", dest="memory_no_detach_posneg",
                        action="store_true", help="do not detach positive/negative memory prototypes")
    parser.add_argument("--preference_bias", dest="preference_bias",
                        action="store_true", help="use memory-derived prototype preference bias in tokenizer attention")
    parser.add_argument("--preference_bias_alpha",
                        dest="preference_bias_alpha", default=0.3, type=float,
                        help="strength of memory prototype preference bias")
    parser.add_argument("--preference_bias_frac", dest="preference_bias_frac",
                        default=1.0, type=float, help="fraction of tokenizer queries that receive preference bias")
    parser.add_argument("--contextual_deviation_beta", dest="contextual_deviation_beta",
                        default=0.2, type=float,
                        help="strength of contextual deviation when combined with prototype preference")
    parser.add_argument("--contextual_deviation_temp", dest="contextual_deviation_temp",
                        default=3.0, type=float,
                        help="temperature used to smooth contextual deviation scores")
    parser.add_argument("--memory_calibrated_router", dest="memory_calibrated_router",
                        action="store_true", help="enable the memory-calibrated router for detail tokens")
    parser.add_argument("--disable_memory_calibrated_router", dest="disable_memory_calibrated_router",
                        action="store_true", help="disable the memory-calibrated router even if a launch script enables it")
    parser.add_argument("--summary_tokens", dest="summary_tokens", default=64, type=int,
                        help="number of summary tokens")
    parser.add_argument("--detail_tokens", dest="detail_tokens", default=32, type=int,
                        help="number of detail tokens")
    parser.add_argument("--routed_nodes", dest="routed_nodes", default=64, type=int,
                        help="number of nodes selected by the memory-calibrated router")
    parser.add_argument("--compression_deficiency_lambda",
                        dest="compression_deficiency_lambda", default=0.7, type=float,
                        help="penalty for nodes already covered by summary tokens")
    parser.add_argument("--router_bias_alpha", dest="router_bias_alpha",
                        default=0.8, type=float, help="strength of router attention bias over selected nodes")
    parser.add_argument("--detail_residual_scale", dest="detail_residual_scale",
                        default=1.0, type=float, help="scale of routed detail residuals")
    parser.add_argument("--router_gate_alpha", dest="router_gate_alpha",
                        default=0.0, type=float, help="strength of score-based gating on routed node features")
    parser.add_argument("--router_gate_max", dest="router_gate_max",
                        default=2.0, type=float, help="maximum value for score-based router gates")
    parser.add_argument("--detach_router_scores", dest="detach_router_scores",
                        action="store_true", help="detach router scores before top-k routing")
    parser.add_argument("--adaptive_detail_queries", dest="adaptive_detail_queries",
                        action="store_true", help="generate detail queries from the routed subgraph summary")
    parser.add_argument("--detail_query_scale", dest="detail_query_scale",
                        default=1.0, type=float, help="residual scale for adaptive detail queries")
    parser.add_argument("--router_mode", choices=("legacy", "tri_rule"), default="legacy",
                        help="router scoring implementation")
    parser.add_argument("--router_use_residual", action="store_true",
                        help="route summary reconstruction residuals instead of full node tokens")
    parser.add_argument("--router_weight_deviation", default=1.0, type=float,
                        help="initial weight of graph-local residual deviation")
    parser.add_argument("--router_weight_alignment", default=0.25, type=float,
                        help="initial weight of prototype top-1/top-2 cosine margin")
    parser.add_argument("--router_weight_coverage", default=0.5, type=float,
                        help="initial penalty weight for summary coverage")
    parser.add_argument("--router_fusion", choices=("linear", "mlp"), default="linear",
                        help="fusion function applied to the standardized three-rule features")
    parser.add_argument("--router_node_bias", action="store_true",
                        help="add a learned node-specific calibration intercept to tri-rule priority")
    parser.add_argument("--router_ablate",
                        choices=("none", "coverage", "deviation", "alignment", "random"),
                        default="none", help="remove one tri-rule criterion or use random TopK")
    parser.add_argument("--learned_detail_gate", action="store_true",
                        help="use a sample-adaptive sigmoid gate for the detail correction")
    parser.add_argument("--detail_gate_scope", choices=("sample", "node"), default="sample",
                        help="predict one detail gate per sample or per routed node")
    parser.add_argument("--detail_gate_init", default=0.2, type=float,
                        help="initial value of the learned detail gate")
    parser.add_argument("--detail_gate_min", default=0.0, type=float,
                        help="lower bound of the learned detail gate")
    parser.add_argument("--detail_gate_max", default=1.0, type=float,
                        help="upper bound of the learned detail gate")
    parser.add_argument("--detail_gate_warmup_epochs", default=0, type=int,
                        help="epochs used to blend from the fixed initial detail gate")
    parser.add_argument("--router_calibration_weight", default=0.0, type=float,
                        help="weight of listwise calibration against summary-only node errors")
    parser.add_argument("--router_calibration_mode",
                        choices=("listwise", "topk_bce"), default="listwise",
                        help="objective used to align router scores with summary-only node errors")
    parser.add_argument("--router_calibration_temperature", default=1.0, type=float,
                        help="temperature of the router calibration target distribution")
    parser.add_argument("--router_selected_loss_weight", default=0.0, type=float,
                        help="extra forecasting loss weight over routed nodes")
    parser.add_argument("--detail_residual_loss_weight", default=0.0, type=float,
                        help="weight of direct detail-correction supervision on routed nodes")
    parser.add_argument("--initialize_detail_from_summary", action="store_true",
                        help="initialize the detail tokenizer from a loaded summary tokenizer")
    parser.add_argument("--pretrained_lr_scale", default=1.0, type=float,
                        help="learning-rate multiplier for parameters outside new router/detail modules")


def AddDataArgs(parser):

    parser.add_argument("--dataset" ,type=str)

    parser.add_argument("--data_path" ,type=str)

    parser.add_argument("--adj_filename" ,default=None , type=str)

    parser.add_argument("--sample_len", default=12, type=int)

    parser.add_argument("--predict_len", default=12, type=int)

    # parser.add_argument("--node_num", type=int)

    # parser.add_argument("--features", type=int)

    parser.add_argument("--train_ratio", default=0.6, type=float)

    parser.add_argument("--val_ratio", default=0.6, type=float)

    parser.add_argument("--input_dim", default=1, type=int)

    parser.add_argument("--output_dim", default=1, type=int)

def AddTrainArgs(parser):

    parser.add_argument("--lr", default=0.001, type=float)

    parser.add_argument("--lr_decay", default=0.99, type=float)

    parser.add_argument("--weight_decay", default=0.05, type=float)

    parser.add_argument("--batch_size", default=4, type=int)

    parser.add_argument("--epoch", default=100, type=int)

    parser.add_argument("--val_epoch", default=5, type=int)

    parser.add_argument("--test_epoch", default=5, type=int)

    parser.add_argument("--patience", default=100, type=int)


def InitArgs(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--desc", default='phi2_s_token', type=str,
                            help="description")
    
    parser.add_argument("--seed", default=42, type=int,
                            help="random seed")
    
    parser.add_argument("--log_root", default='../logs', type=str,
                            help="Log root directory")

    parser.add_argument("--run_script", default=None, type=str,
                            help="path of the shell script used to launch training")
    
    parser.add_argument("--from_pretrained_model" , default=None ,type=str)

    parser.add_argument("--zero_shot" , action="store_true")

    parser.add_argument("--nni" , action="store_true")

    parser.add_argument("--save_result" , action="store_true")

    parser.add_argument("--skip_final_test", action="store_true",
                            help="skip final test evaluation during validation-only model selection")

    parser.add_argument("--force_final_test", action="store_true",
                            help="run final test even when a replayed command contains --skip_final_test")

    parser.add_argument("--debug" , action="store_true",
                            help="print detailed diagnostic metrics")

    parser.add_argument("--few_shot" , default=1, type=float)

    parser.add_argument("--node_shuffle_seed" , default=None, type=int)

    AddDataArgs(parser)

    AddModelArgs(parser)

    AddTrainArgs(parser)

    args = parser.parse_args(args=argv)

    return args
