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

    parser.add_argument("--sandglassAttn", action="store_true")
    parser.add_argument("--wo_conloss" , action="store_true")
    parser.add_argument("--sag_dim", default=128, type=int)
    parser.add_argument("--sag_tokens", default=128, type=int)
    parser.add_argument("--use_memory", action="store_true", help="enable parametric memory")
    parser.add_argument("--mem_num", default=128, type=int, help="number of memory prototypes")
    parser.add_argument("--mem_dim", default=64, type=int, help="memory prototype dimension")
    parser.add_argument("--mem_no_gate", action="store_true", help="disable memory gating")
    parser.add_argument("--mem_lam", default=0.0, type=float, help="weight of memory separation loss")
    parser.add_argument("--mem_mu", default=0.0, type=float, help="weight of memory compact loss")
    parser.add_argument("--mem_margin", default=1.0, type=float, help="margin for memory separation loss")
    parser.add_argument("--mem_no_detach_posneg", action="store_true", help="do not detach positive/negative memory prototypes")
    parser.add_argument("--mem_score_bias", "--mem_bias", dest="mem_score_bias", action="store_true",
                        help="use memory-derived node prior as SAG attention logit bias")
    parser.add_argument("--mem_score_bias_alpha", "--mem_bias_alpha", dest="mem_score_bias_alpha",
                        default=0.3, type=float, help="strength of memory attention bias")
    parser.add_argument("--mem_query_bias_frac", default=1.0, type=float,
                        help="fraction of SAG query tokens that receive memory bias")
    parser.add_argument("--rahm", action="store_true", help="enable Regime-aware HyperMemory over SAG latents")
    parser.add_argument("--rahm_fast_queries", default=0, type=int, help="number of dynamic fast hyper queries")
    parser.add_argument("--rahm_fast_beta", default=0.5, type=float, help="strength of fast prior in combined SAG bias")
    parser.add_argument("--rahm_fast_temp", default=6.0, type=float, help="temperature used to smooth the fast regime prior")
    parser.add_argument("--rahm_bias_only", action="store_true",
                        help="use fast regime signal only as a small residual SAG bias, without dynamic fast query embeddings")
    parser.add_argument("--selective_detail", action="store_true",
                        help="enable RaHM-guided selective detail bottleneck under a fixed latent budget")
    parser.add_argument("--base_sag_tokens", default=64, type=int,
                        help="number of coarse/base latent tokens when selective detail is enabled")
    parser.add_argument("--detail_sag_tokens", default=32, type=int,
                        help="number of detail latent tokens when selective detail is enabled")
    parser.add_argument("--detail_topk", default=64, type=int,
                        help="number of nodes routed to the detail branch")
    parser.add_argument("--detail_neighbor_mix", default=0.25, type=float,
                        help="neighbor expansion ratio for detail region scores")
    parser.add_argument("--detail_cover_lambda", default=0.7, type=float,
                        help="penalty on nodes already covered by the base bottleneck")
    parser.add_argument("--detail_bias_alpha", default=0.8, type=float,
                        help="strength of detail-branch attention bias over selected hard nodes")
    parser.add_argument("--detail_focus_weight", default=0.02, type=float,
                        help="weight of the detail-focus loss")
    parser.add_argument("--detail_residual_alpha", default=1.0, type=float,
                        help="scale of the detail residual before adding back to node states")
    parser.add_argument("--detail_input_gate_alpha", default=0.0, type=float,
                        help="strength of score-based gating on selected detail input tokens; 0 keeps old behavior")
    parser.add_argument("--detail_output_gate_alpha", default=1.0, type=float,
                        help="strength of score-based gating on decoded detail residuals; 1 keeps old behavior")
    parser.add_argument("--detail_gate_max", default=2.0, type=float,
                        help="maximum value for score-based detail gates after top-k score rescaling")
    parser.add_argument("--detail_detach_selector", action="store_true",
                        help="detach the detail selection scores before top-k routing")
    parser.add_argument("--detail_adaptive_queries", action="store_true",
                        help="generate detail queries from the selected subgraph summary")
    parser.add_argument("--detail_query_alpha", default=1.0, type=float,
                        help="residual scale for adaptive detail queries, modulated by detail demand mass")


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

    parser.add_argument("--few_shot" , default=1, type=float)

    parser.add_argument("--node_shuffle_seed" , default=None, type=int)

    parser.add_argument("--trainset_dynamic_missing" , action="store_true")

    parser.add_argument("--task" , default='prediction' ,choices=['prediction','imputation','all'],type=str)
    
    parser.add_argument("--target_strategy" , default='random' ,choices=['random','hybrid'],type=str)

    AddDataArgs(parser)

    AddModelArgs(parser)

    AddTrainArgs(parser)

    args = parser.parse_args(args=argv)

    return args
