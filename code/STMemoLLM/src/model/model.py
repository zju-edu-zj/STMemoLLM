import math
from typing import Iterator, Mapping
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, Optional, Tuple, Union
from utils.utils import norm_Adj, lap_eig, topological_sort
from model.token_compressor import TokenCompressor
import numpy as np
from model.position import PositionalEncoding
from model.memory import ParametricMemory


class DecodingLayer(nn.Module):

    def __init__(self, input_dim ,emb_dim, output_dim):
        super().__init__()

        hidden_size = (emb_dim+output_dim)*2//3
        self.fc = nn.Sequential(
            nn.Linear(emb_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_dim),
        )
        #nn.Linear(in_features=input_dim,out_features=output_dim)
        
    def forward(self, llm_hidden):

        out = self.fc(llm_hidden)

        return out

class TimeEmbedding(nn.Module):

    def __init__(self,t_dim):
        super().__init__()

        #self.hour_embedding = nn.Embedding(num_embeddings=24,embedding_dim=t_dim)
        self.day_embedding = nn.Embedding(num_embeddings=288,embedding_dim=t_dim)
        self.week_embedding = nn.Embedding(num_embeddings=7,embedding_dim=t_dim)

    def forward(self,TE):

        # TE (B,T,5)

        B,T,_ = TE.shape

        week = (TE[...,2].to(torch.long) % 7).view(B*T,-1)
        hour = (TE[...,3].to(torch.long) % 24).view(B*T,-1)
        minute = (TE[...,4].to(torch.long) % 60).view(B*T,-1)

        DE = self.day_embedding((hour*60+minute)//5)
        #HE = self.hour_embedding(hour)
        WE = self.week_embedding(week)

        te = torch.concat((DE,WE),dim=-1).view(B,T,-1)

        return te


class NodeEmbedding(nn.Module):
    def __init__(self, adj_mx, node_emb_dim, k = 16, dropout = 0 ):
        super().__init__()
        N,_ = adj_mx.shape
        self.k = k

        self.setadj(adj_mx=adj_mx)

        self.fc = nn.Linear(in_features=k,out_features=node_emb_dim)

    def forward(self):

        node_emgedding = self.fc(self.lap_eigvec)

        return node_emgedding
    
    def setadj(self,adj_mx):
        N,_ = adj_mx.shape

        self.adj_mx = adj_mx

        eigvec, eigval = lap_eig(self.adj_mx)
        k = self.k
        if k>N:
            eigvec = np.concatenate((eigvec, np.zeros(N,k-N)), dim = -1)
            eigval = np.concatenate((eigval, np.zeros(k-N)), dim = -1)
        
        ind = np.abs(eigval).argsort(axis=0)[::-1][:k]

        eigvec = eigvec[:, ind]        

        if hasattr(self,'lap_eigvec'):
            self.lap_eigvec = torch.tensor(eigvec).float()
        else :
            self.register_buffer('lap_eigvec', torch.tensor(eigvec).float())
    
class Time2Token(nn.Module):
    def __init__(self,sample_len, features, emb_dim, tim_dim, dropout):
        super().__init__()
        
        self.sample_len = sample_len

        in_features =  sample_len*features*2 + tim_dim
        hidden_size = (in_features + emb_dim)*2//3
        self.fc_state = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, emb_dim),
        )

        input_dim = tim_dim + (sample_len-1)*features*2
        hidden_size = (input_dim+emb_dim)*2//3
        self.fc_grad = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, emb_dim),
        )        

        self.ln = nn.LayerNorm(emb_dim)

    def forward(self,x,te,mask):
        # te(B,T,tim_dim)

        B,N,TF = x.shape

        x = x.view(B,N,self.sample_len,-1) #B,N,T,F
        x = torch.concat((x,mask.view(B,N,self.sample_len,-1)),dim=-1)
        x = x.mean(dim=1) #B,T,F

        state = x.view(B,1,-1)
        state = torch.concat((state,te[:,-1:,:]),dim=-1)#(B,1,TF+tim_dim)
        state = self.fc_state(state)

        grad = (x[:,1:,:] - x[:,:-1,:]).view(B,1,-1)#(B,1,(T-1)F)
        grad = torch.concat((grad,te[:,-1:,:]),dim=-1)#(B,1,(T-1)F+tim_dim)
        grad = self.fc_grad(grad)

        out = torch.concat((state,grad),dim=1)

        out = self.ln(out)

        return out


class Node2Token(nn.Module):
    def __init__(self,sample_len, features, node_emb_dim, emb_dim, tim_dim, dropout, use_node_embedding):
        super().__init__()

        in_features = sample_len*features*2
        
        self.use_node_embedding = use_node_embedding

        state_features =  tim_dim
        if use_node_embedding:
            state_features += node_emb_dim

        self.fc1 = nn.Sequential(
            nn.Linear(in_features, emb_dim),
        )
        
        hidden_size = node_emb_dim
        self.state_fc = nn.Sequential(
            nn.Linear(state_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size,emb_dim),
        )

        self.mask_token = nn.Linear(in_features=sample_len*features,out_features=emb_dim)

        self.ln = nn.LayerNorm(emb_dim)

    def forward(self,x,te,ne,mask):
        #te(B,T,tim_dim)  ne(N,node_emb_dim) mask(B,T,N,F)
        B,N,TF = x.shape

        mask = mask.permute(0,2,1,3).contiguous().view(B,N,-1) #(B,N,TF)
        x = torch.concat((x,mask),dim=-1)

        state = te[:,-1:,:].repeat(1,N,1)
        if self.use_node_embedding:
            ne = torch.unsqueeze(ne,dim=0).repeat(B,1,1)
            state = torch.concat((state,ne),dim=-1)
        state = self.state_fc(state)

        x = self.fc1(x) #B,N,D
        x += self.mask_token(mask)

        out = state + x

        out = self.ln(out)

        return out


def gather_node_tokens(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    # x: (B, N, D), idx: (B, K)
    B, _, D = x.shape
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(B, idx.shape[1], D))


class STALLM(nn.Module):
    def __init__(self,basemodel,sample_len, output_len,\
                 input_dim , output_dim , 
                  node_emb_dim , token_dim, total_tokens, \
                 adj_mx = None, dis_mx = None , use_node_embedding = True,\
                 use_timetoken = True, use_memory_enhanced_tokenizer = True, \
                 dropout = 0, trunc_k = 16, t_dim = 64,wo_conloss=False, \
                 use_memory: bool = False, prototype_num: int = 128, prototype_dim: int = 64, \
                 memory_gate: bool = True, memory_nce_weight: float = 0.0, memory_nce_temperature: float = 0.2, \
                 memory_balance_weight: float = 0.0, \
                 memory_separation_weight: float = 0.0, memory_compact_weight: float = 0.0, \
                 memory_margin: float = 1.0, memory_detach_posneg: bool = True, \
                 preference_bias: bool = False, preference_bias_alpha: float = 0.3, \
                 preference_bias_frac: float = 1.0, \
                 contextual_deviation_beta: float = 0.2, contextual_deviation_temp: float = 3.0, \
                 use_memory_calibrated_router: bool = False, summary_tokens: int = 64, detail_tokens: int = 32, \
                 routed_nodes: int = 64, compression_deficiency_lambda: float = 0.7, \
                 router_bias_alpha: float = 0.8, \
                 detail_residual_scale: float = 1.0, router_gate_alpha: float = 0.0, \
                 router_gate_max: float = 2.0, \
                 detach_router_scores: bool = False, \
                 adaptive_detail_queries: bool = False, detail_query_scale: float = 1.0, \
                 router_mode: str = "legacy", router_use_residual: bool = False, \
                 router_weight_deviation: float = 1.0, router_weight_alignment: float = 0.25, \
                 router_weight_coverage: float = 0.5, \
                 router_fusion: str = "linear", router_node_bias: bool = False, \
                 router_ablate: str = "none", learned_detail_gate: bool = False, \
                 detail_gate_scope: str = "sample", detail_gate_init: float = 0.2, detail_gate_min: float = 0.0, \
                 detail_gate_max: float = 1.0):
        super().__init__()

        self.topological_sort_node = True

        tim_dim = t_dim *2 #hour,week    

        self.setadj(adj_mx,dis_mx)

        self.output_dim = output_dim
        self.input_dim = input_dim

        self.emb_dim = basemodel.emb_dim
        self.basemodel = basemodel

        self.sample_len = sample_len
        self.output_len = output_len
        self.total_tokens = total_tokens
        self.token_dim = token_dim

        self.use_memory = bool(use_memory)
        self.memory_nce_weight = float(max(0.0, memory_nce_weight))
        self.memory_nce_temperature = float(max(1e-6, memory_nce_temperature))
        self.memory_balance_weight = float(max(0.0, memory_balance_weight))
        self.memory_regularization_scale = 1.0
        self.memory_separation_weight = float(max(0.0, memory_separation_weight))
        self.memory_compact_weight = float(max(0.0, memory_compact_weight))
        self.memory_margin = float(memory_margin)
        self.memory_detach_posneg = bool(memory_detach_posneg)
        self.preference_bias = bool(preference_bias)
        self.preference_bias_alpha = float(preference_bias_alpha)
        self.preference_bias_frac = float(preference_bias_frac)

        self.contextual_deviation_beta = float(contextual_deviation_beta)
        self.contextual_deviation_temp = float(max(1e-6, contextual_deviation_temp))
        self.use_memory_calibrated_router = bool(use_memory_calibrated_router)
        self.summary_tokens = int(max(1, summary_tokens))
        self.detail_tokens = int(max(1, detail_tokens))
        self.routed_nodes = int(max(1, routed_nodes))
        self.compression_deficiency_lambda = float(max(0.0, compression_deficiency_lambda))
        self.router_bias_alpha = float(router_bias_alpha)
        self.detail_residual_scale = float(detail_residual_scale)
        self.router_gate_alpha = float(max(0.0, router_gate_alpha))
        self.router_gate_max = float(max(1e-6, router_gate_max))
        self.detach_router_scores = bool(detach_router_scores)
        self.adaptive_detail_queries = bool(adaptive_detail_queries)
        self.detail_query_scale = float(detail_query_scale)
        self.router_mode = str(router_mode).lower()
        self.router_use_residual = bool(router_use_residual)
        self.router_fusion = str(router_fusion).lower()
        self.use_router_node_bias = bool(router_node_bias)
        self.router_ablate = str(router_ablate).lower()
        self.learned_detail_gate = bool(learned_detail_gate)
        self.detail_gate_scope = str(detail_gate_scope).lower()
        self.detail_gate_min = float(max(0.0, detail_gate_min))
        self.detail_gate_max = float(min(1.0, detail_gate_max))
        if self.detail_gate_max <= self.detail_gate_min:
            raise ValueError("detail_gate_max must be greater than detail_gate_min")
        self.detail_gate_init = float(min(max(
            detail_gate_init,
            self.detail_gate_min + 1e-4,
        ), self.detail_gate_max - 1e-4))
        self.detail_gate_warmup_scale = 1.0

        valid_router_modes = {"legacy", "tri_rule"}
        valid_router_fusions = {"linear", "mlp"}
        valid_router_ablations = {"none", "coverage", "deviation", "alignment", "random"}
        valid_detail_gate_scopes = {"sample", "node"}
        if self.router_mode not in valid_router_modes:
            raise ValueError(f"router_mode must be one of {sorted(valid_router_modes)}, got {router_mode}")
        if self.router_ablate not in valid_router_ablations:
            raise ValueError(
                f"router_ablate must be one of {sorted(valid_router_ablations)}, got {router_ablate}"
            )
        if self.router_fusion not in valid_router_fusions:
            raise ValueError(
                f"router_fusion must be one of {sorted(valid_router_fusions)}, got {router_fusion}"
            )
        if self.detail_gate_scope not in valid_detail_gate_scopes:
            raise ValueError(
                "detail_gate_scope must be one of "
                f"{sorted(valid_detail_gate_scopes)}, got {detail_gate_scope}"
            )
        if self.use_memory_calibrated_router and self.router_mode == "tri_rule" and not self.use_memory:
            raise ValueError("router_mode=tri_rule requires use_memory=True for prototype alignment.")
        if self.router_use_residual and self.router_mode != "tri_rule":
            raise ValueError("router_use_residual requires router_mode=tri_rule.")
        if self.use_router_node_bias and self.router_mode != "tri_rule":
            raise ValueError("router_node_bias requires router_mode=tri_rule.")

        initial_router_weights = torch.tensor(
            [router_weight_deviation, router_weight_alignment, router_weight_coverage],
            dtype=torch.float32,
        ).clamp_min(1e-6)
        self.register_buffer("router_rule_fixed_weights", initial_router_weights)

        if self.router_fusion == "mlp":
            self.router_fusion_delta = nn.Sequential(
                nn.Linear(3, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
            nn.init.zeros_(self.router_fusion_delta[-1].weight)
            nn.init.zeros_(self.router_fusion_delta[-1].bias)

        if self.use_router_node_bias:
            self.router_node_bias = nn.Parameter(torch.zeros(len(self.node_order)))

        if self.use_memory:
            if adj_mx is None:
                raise ValueError("use_memory=True requires adj_mx to infer num_nodes.")
            num_nodes = int(adj_mx.shape[0])
            self.memory = ParametricMemory(
                num_nodes=num_nodes,
                model_dim=self.emb_dim,
                mem_num=prototype_num,
                mem_dim=prototype_dim,
                use_gate=memory_gate,
            )
            self.memory_ln = nn.LayerNorm(self.emb_dim)

        self.use_memory_enhanced_tokenizer = use_memory_enhanced_tokenizer
        if use_memory_enhanced_tokenizer:
            self.wo_conloss = wo_conloss
            if self.use_memory_calibrated_router:
                if self.summary_tokens + self.detail_tokens != self.total_tokens:
                    raise ValueError(
                        f"use_memory_calibrated_router expects summary_tokens + detail_tokens == total_tokens, "
                        f"got {self.summary_tokens} + {self.detail_tokens} != {self.total_tokens}"
                    )
                self.summaryTokenizer = TokenCompressor(
                    token_dim=token_dim,
                    token_count=self.summary_tokens,
                    emb_dim=self.emb_dim,
                    sample_len=sample_len,
                    features=input_dim,
                    dropout=dropout,
                )
                self.detailTokenizer = TokenCompressor(
                    token_dim=token_dim,
                    token_count=self.detail_tokens,
                    emb_dim=self.emb_dim,
                    sample_len=sample_len,
                    features=input_dim,
                    dropout=dropout,
                )
                if self.adaptive_detail_queries:
                    detail_hidden = max(self.emb_dim // 2, self.token_dim)
                    self.detail_query_proj = nn.Sequential(
                        nn.Linear(self.emb_dim * 2, detail_hidden),
                        nn.ReLU(),
                        nn.Linear(detail_hidden, self.detail_tokens * self.token_dim),
                    )
                if self.learned_detail_gate:
                    gate_hidden = max(self.emb_dim // 4, 32)
                    self.detail_gate = nn.Sequential(
                        nn.Linear(self.emb_dim, gate_hidden),
                        nn.ReLU(),
                        nn.Linear(gate_hidden, 1),
                    )
                    nn.init.zeros_(self.detail_gate[-1].weight)
                    gate_fraction = (
                        (self.detail_gate_init - self.detail_gate_min)
                        / (self.detail_gate_max - self.detail_gate_min)
                    )
                    nn.init.constant_(self.detail_gate[-1].bias, math.log(
                        gate_fraction / (1.0 - gate_fraction)
                    ))
            else:
                self.summaryTokenizer = TokenCompressor(token_dim=token_dim, token_count=total_tokens, emb_dim=self.emb_dim, sample_len=sample_len, features=input_dim ,dropout=dropout)


        self.spatialTokenizer =  Node2Token(sample_len=sample_len,features=input_dim,node_emb_dim=node_emb_dim,\
                                            emb_dim=self.emb_dim, \
                                            tim_dim=tim_dim,dropout=dropout,use_node_embedding=use_node_embedding)

        self.out_mlp = DecodingLayer(input_dim=output_dim*sample_len, \
                                     emb_dim=self.emb_dim, \
                                     output_dim=output_dim*output_len)

        self.timeembedding = TimeEmbedding(t_dim=t_dim)

        self.use_node_embedding = use_node_embedding
        if use_node_embedding:
            self.node_embd_layer = NodeEmbedding(adj_mx=adj_mx,node_emb_dim=node_emb_dim, k=trunc_k, dropout=dropout)

        self.use_timetoken = use_timetoken
        if use_timetoken:
            self.timeTokenizer = Time2Token(sample_len=sample_len,features=input_dim,\
                                            emb_dim=self.emb_dim, \
                                            tim_dim=tim_dim,dropout=dropout)
        
        self.layer_norm = nn.LayerNorm(self.emb_dim)
        self.last_analysis = None

    def _restore_node_order(self, x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if x is None or (not self.topological_sort_node):
            return x
        if x.dim() == 2:
            return x[:, self.node_order_rev]
        if x.dim() == 3:
            return x[:, self.node_order_rev, :]
        raise ValueError(f"Unsupported tensor rank for node-order restore: {x.dim()}")

    def _finalize_prediction(
        self,
        decoded_state: torch.Tensor,
        spatial_token: torch.Tensor,
        hidden_state: torch.Tensor,
        time_tokens: Optional[torch.Tensor],
        time_tokens_idx: Optional[int],
    ):
        s_state = decoded_state + spatial_token

        if self.topological_sort_node:
            s_state = s_state[:, self.node_order_rev, :]

        if self.use_timetoken and time_tokens is not None and time_tokens_idx is not None:
            t_state = hidden_state[:, -time_tokens_idx-1:-time_tokens_idx, :]
            t_state = t_state + time_tokens[:, -1:, :]
            s_state = s_state + t_state

        s_state = self.layer_norm(s_state)
        out = self.out_mlp(s_state)
        return out, s_state

    def _normalize_node_scores(self, x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        x = torch.clamp(x, min=0.0)
        denom = x.sum(dim=-1, keepdim=True)
        fallback = torch.full_like(x, 1.0 / max(x.shape[-1], 1))
        return torch.where(denom > eps, x / denom.clamp_min(eps), fallback)

    def _standardize_node_scores(self, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / std.clamp_min(eps)

    def _router_rule_weights(self) -> torch.Tensor:
        return self.router_rule_fixed_weights

    def _build_summary_residual(
        self,
        node_tokens: torch.Tensor,
        summary_assignments: torch.Tensor,
        eps: float = 1e-8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Reconstruct in the original node-token space. Encoded summary tokens have
        # passed through a projection and LayerNorm, so subtracting them directly
        # does not define a meaningful compression residual.
        summary_basis = torch.bmm(summary_assignments, node_tokens)
        node_to_summary = summary_assignments.transpose(1, 2)
        node_to_summary = node_to_summary / node_to_summary.sum(dim=-1, keepdim=True).clamp_min(eps)
        coarse_nodes = torch.bmm(node_to_summary, summary_basis)
        return node_tokens - coarse_nodes, coarse_nodes

    def _build_tri_rule_router(
        self,
        node_tokens: torch.Tensor,
        summary_assignments: torch.Tensor,
        prototype_alignment: torch.Tensor,
    ):
        residual, coarse_nodes = self._build_summary_residual(
            node_tokens=node_tokens,
            summary_assignments=summary_assignments,
        )
        neighbor_residual = torch.einsum("nm,bmd->bnd", self.router_adj_sorted, residual)
        deviation = torch.linalg.norm(residual - neighbor_residual, dim=-1)
        coverage = summary_assignments.mean(dim=1)

        z_deviation = self._standardize_node_scores(deviation)
        z_alignment = self._standardize_node_scores(prototype_alignment)
        z_coverage = self._standardize_node_scores(coverage)

        if self.router_ablate == "deviation":
            z_deviation = torch.zeros_like(z_deviation)
        elif self.router_ablate == "alignment":
            z_alignment = torch.zeros_like(z_alignment)
        elif self.router_ablate == "coverage":
            z_coverage = torch.zeros_like(z_coverage)

        weights = self._router_rule_weights().to(node_tokens.dtype)
        linear_priority = (
            weights[0] * z_deviation
            + weights[1] * z_alignment
            - weights[2] * z_coverage
        )
        priority = linear_priority
        if self.router_fusion == "mlp":
            rule_features = torch.stack(
                [z_deviation, z_alignment, -z_coverage],
                dim=-1,
            )
            priority = priority + self.router_fusion_delta(rule_features).squeeze(-1)
        if self.use_router_node_bias:
            priority = priority + self.router_node_bias.to(priority.dtype)[None, :]
        router_score = torch.softmax(priority, dim=-1)
        selection_score = priority

        if self.router_ablate == "random":
            selection_score = torch.rand_like(priority)
            router_score = torch.full_like(priority, 1.0 / max(priority.shape[-1], 1))
            priority = torch.zeros_like(priority)

        criteria = {
            "coverage": coverage,
            "deviation": deviation,
            "alignment": prototype_alignment,
            "coarse_nodes": coarse_nodes,
        }
        return priority, router_score, selection_score, residual, criteria

    def set_memory_regularization_scale(self, scale: float) -> None:
        self.memory_regularization_scale = float(min(max(scale, 0.0), 1.0))

    def set_detail_gate_warmup_scale(self, scale: float) -> None:
        self.detail_gate_warmup_scale = float(min(max(scale, 0.0), 1.0))

    def initialize_detail_from_summary(self) -> int:
        if not hasattr(self, "detailTokenizer") or not hasattr(self, "summaryTokenizer"):
            return 0

        summary_state = self.summaryTokenizer.state_dict()
        detail_state = self.detailTokenizer.state_dict()
        compatible_state = {}
        for name, detail_value in detail_state.items():
            summary_value = summary_state.get(name)
            if summary_value is None:
                continue
            if summary_value.shape == detail_value.shape:
                compatible_state[name] = summary_value
                continue
            if (
                name == "hyper_nodes"
                and summary_value.ndim == 3
                and detail_value.ndim == 3
                and summary_value.shape[0] == detail_value.shape[0]
                and summary_value.shape[2] == detail_value.shape[2]
                and summary_value.shape[1] >= detail_value.shape[1]
            ):
                query_idx = torch.linspace(
                    0,
                    summary_value.shape[1] - 1,
                    steps=detail_value.shape[1],
                    device=summary_value.device,
                ).round().long()
                compatible_state[name] = summary_value.index_select(1, query_idx)

        self.detailTokenizer.load_state_dict(compatible_state, strict=False)
        return len(compatible_state)

    def _build_preference_bias(
        self,
        B: int,
        N: int,
        num_queries: int,
        st_embedding: torch.Tensor,
        slow_prior: Optional[torch.Tensor],
        contextual_deviation: Optional[torch.Tensor],
        log_metrics: bool = True,
    ):
        attn_bias = None
        preference_for_metric = None

        if self.preference_bias and (slow_prior is not None):
            if contextual_deviation is not None:
                log_prior = torch.log(slow_prior + 1e-8) + self.contextual_deviation_beta * torch.log(contextual_deviation + 1e-8)
                preference_for_metric = torch.softmax(log_prior, dim=-1)
            else:
                preference_for_metric = slow_prior

            attn_bias = torch.zeros(B, num_queries, N, device=st_embedding.device, dtype=st_embedding.dtype)
            bias_queries = int(round(num_queries * self.preference_bias_frac))
            bias_queries = max(0, min(num_queries, bias_queries))
            if bias_queries > 0:
                node_log_prior = torch.log(preference_for_metric + 1e-8)
                attn_bias[:, -bias_queries:, :] = self.preference_bias_alpha * node_log_prior[:, None, :]

            if log_metrics:
                metric_loss = []
                metric_loss.append(("metric/memory_bias_queries", st_embedding.new_tensor(float(bias_queries))))
                metric_loss.append(("metric/memory_prior_entropy", -(preference_for_metric * torch.log(preference_for_metric + 1e-8)).sum(dim=-1).mean()))
                metric_loss.append(("metric/memory_prior_top5_mass", torch.topk(preference_for_metric, k=min(5, preference_for_metric.shape[-1]), dim=-1).values.sum(dim=-1).mean()))
                return attn_bias, preference_for_metric, metric_loss

        return attn_bias, preference_for_metric, []


    def _compute_contextual_deviation(
        self,
        spatial_token: torch.Tensor,
        memory_node_conf: Optional[torch.Tensor],
        other_loss: list,
    ) -> torch.Tensor:
        global_mean = spatial_token.mean(dim=1, keepdim=True)
        centered = spatial_token - global_mean
        fast_logits = torch.linalg.norm(centered, dim=-1)
        fast_logits = self._standardize_node_scores(fast_logits)
        if memory_node_conf is not None:
            conf = self._standardize_node_scores(memory_node_conf)
            fast_logits = fast_logits + 0.5 * conf
        contextual_deviation = torch.softmax(fast_logits / self.contextual_deviation_temp, dim=-1)
        other_loss.append(("metric/contextual_deviation_entropy", -(contextual_deviation * torch.log(contextual_deviation + 1e-8)).sum(dim=-1).mean()))
        other_loss.append(("metric/contextual_deviation_top5_mass", torch.topk(contextual_deviation, k=min(5, contextual_deviation.shape[-1]), dim=-1).values.sum(dim=-1).mean()))
        return contextual_deviation


    def forward(self,x:torch.FloatTensor,timestamp:torch.Tensor,prompt_prefix:Optional[torch.LongTensor],mask:Optional[torch.Tensor]=None, return_analysis: bool = False, detach_analysis: bool = True):
        other_loss = []
        analysis = {} if return_analysis else None
        self.last_analysis = None

        # timestamp (B,T,4)
        timestamp = timestamp[:,:self.sample_len,:]

        B,N,TF = x.shape #(Batch,N,T*features)
        if mask is None:
            mask = torch.ones(
                B,
                self.sample_len,
                N,
                self.input_dim,
                device=x.device,
                dtype=x.dtype,
            )
        # emb of time
        te = self.timeembedding(timestamp) #(B,T,tim_dim)
        # emb of nodes
        if self.use_node_embedding:
            ne = self.node_embd_layer()
        else:
            ne = None

        # spatial token
        spatial_token = self.spatialTokenizer(x,te,ne,mask)
        slow_prior = None
        contextual_deviation = None
        memory_node_conf = None
        prototype_alignment = None

        if self.use_memory:
            qm, attn, v = self.memory.attend(
                spatial_token,
                temperature=self.memory_nce_temperature,
            )
            spatial_token, gate_mean = self.memory.inject(spatial_token, v, return_gate=True)
            spatial_token = self.memory_ln(spatial_token)

            attn_detached = attn.detach()
            memory_node_conf = attn_detached.max(dim=-1).values
            memory_similarity = torch.matmul(
                F.normalize(qm, dim=-1),
                F.normalize(self.memory.memory, dim=-1).t(),
            )
            if memory_similarity.shape[-1] > 1:
                top2_similarity = torch.topk(memory_similarity, k=2, dim=-1).values
                prototype_alignment = top2_similarity[..., 0] - top2_similarity[..., 1]
            else:
                prototype_alignment = torch.ones_like(memory_node_conf)
            prototype_usage = attn_detached.mean(dim=(0, 1))
            other_loss.append(("metric/memory_attn_entropy", -(attn_detached * torch.log(attn_detached + 1e-8)).sum(dim=-1).mean()))
            other_loss.append(("metric/memory_attn_top1", memory_node_conf.mean()))
            other_loss.append(("metric/memory_gate_mean", gate_mean.detach()))
            other_loss.append(("metric/memory_proto_entropy", -(prototype_usage * torch.log(prototype_usage + 1e-8)).sum()))
            other_loss.append(("metric/memory_proto_top5_mass", torch.topk(prototype_usage, k=min(5, prototype_usage.shape[-1]), dim=-1).values.sum()))
            other_loss.append(("metric/memory_effective_prototypes", torch.exp(-(prototype_usage * torch.log(prototype_usage + 1e-8)).sum())))
            other_loss.append(("metric/memory_regularization_scale", spatial_token.new_tensor(self.memory_regularization_scale)))

            if self.memory_nce_weight > 0:
                L_nce = self.memory.info_nce_loss(
                    qm=qm,
                    attn=attn,
                    temperature=self.memory_nce_temperature,
                )
                other_loss.append(("metric/memory_nce_loss", L_nce.detach()))
                other_loss.append(self.memory_regularization_scale * self.memory_nce_weight * L_nce)

            if self.memory_balance_weight > 0:
                L_balance = self.memory.balance_loss(attn)
                other_loss.append(("metric/memory_balance_loss", L_balance.detach()))
                other_loss.append(self.memory_regularization_scale * self.memory_balance_weight * L_balance)

            if (self.memory_separation_weight > 0) or (self.memory_compact_weight > 0):
                L_sep, L_cmp = self.memory.aux_losses(
                    qm=qm,
                    attn=attn,
                    margin=self.memory_margin,
                    detach_posneg=self.memory_detach_posneg,
                )
                other_loss.append(("metric/memory_separation_loss", L_sep.detach()))
                other_loss.append(("metric/memory_compact_loss", L_cmp.detach()))
                if self.memory_separation_weight > 0:
                    other_loss.append(self.memory_separation_weight * L_sep)
                if self.memory_compact_weight > 0:
                    other_loss.append(self.memory_compact_weight * L_cmp)

            slow_prior = self.memory.node_prior().to(spatial_token.device)[None, :].repeat(B, 1)

        if self.use_memory_calibrated_router:
            contextual_deviation = self._compute_contextual_deviation(spatial_token, memory_node_conf, other_loss)

        if self.topological_sort_node:
            spatial_token = spatial_token[:,self.node_order,:]
            if slow_prior is not None:
                slow_prior = slow_prior[:, self.node_order]
            if contextual_deviation is not None:
                contextual_deviation = contextual_deviation[:, self.node_order]
            if memory_node_conf is not None:
                memory_node_conf = memory_node_conf[:, self.node_order]
            if prototype_alignment is not None:
                prototype_alignment = prototype_alignment[:, self.node_order]

        # spatial -> summaryTokenizer
        st_embedding = spatial_token
        s_num = N
        query_tokens = None
        router_score = None
        router_priority = None
        summary_coverage = None
        routed_mask = None
        router_residual = None
        router_criteria = None
        detail_gate = None
        if self.use_memory_enhanced_tokenizer:
            s_num = self.total_tokens
            if self.use_memory_calibrated_router:
                base_attn_bias, preference_for_metric, base_metrics = self._build_preference_bias(
                    B=B,
                    N=N,
                    num_queries=self.summary_tokens,
                    st_embedding=st_embedding,
                    slow_prior=slow_prior,
                    contextual_deviation=contextual_deviation,
                    log_metrics=True,
                )
                other_loss.extend(base_metrics)

                summary_tokens_encoded, summary_assignments, summary_query_tokens = self.summaryTokenizer.encode(
                    st_embedding,
                    query_override=None,
                    attn_bias=base_attn_bias,
                )

                summary_coverage = self._normalize_node_scores(summary_assignments.sum(dim=1))
                other_loss.append(("metric/summary_coverage_entropy", -(summary_coverage * torch.log(summary_coverage + 1e-8)).sum(dim=-1).mean()))

                compression_deficiency = None
                if self.router_mode == "tri_rule":
                    (
                        router_priority,
                        router_score,
                        router_selection_score,
                        router_residual,
                        router_criteria,
                    ) = self._build_tri_rule_router(
                        node_tokens=st_embedding,
                        summary_assignments=summary_assignments,
                        prototype_alignment=prototype_alignment,
                    )
                else:
                    router_priority = None
                    if contextual_deviation is not None:
                        router_priority = 0.6 * contextual_deviation
                        if slow_prior is not None:
                            router_priority = router_priority + 0.3 * torch.relu(contextual_deviation - slow_prior)
                    elif slow_prior is not None:
                        router_priority = slow_prior
                    elif memory_node_conf is not None:
                        router_priority = self._normalize_node_scores(memory_node_conf)
                    else:
                        router_priority = self._normalize_node_scores(torch.linalg.norm(st_embedding, dim=-1))

                    if memory_node_conf is not None:
                        conf_pos = torch.relu(memory_node_conf)
                        router_priority = router_priority + 0.1 * self._normalize_node_scores(conf_pos)

                    router_priority = self._normalize_node_scores(router_priority)
                    compression_deficiency = torch.relu(
                        router_priority - self.compression_deficiency_lambda * summary_coverage
                    )
                    demand_mass = compression_deficiency.sum(dim=-1, keepdim=True)
                    router_score = torch.where(
                        demand_mass > 1e-8,
                        compression_deficiency / demand_mass.clamp_min(1e-8),
                        router_priority,
                    )
                    router_selection_score = router_score

                if self.detach_router_scores:
                    router_selection_score = router_selection_score.detach()
                topk = min(self.routed_nodes, N)
                routed_idx = torch.topk(router_selection_score, k=topk, dim=-1).indices
                routed_mask = router_score.new_zeros(B, N)
                routed_mask.scatter_(1, routed_idx, 1.0)
                routed_score_raw = torch.gather(router_score, 1, routed_idx)
                if self.router_mode == "tri_rule":
                    router_mass = routed_score_raw.sum(dim=-1).clamp(0.0, 1.0)
                else:
                    router_mass = torch.clamp(compression_deficiency.sum(dim=-1), min=0.0, max=1.0)
                routed_score = self._normalize_node_scores(routed_score_raw)
                score_gate = torch.clamp(routed_score * routed_score.shape[-1], min=0.0, max=self.router_gate_max)

                detail_source = router_residual if self.router_use_residual else st_embedding
                routed_input = gather_node_tokens(detail_source, routed_idx)
                if self.router_mode == "legacy" and self.router_gate_alpha > 0:
                    router_gate = 1.0 + self.router_gate_alpha * (score_gate - 1.0)
                    router_gate = torch.clamp(router_gate, min=0.0, max=self.router_gate_max)
                    routed_input = routed_input * router_gate.unsqueeze(-1)
                    other_loss.append(("metric/routed_router_gate_mean", router_gate.mean()))
                else:
                    router_gate = None
                if self.router_mode == "tri_rule":
                    selected_priority = torch.gather(router_priority, 1, routed_idx)
                    selected_priority = self._standardize_node_scores(selected_priority)
                    router_bias = self.router_bias_alpha * selected_priority[:, None, :].expand(
                        B, self.detail_tokens, topk
                    )
                else:
                    router_bias = self.router_bias_alpha * torch.log(routed_score + 1e-8)[:, None, :].expand(
                        B, self.detail_tokens, topk
                    )

                if self.learned_detail_gate:
                    if self.detail_gate_scope == "node":
                        gate_context = routed_input
                    else:
                        gate_context = (routed_score.unsqueeze(-1) * routed_input).sum(dim=1)
                    gate_fraction = torch.sigmoid(self.detail_gate(gate_context)).squeeze(-1)
                    predicted_detail_gate = self.detail_gate_min + (
                        self.detail_gate_max - self.detail_gate_min
                    ) * gate_fraction
                    detail_gate = (
                        (1.0 - self.detail_gate_warmup_scale) * self.detail_gate_init
                        + self.detail_gate_warmup_scale * predicted_detail_gate
                    )
                    other_loss.append(("metric/detail_gate_mean", detail_gate.mean()))
                    other_loss.append((
                        "metric/detail_gate_warmup_scale",
                        st_embedding.new_tensor(self.detail_gate_warmup_scale),
                    ))

                detail_query_override = None
                if self.adaptive_detail_queries:
                    detail_mean = (routed_score.unsqueeze(-1) * routed_input).sum(dim=1)
                    detail_max = routed_input.max(dim=1).values
                    routed_context = torch.cat([detail_mean, detail_max], dim=-1)
                    detail_query_delta = torch.tanh(self.detail_query_proj(routed_context)).view(B, self.detail_tokens, self.token_dim)
                    detail_query_override = self.detailTokenizer.hyper_nodes.repeat(B, 1, 1) + \
                        self.detail_query_scale * router_mass[:, None, None] * detail_query_delta
                    other_loss.append(("metric/detail_query_delta_norm", detail_query_delta.norm(dim=-1).mean()))

                detail_tokens_encoded, detail_assignments, detail_query_tokens = self.detailTokenizer.encode(
                    routed_input,
                    query_override=detail_query_override,
                    attn_bias=router_bias,
                )

                detail_focus_target = routed_score.detach() if self.detach_router_scores else routed_score
                detail_attn_mean = detail_assignments.mean(dim=1)
                detail_focus_loss = -(detail_focus_target * torch.log(detail_attn_mean + 1e-8)).sum(dim=-1).mean()

                gathered_cover = torch.gather(summary_coverage, 1, routed_idx)
                other_loss.append(("metric/router_mass", router_mass.mean()))
                if compression_deficiency is not None:
                    other_loss.append(("metric/compression_deficiency_mass", compression_deficiency.sum(dim=-1).mean()))
                other_loss.append(("metric/detail_focus_ce", detail_focus_loss.detach()))
                other_loss.append(("metric/detail_region_entropy", -(routed_score * torch.log(routed_score + 1e-8)).sum(dim=-1).mean()))
                other_loss.append(("metric/detail_selected_cover", gathered_cover.mean()))
                other_loss.append(("metric/router_score_gate_mean", score_gate.mean()))
                other_loss.append(("metric/routed_nodes", st_embedding.new_tensor(float(topk))))
                if self.router_mode == "tri_rule":
                    router_weights = self._router_rule_weights()
                    other_loss.append(("metric/router_weight_deviation", router_weights[0]))
                    other_loss.append(("metric/router_weight_alignment", router_weights[1]))
                    other_loss.append(("metric/router_weight_coverage", router_weights[2]))
                    other_loss.append(("metric/router_residual_norm", torch.linalg.norm(router_residual, dim=-1).mean()))
                    other_loss.append(("metric/router_deviation_mean", router_criteria["deviation"].mean()))
                    other_loss.append(("metric/router_alignment_mean", router_criteria["alignment"].mean()))

                if not self.wo_conloss:
                    scale = summary_assignments.sum(dim=1)
                    tokenizer_score = torch.einsum('bmn,bhn->bhm', self.adj_mx[None, :, :], summary_assignments)
                    other_loss.append(-((tokenizer_score * summary_assignments - summary_assignments * summary_assignments)).sum(dim=2).mean() * 10)

                    Dirichlet = torch.distributions.dirichlet.Dirichlet(self.alpha)
                    p_dir = torch.softmax(scale, dim=-1)
                    p_dir = torch.clamp(p_dir, min=1e-8)
                    p_dir = p_dir / p_dir.sum(dim=-1, keepdim=True)
                    other_loss.append(-Dirichlet.log_prob(p_dir).sum())

                    if preference_for_metric is not None:
                        p_model = torch.softmax(scale, dim=-1)
                        kl = (p_model * (torch.log(p_model + 1e-8) - torch.log(preference_for_metric + 1e-8))).sum(dim=-1).mean()
                        other_loss.append(("metric/preference_kl", kl.detach()))

                    if summary_assignments.shape[1] > 1:
                        attn_norm = summary_assignments / (summary_assignments.norm(dim=-1, keepdim=True) + 1e-8)
                        sim = torch.matmul(attn_norm, attn_norm.transpose(1, 2))
                        q = sim.shape[-1]
                        off_diag = (sim.sum(dim=(1, 2)) - sim.diagonal(dim1=1, dim2=2).sum(dim=1)) / max(q * (q - 1), 1)
                        other_loss.append(("metric/tokenizer_query_cosine", off_diag.mean()))

                st_embedding = torch.cat([summary_tokens_encoded, detail_tokens_encoded], dim=1)
                query_tokens = (
                    summary_query_tokens,
                    detail_query_tokens,
                    routed_idx,
                    routed_score,
                    router_mass,
                    router_residual,
                    detail_gate,
                )
            else:
                attn_bias, preference_for_metric, base_metrics = self._build_preference_bias(
                    B=B,
                    N=N,
                    num_queries=self.total_tokens,
                    st_embedding=st_embedding,
                    slow_prior=slow_prior,
                    contextual_deviation=contextual_deviation,
                    log_metrics=True,
                )
                other_loss.extend(base_metrics)

                st_embedding,attn_weights,query_tokens = self.summaryTokenizer.encode(
                    st_embedding,
                    query_override=query_tokens,
                    attn_bias=attn_bias,
                ) #(B,N',D) #attn_weights(B,N',N)
                if not self.wo_conloss:
                    scale = attn_weights.sum(dim=1)#(B,N)

                    tokenizer_score = torch.einsum('bmn,bhn->bhm',self.adj_mx[None,:,:],attn_weights)
                    other_loss.append(-((tokenizer_score*attn_weights-attn_weights*attn_weights)).sum(dim=2).mean()*10)

                    Dirichlet = torch.distributions.dirichlet.Dirichlet(self.alpha)
                    p_dir = torch.softmax(scale, dim=-1)
                    p_dir = torch.clamp(p_dir, min=1e-8)
                    p_dir = p_dir / p_dir.sum(dim=-1, keepdim=True)
                    other_loss.append(-Dirichlet.log_prob(p_dir).sum())

                    if preference_for_metric is not None:
                        p_model = torch.softmax(scale, dim=-1)
                        kl = (p_model * (torch.log(p_model + 1e-8) - torch.log(preference_for_metric + 1e-8))).sum(dim=-1).mean()
                        other_loss.append(("metric/preference_kl", kl.detach()))

                    if attn_weights.shape[1] > 1:
                        attn_norm = attn_weights / (attn_weights.norm(dim=-1, keepdim=True) + 1e-8)
                        sim = torch.matmul(attn_norm, attn_norm.transpose(1, 2))
                        q = sim.shape[-1]
                        off_diag = (sim.sum(dim=(1, 2)) - sim.diagonal(dim1=1, dim2=2).sum(dim=1)) / max(q * (q - 1), 1)
                        other_loss.append(("metric/tokenizer_query_cosine", off_diag.mean()))

        time_tokens = None
        time_tokens_idx = None
        if self.use_timetoken:
            time_tokens = self.timeTokenizer(x,te,mask)
            time_tokens_idx = st_embedding.shape[1]
            st_embedding = torch.concat([time_tokens,st_embedding],dim=1)

        if prompt_prefix is not None:
            prompt_len,_ = prompt_prefix.shape
            prompt_embedding = self.basemodel.getembedding(prompt_prefix).view(1,prompt_len,-1)
            prompt_embedding = prompt_embedding.repeat(B,1,1)
            st_embedding = torch.concat([prompt_embedding,st_embedding],dim=1)

        hidden_state = self.basemodel(st_embedding)
        decoded_state = hidden_state[:,-s_num:,:]


        if self.use_memory_enhanced_tokenizer:
            if self.use_memory_calibrated_router:
                summary_hidden = decoded_state[:, :self.summary_tokens, :]
                detail_hidden = decoded_state[:, self.summary_tokens:, :]
                (
                    _,
                    _,
                    routed_idx,
                    routed_score,
                    router_mass,
                    router_residual,
                    detail_gate,
                ) = query_tokens

                summary_out = self.summaryTokenizer.decode(summary_hidden, spatial_token, query_override=query_tokens[0])
                detail_source = router_residual if self.router_use_residual else spatial_token
                routed_input = gather_node_tokens(detail_source, routed_idx)
                score_gate = torch.clamp(routed_score * routed_score.shape[-1], min=0.0, max=self.router_gate_max)
                if self.router_mode == "legacy" and self.router_gate_alpha > 0:
                    router_gate = 1.0 + self.router_gate_alpha * (score_gate - 1.0)
                    router_gate = torch.clamp(router_gate, min=0.0, max=self.router_gate_max)
                    routed_input = routed_input * router_gate.unsqueeze(-1)
                detail_out_subset = self.detailTokenizer.decode(detail_hidden, routed_input, query_override=query_tokens[1])

                detail_scale = detail_gate if self.learned_detail_gate else router_mass
                if detail_scale.ndim == 1:
                    detail_scale = detail_scale[:, None]
                detail_out_subset = detail_out_subset * (
                    self.detail_residual_scale * detail_scale[:, :, None]
                )
                detail_full = torch.zeros_like(spatial_token)
                detail_full.scatter_add_(1, routed_idx.unsqueeze(-1).expand(-1, -1, detail_out_subset.shape[-1]), detail_out_subset)
                decoded_state = summary_out + detail_full
            else:
                decoded_state = self.summaryTokenizer.decode(decoded_state,spatial_token,query_override=query_tokens)

        out, final_state = self._finalize_prediction(
            decoded_state=decoded_state,
            spatial_token=spatial_token,
            hidden_state=hidden_state,
            time_tokens=time_tokens,
            time_tokens_idx=time_tokens_idx,
        )

        if return_analysis and self.use_memory_enhanced_tokenizer and self.use_memory_calibrated_router:
            summary_pred, _ = self._finalize_prediction(
                decoded_state=summary_out,
                spatial_token=spatial_token,
                hidden_state=hidden_state,
                time_tokens=time_tokens,
                time_tokens_idx=time_tokens_idx,
            )
            maybe_detach = (lambda value: value.detach()) if detach_analysis else (lambda value: value)
            analysis = {
                "summary_pred": maybe_detach(summary_pred),
                "full_pred": maybe_detach(out),
                "detail_pred": maybe_detach(out - summary_pred),
                "router_score": self._restore_node_order(maybe_detach(router_score)),
                "router_priority": self._restore_node_order(maybe_detach(router_priority)),
                "summary_coverage": self._restore_node_order(maybe_detach(summary_coverage)),
                "routed_mask": self._restore_node_order(maybe_detach(routed_mask)),
                "routed_score": maybe_detach(routed_score),
                "router_mass": maybe_detach(router_mass),
                "memory_node_conf": self._restore_node_order(maybe_detach(memory_node_conf)) if memory_node_conf is not None else None,
                "slow_prior": self._restore_node_order(maybe_detach(slow_prior)) if slow_prior is not None else None,
                "contextual_deviation": self._restore_node_order(maybe_detach(contextual_deviation)) if contextual_deviation is not None else None,
                "prototype_alignment": self._restore_node_order(maybe_detach(prototype_alignment)) if prototype_alignment is not None else None,
                "router_residual_norm": self._restore_node_order(
                    torch.linalg.norm(maybe_detach(router_residual), dim=-1)
                ) if router_residual is not None else None,
                "router_coverage": self._restore_node_order(
                    maybe_detach(router_criteria["coverage"])
                ) if router_criteria is not None else None,
                "router_deviation": self._restore_node_order(
                    maybe_detach(router_criteria["deviation"])
                ) if router_criteria is not None else None,
                "detail_gate": maybe_detach(detail_gate) if detail_gate is not None else None,
            }
            self.last_analysis = analysis
            return out, other_loss, analysis

        if return_analysis:
            self.last_analysis = analysis
            return out, other_loss, analysis

        return out, other_loss

    def grad_state_dict(self):
        params_to_save = filter(lambda p: p[1].requires_grad, self.named_parameters())
        save_list = [p[0] for p in params_to_save]
        return  {name: param.detach() for name, param in self.state_dict().items() if name in save_list}
        
    
    def save(self, path:str):
        
        selected_state_dict = self.grad_state_dict()
        torch.save(selected_state_dict, path)
    
    def load(self, path:str):

        loaded_params = torch.load(path)
        self.load_state_dict(loaded_params,strict=False)
    
    def params_num(self):
        total_params = sum(p.numel() for p in self.parameters())
        total_params += sum(p.numel() for p in self.buffers())
        
        total_trainable_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad)
        
        return total_params, total_trainable_params

    def setadj(self,adj_mx,dis_mx):
        adj_tensor = torch.as_tensor(adj_mx, dtype=torch.float32)
        dis_tensor = torch.as_tensor(dis_mx, dtype=torch.float32)
        degree = adj_tensor.sum(dim=1)
        N = adj_tensor.shape[0]
        alpha = torch.full((N,), 1.05, dtype=torch.float32) + torch.softmax(degree, dim=0) * 5

        self.node_order,self.node_order_rev = topological_sort(adj_mx)
        order = torch.as_tensor(self.node_order, dtype=torch.long)

        router_adj = torch.maximum(adj_tensor, adj_tensor.t())
        router_adj.fill_diagonal_(0.0)
        isolated = router_adj.sum(dim=-1) == 0
        if isolated.any():
            router_adj[isolated, isolated] = 1.0
        router_adj = router_adj / router_adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        router_adj_sorted = router_adj.index_select(0, order).index_select(1, order)

        self.register_buffer("adj_mx", adj_tensor)
        self.register_buffer("dis_mx", dis_tensor)
        self.register_buffer("d_mx", degree)
        self.register_buffer("alpha", alpha)
        self.register_buffer("router_adj_sorted", router_adj_sorted)


# if __name__ == "__main__":
    
    # model = Phi4ST_GNN(8)

    # data = torch.rand(1,12,8)

    # print(model(x=data))

    # optimizer = torch.optim.Adam(params=filter(lambda x: x.requires_grad ,model.parameters()),lr=1e-3)

    # model.save('test.pth')

    # model.load('test.pth')
