from typing import Iterator, Mapping
import torch
import torch.nn as nn
from typing import Any, Dict, Optional, Tuple, Union
from utils.utils import norm_Adj, lap_eig, topological_sort
from model.sandglassAttn import SAG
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
        x += self.mask_token(mask) #test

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
                  node_emb_dim , sag_dim, sag_tokens, \
                 adj_mx = None, dis_mx = None , use_node_embedding = True,\
                 use_timetoken = True, use_sandglassAttn = True, \
                 dropout = 0, trunc_k = 16, t_dim = 64,wo_conloss=False, \
                 use_memory: bool = False, mem_num: int = 128, mem_dim: int = 64, \
                 mem_gate: bool = True, mem_lam: float = 0.0, mem_mu: float = 0.0, \
                 mem_margin: float = 1.0, mem_detach_posneg: bool = True, \
                 mem_score_bias: bool = False, mem_score_bias_alpha: float = 0.3, \
                 mem_query_bias_frac: float = 1.0, \
                 rahm: bool = False, rahm_fast_queries: int = 0, rahm_fast_beta: float = 0.5, \
                 rahm_fast_temp: float = 6.0, rahm_bias_only: bool = False, \
                 selective_detail: bool = False, base_sag_tokens: int = 64, detail_sag_tokens: int = 32, \
                 detail_topk: int = 64, detail_neighbor_mix: float = 0.25, detail_cover_lambda: float = 0.7, \
                 detail_bias_alpha: float = 0.8, detail_focus_weight: float = 0.02, \
                 detail_residual_alpha: float = 1.0, detail_input_gate_alpha: float = 0.0, \
                 detail_output_gate_alpha: float = 1.0, detail_gate_max: float = 2.0, \
                 detail_detach_selector: bool = False, \
                 detail_adaptive_queries: bool = False, detail_query_alpha: float = 1.0):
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
        self.sag_tokens = sag_tokens
        self.sag_dim = sag_dim

        self.use_memory = bool(use_memory)
        self.mem_lam = float(mem_lam)
        self.mem_mu = float(mem_mu)
        self.mem_margin = float(mem_margin)
        self.mem_detach_posneg = bool(mem_detach_posneg)
        self.mem_score_bias = bool(mem_score_bias)
        self.mem_score_bias_alpha = float(mem_score_bias_alpha)
        self.mem_query_bias_frac = float(mem_query_bias_frac)

        self.rahm = bool(rahm)
        self.rahm_fast_queries = int(max(0, min(sag_tokens, rahm_fast_queries)))
        self.rahm_fast_beta = float(rahm_fast_beta)
        self.rahm_fast_temp = float(max(1e-6, rahm_fast_temp))
        self.rahm_bias_only = bool(rahm_bias_only)
        self.selective_detail = bool(selective_detail)
        self.base_sag_tokens = int(max(1, base_sag_tokens))
        self.detail_sag_tokens = int(max(1, detail_sag_tokens))
        self.detail_topk = int(max(1, detail_topk))
        self.detail_neighbor_mix = float(min(max(detail_neighbor_mix, 0.0), 1.0))
        self.detail_cover_lambda = float(max(0.0, detail_cover_lambda))
        self.detail_bias_alpha = float(detail_bias_alpha)
        self.detail_focus_weight = float(max(0.0, detail_focus_weight))
        self.detail_residual_alpha = float(detail_residual_alpha)
        self.detail_input_gate_alpha = float(max(0.0, detail_input_gate_alpha))
        self.detail_output_gate_alpha = float(max(0.0, detail_output_gate_alpha))
        self.detail_gate_max = float(max(1e-6, detail_gate_max))
        self.detail_detach_selector = bool(detail_detach_selector)
        self.detail_adaptive_queries = bool(detail_adaptive_queries)
        self.detail_query_alpha = float(detail_query_alpha)

        if self.use_memory:
            if adj_mx is None:
                raise ValueError("use_memory=True requires adj_mx to infer num_nodes.")
            num_nodes = int(adj_mx.shape[0])
            self.memory = ParametricMemory(
                num_nodes=num_nodes,
                model_dim=self.emb_dim,
                mem_num=mem_num,
                mem_dim=mem_dim,
                use_gate=mem_gate,
            )
            self.mem_ln = nn.LayerNorm(self.emb_dim)

        self.use_sandglassAttn = use_sandglassAttn
        if use_sandglassAttn:
            self.wo_conloss = wo_conloss
            if self.selective_detail:
                if self.base_sag_tokens + self.detail_sag_tokens != self.sag_tokens:
                    raise ValueError(
                        f"selective_detail expects base_sag_tokens + detail_sag_tokens == sag_tokens, "
                        f"got {self.base_sag_tokens} + {self.detail_sag_tokens} != {self.sag_tokens}"
                    )
                if (self.rahm_fast_queries > 0) and (not self.rahm_bias_only):
                    raise ValueError("selective_detail currently supports stable/bias-only RaHM only.")
                self.baseSandglassAttn = SAG(
                    sag_dim=sag_dim,
                    sag_tokens=self.base_sag_tokens,
                    emb_dim=self.emb_dim,
                    sample_len=sample_len,
                    features=input_dim,
                    dropout=dropout,
                )
                self.detailSandglassAttn = SAG(
                    sag_dim=sag_dim,
                    sag_tokens=self.detail_sag_tokens,
                    emb_dim=self.emb_dim,
                    sample_len=sample_len,
                    features=input_dim,
                    dropout=dropout,
                )
                if self.detail_adaptive_queries:
                    detail_hidden = max(self.emb_dim // 2, self.sag_dim)
                    self.detail_query_proj = nn.Sequential(
                        nn.Linear(self.emb_dim * 2, detail_hidden),
                        nn.ReLU(),
                        nn.Linear(detail_hidden, self.detail_sag_tokens * self.sag_dim),
                    )
            else:
                self.sandglassAttn = SAG(sag_dim=sag_dim, sag_tokens=sag_tokens, emb_dim=self.emb_dim, sample_len=sample_len, features=input_dim ,dropout=dropout)
            if (not self.selective_detail) and self.rahm and self.rahm_fast_queries > 0 and not self.rahm_bias_only:
                fast_hidden = max(self.emb_dim // 2, self.sag_dim)
                self.rahm_fast_query_proj = nn.Sequential(
                    nn.Linear(self.emb_dim * 2, fast_hidden),
                    nn.ReLU(),
                    nn.Linear(fast_hidden, self.rahm_fast_queries * self.sag_dim),
                )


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

    def _build_prior_bias(
        self,
        B: int,
        N: int,
        num_queries: int,
        st_embedding: torch.Tensor,
        slow_prior: Optional[torch.Tensor],
        fast_prior: Optional[torch.Tensor],
        fast_residual: Optional[torch.Tensor],
        log_metrics: bool = True,
    ):
        attn_bias = None
        prior_for_metric = None

        if self.mem_score_bias and (slow_prior is not None):
            if fast_prior is not None and not self.rahm_bias_only:
                log_prior = torch.log(slow_prior + 1e-8) + self.rahm_fast_beta * torch.log(fast_prior + 1e-8)
                prior_for_metric = torch.softmax(log_prior, dim=-1)
            else:
                prior_for_metric = slow_prior

            attn_bias = torch.zeros(B, num_queries, N, device=st_embedding.device, dtype=st_embedding.dtype)
            bias_queries = int(round(num_queries * self.mem_query_bias_frac))
            bias_queries = max(0, min(num_queries, bias_queries))
            if bias_queries > 0:
                if self.rahm_bias_only and fast_residual is not None and self.rahm_fast_queries > 0:
                    fast_q = min(self.rahm_fast_queries, bias_queries)
                    slow_q = max(0, bias_queries - fast_q)
                    slow_log_prior = torch.log(slow_prior + 1e-8)
                    if fast_q > 0:
                        fast_log_prior = slow_log_prior + self.rahm_fast_beta * fast_residual
                        attn_bias[:, :fast_q, :] = self.mem_score_bias_alpha * fast_log_prior[:, None, :]
                    if slow_q > 0:
                        attn_bias[:, -slow_q:, :] = self.mem_score_bias_alpha * slow_log_prior[:, None, :]
                elif fast_prior is not None and self.rahm_fast_queries > 0:
                    fast_q = min(self.rahm_fast_queries, bias_queries)
                    slow_q = max(0, bias_queries - fast_q)
                    if fast_q > 0:
                        attn_bias[:, :fast_q, :] = self.mem_score_bias_alpha * torch.log(fast_prior + 1e-8)[:, None, :]
                    if slow_q > 0:
                        attn_bias[:, num_queries - slow_q :, :] = self.mem_score_bias_alpha * torch.log(slow_prior + 1e-8)[:, None, :]
                else:
                    node_log_prior = torch.log(prior_for_metric + 1e-8)
                    attn_bias[:, -bias_queries:, :] = self.mem_score_bias_alpha * node_log_prior[:, None, :]

            if log_metrics:
                metric_loss = []
                metric_loss.append(("metric/memory_bias_queries", st_embedding.new_tensor(float(bias_queries))))
                metric_loss.append(("metric/memory_prior_entropy", -(prior_for_metric * torch.log(prior_for_metric + 1e-8)).sum(dim=-1).mean()))
                metric_loss.append(("metric/memory_prior_top5_mass", torch.topk(prior_for_metric, k=min(5, prior_for_metric.shape[-1]), dim=-1).values.sum(dim=-1).mean()))
                return attn_bias, prior_for_metric, metric_loss

        return attn_bias, prior_for_metric, []


    def forward(self,x:torch.FloatTensor,timestamp:torch.Tensor,prompt_prefix:Optional[torch.LongTensor],mask:torch.LongTensor, return_analysis: bool = False):
        other_loss = []
        analysis = {} if return_analysis else None
        self.last_analysis = None

        # timestamp (B,T,4)
        timestamp = timestamp[:,:self.sample_len,:]

        B,N,TF = x.shape #(Batch,N,T*features)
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
        fast_prior = None
        fast_residual = None
        memory_node_conf = None

        if self.use_memory:
            qm, attn, v = self.memory.attend(spatial_token)
            spatial_token, gate_mean = self.memory.inject(spatial_token, v, return_gate=True)
            spatial_token = self.mem_ln(spatial_token)

            attn_detached = attn.detach()
            memory_node_conf = attn_detached.max(dim=-1).values
            prototype_usage = attn_detached.mean(dim=(0, 1))
            other_loss.append(("metric/memory_attn_entropy", -(attn_detached * torch.log(attn_detached + 1e-8)).sum(dim=-1).mean()))
            other_loss.append(("metric/memory_attn_top1", memory_node_conf.mean()))
            other_loss.append(("metric/memory_gate_mean", gate_mean.detach()))
            other_loss.append(("metric/memory_proto_entropy", -(prototype_usage * torch.log(prototype_usage + 1e-8)).sum()))
            other_loss.append(("metric/memory_proto_top5_mass", torch.topk(prototype_usage, k=min(5, prototype_usage.shape[-1]), dim=-1).values.sum()))

            if (self.mem_lam > 0) or (self.mem_mu > 0):
                L_sep, L_cmp = self.memory.aux_losses(
                    qm=qm,
                    attn=attn,
                    margin=self.mem_margin,
                    detach_posneg=self.mem_detach_posneg,
                )
                if self.mem_lam > 0:
                    other_loss.append(self.mem_lam * L_sep)
                if self.mem_mu > 0:
                    other_loss.append(self.mem_mu * L_cmp)

            slow_prior = self.memory.node_prior().to(spatial_token.device)[None, :].repeat(B, 1)

        if self.rahm:
            regime_source = spatial_token.detach() if self.rahm_bias_only else spatial_token
            global_mean = regime_source.mean(dim=1, keepdim=True)
            centered = regime_source - global_mean
            fast_logits = torch.linalg.norm(centered, dim=-1)
            fast_logits = (fast_logits - fast_logits.mean(dim=-1, keepdim=True)) / (fast_logits.std(dim=-1, keepdim=True) + 1e-8)
            if memory_node_conf is not None:
                conf = (memory_node_conf - memory_node_conf.mean(dim=-1, keepdim=True)) / (memory_node_conf.std(dim=-1, keepdim=True) + 1e-8)
                fast_logits = fast_logits + 0.5 * conf
            fast_prior = torch.softmax(fast_logits / self.rahm_fast_temp, dim=-1)
            fast_residual = torch.tanh(fast_logits / self.rahm_fast_temp)
            other_loss.append(("metric/rahm_fast_prior_entropy", -(fast_prior * torch.log(fast_prior + 1e-8)).sum(dim=-1).mean()))
            other_loss.append(("metric/rahm_fast_prior_top5_mass", torch.topk(fast_prior, k=min(5, fast_prior.shape[-1]), dim=-1).values.sum(dim=-1).mean()))
            other_loss.append(("metric/rahm_fast_residual_abs", fast_residual.abs().mean()))
            if self.rahm_fast_queries > 0 and not self.rahm_bias_only:
                regime_summary = torch.cat([global_mean.squeeze(1), spatial_token.max(dim=1).values], dim=-1)
                fast_queries = self.rahm_fast_query_proj(regime_summary).view(B, self.rahm_fast_queries, self.sag_dim)
            else:
                fast_queries = None
        else:
            fast_queries = None

        if self.topological_sort_node:
            spatial_token = spatial_token[:,self.node_order,:]
            if slow_prior is not None:
                slow_prior = slow_prior[:, self.node_order]
            if fast_prior is not None:
                fast_prior = fast_prior[:, self.node_order]
            if memory_node_conf is not None:
                memory_node_conf = memory_node_conf[:, self.node_order]

        # spatial -> sandglassAttn
        st_embedding = spatial_token
        s_num = N
        query_tokens = None
        detail_score = None
        priority = None
        base_cover = None
        selected_mask = None
        if self.use_sandglassAttn:
            s_num = self.sag_tokens
            if self.selective_detail:
                base_attn_bias, prior_for_metric, base_metrics = self._build_prior_bias(
                    B=B,
                    N=N,
                    num_queries=self.base_sag_tokens,
                    st_embedding=st_embedding,
                    slow_prior=slow_prior,
                    fast_prior=fast_prior,
                    fast_residual=fast_residual,
                    log_metrics=True,
                )
                other_loss.extend(base_metrics)

                base_latents, base_attn_weights, base_query_tokens = self.baseSandglassAttn.encode(
                    st_embedding,
                    query_override=None,
                    attn_bias=base_attn_bias,
                )

                base_cover = self._normalize_node_scores(base_attn_weights.sum(dim=1))
                other_loss.append(("metric/base_cover_entropy", -(base_cover * torch.log(base_cover + 1e-8)).sum(dim=-1).mean()))

                priority = None
                if fast_prior is not None:
                    priority = 0.6 * fast_prior
                    if slow_prior is not None:
                        priority = priority + 0.3 * torch.relu(fast_prior - slow_prior)
                elif slow_prior is not None:
                    priority = slow_prior
                elif memory_node_conf is not None:
                    priority = self._normalize_node_scores(memory_node_conf)
                else:
                    priority = self._normalize_node_scores(torch.linalg.norm(st_embedding, dim=-1))

                if memory_node_conf is not None:
                    conf_pos = torch.relu(memory_node_conf)
                    priority = priority + 0.1 * self._normalize_node_scores(conf_pos)

                priority = self._normalize_node_scores(priority)
                detail_demand = torch.relu(priority - self.detail_cover_lambda * base_cover)
                demand_mass = detail_demand.sum(dim=-1, keepdim=True)
                detail_score = torch.where(demand_mass > 1e-8, detail_demand / demand_mass.clamp_min(1e-8), priority)

                if self.detail_neighbor_mix > 0:
                    neigh_score = torch.matmul(detail_score, self.adj_mx)
                    neigh_score = self._normalize_node_scores(neigh_score)
                    detail_score = self._normalize_node_scores(
                        (1.0 - self.detail_neighbor_mix) * detail_score + self.detail_neighbor_mix * neigh_score
                    )

                selector_score = detail_score.detach() if self.detail_detach_selector else detail_score
                topk = min(self.detail_topk, N)
                hard_idx = torch.topk(selector_score, k=topk, dim=-1).indices
                selected_mask = detail_score.new_zeros(B, N)
                selected_mask.scatter_(1, hard_idx, 1.0)
                selected_score = torch.gather(detail_score, 1, hard_idx)
                selected_score = self._normalize_node_scores(selected_score)
                score_gate = torch.clamp(selected_score * selected_score.shape[-1], min=0.0, max=self.detail_gate_max)

                detail_gamma = torch.clamp(detail_demand.sum(dim=-1), min=0.0, max=1.0)
                detail_input = gather_node_tokens(st_embedding, hard_idx)
                if self.detail_input_gate_alpha > 0:
                    input_gate = 1.0 + self.detail_input_gate_alpha * (score_gate - 1.0)
                    input_gate = torch.clamp(input_gate, min=0.0, max=self.detail_gate_max)
                    detail_input = detail_input * input_gate.unsqueeze(-1)
                    other_loss.append(("metric/detail_input_gate_mean", input_gate.mean()))
                else:
                    input_gate = None
                detail_bias = self.detail_bias_alpha * torch.log(selected_score + 1e-8)[:, None, :].expand(B, self.detail_sag_tokens, topk)
                detail_query_override = None
                if self.detail_adaptive_queries:
                    detail_mean = (selected_score.unsqueeze(-1) * detail_input).sum(dim=1)
                    detail_max = detail_input.max(dim=1).values
                    detail_context = torch.cat([detail_mean, detail_max], dim=-1)
                    detail_query_delta = torch.tanh(self.detail_query_proj(detail_context)).view(B, self.detail_sag_tokens, self.sag_dim)
                    detail_query_override = self.detailSandglassAttn.hyper_nodes.repeat(B, 1, 1) + \
                        self.detail_query_alpha * detail_gamma[:, None, None] * detail_query_delta
                    other_loss.append(("metric/detail_query_delta_norm", detail_query_delta.norm(dim=-1).mean()))

                detail_latents, detail_attn_weights, detail_query_tokens = self.detailSandglassAttn.encode(
                    detail_input,
                    query_override=detail_query_override,
                    attn_bias=detail_bias,
                )

                detail_focus_target = selected_score.detach() if self.detail_detach_selector else selected_score
                detail_attn_mean = detail_attn_weights.mean(dim=1)
                detail_focus_loss = -(detail_focus_target * torch.log(detail_attn_mean + 1e-8)).sum(dim=-1).mean()
                if self.detail_focus_weight > 0:
                    other_loss.append(self.detail_focus_weight * detail_focus_loss)

                gathered_cover = torch.gather(base_cover, 1, hard_idx)
                other_loss.append(("metric/detail_gamma", detail_gamma.mean()))
                other_loss.append(("metric/detail_demand_mass", detail_demand.sum(dim=-1).mean()))
                other_loss.append(("metric/detail_focus_ce", detail_focus_loss.detach()))
                other_loss.append(("metric/detail_region_entropy", -(selected_score * torch.log(selected_score + 1e-8)).sum(dim=-1).mean()))
                other_loss.append(("metric/detail_selected_cover", gathered_cover.mean()))
                other_loss.append(("metric/detail_score_gate_mean", score_gate.mean()))
                other_loss.append(("metric/detail_topk", st_embedding.new_tensor(float(topk))))

                if not self.wo_conloss:
                    scale = base_attn_weights.sum(dim=1)
                    sag_score = torch.einsum('bmn,bhn->bhm', self.adj_mx[None, :, :], base_attn_weights)
                    other_loss.append(-((sag_score * base_attn_weights - base_attn_weights * base_attn_weights)).sum(dim=2).mean() * 10)

                    Dirichlet = torch.distributions.dirichlet.Dirichlet(self.alpha)
                    p_dir = torch.softmax(scale, dim=-1)
                    p_dir = torch.clamp(p_dir, min=1e-8)
                    p_dir = p_dir / p_dir.sum(dim=-1, keepdim=True)
                    other_loss.append(-Dirichlet.log_prob(p_dir).sum())

                    if prior_for_metric is not None:
                        p_model = torch.softmax(scale, dim=-1)
                        kl = (p_model * (torch.log(p_model + 1e-8) - torch.log(prior_for_metric + 1e-8))).sum(dim=-1).mean()
                        other_loss.append(("metric/sag_prior_kl", kl.detach()))

                    if base_attn_weights.shape[1] > 1:
                        attn_norm = base_attn_weights / (base_attn_weights.norm(dim=-1, keepdim=True) + 1e-8)
                        sim = torch.matmul(attn_norm, attn_norm.transpose(1, 2))
                        q = sim.shape[-1]
                        off_diag = (sim.sum(dim=(1, 2)) - sim.diagonal(dim1=1, dim2=2).sum(dim=1)) / max(q * (q - 1), 1)
                        other_loss.append(("metric/sag_query_cosine", off_diag.mean()))

                st_embedding = torch.cat([base_latents, detail_latents], dim=1)
                query_tokens = (base_query_tokens, detail_query_tokens, hard_idx, selected_score, detail_gamma)
            else:
                attn_bias, prior_for_metric, base_metrics = self._build_prior_bias(
                    B=B,
                    N=N,
                    num_queries=self.sag_tokens,
                    st_embedding=st_embedding,
                    slow_prior=slow_prior,
                    fast_prior=fast_prior,
                    fast_residual=fast_residual,
                    log_metrics=True,
                )
                other_loss.extend(base_metrics)

                if fast_queries is not None:
                    slow_queries = self.sandglassAttn.hyper_nodes[:, : self.sag_tokens - self.rahm_fast_queries, :].repeat(B, 1, 1)
                    query_tokens = torch.cat([fast_queries, slow_queries], dim=1)
                    other_loss.append(("metric/rahm_fast_query_norm", fast_queries.norm(dim=-1).mean()))
                st_embedding,attn_weights,query_tokens = self.sandglassAttn.encode(
                    st_embedding,
                    query_override=query_tokens,
                    attn_bias=attn_bias,
                ) #(B,N',D) #attn_weights(B,N',N)
                if not self.wo_conloss:
                    scale = attn_weights.sum(dim=1)#(B,N)

                    sag_score = torch.einsum('bmn,bhn->bhm',self.adj_mx[None,:,:],attn_weights)
                    other_loss.append(-((sag_score*attn_weights-attn_weights*attn_weights)).sum(dim=2).mean()*10)

                    Dirichlet = torch.distributions.dirichlet.Dirichlet(self.alpha)
                    p_dir = torch.softmax(scale, dim=-1)
                    p_dir = torch.clamp(p_dir, min=1e-8)
                    p_dir = p_dir / p_dir.sum(dim=-1, keepdim=True)
                    other_loss.append(-Dirichlet.log_prob(p_dir).sum())

                    if prior_for_metric is not None:
                        p_model = torch.softmax(scale, dim=-1)
                        kl = (p_model * (torch.log(p_model + 1e-8) - torch.log(prior_for_metric + 1e-8))).sum(dim=-1).mean()
                        other_loss.append(("metric/sag_prior_kl", kl.detach()))

                    if attn_weights.shape[1] > 1:
                        attn_norm = attn_weights / (attn_weights.norm(dim=-1, keepdim=True) + 1e-8)
                        sim = torch.matmul(attn_norm, attn_norm.transpose(1, 2))
                        q = sim.shape[-1]
                        off_diag = (sim.sum(dim=(1, 2)) - sim.diagonal(dim1=1, dim2=2).sum(dim=1)) / max(q * (q - 1), 1)
                        other_loss.append(("metric/sag_query_cosine", off_diag.mean()))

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


        if self.use_sandglassAttn:
            if self.selective_detail:
                base_hidden = decoded_state[:, :self.base_sag_tokens, :]
                detail_hidden = decoded_state[:, self.base_sag_tokens:, :]
                _, _, hard_idx, selected_score, detail_gamma = query_tokens

                base_out = self.baseSandglassAttn.decode(base_hidden, spatial_token, query_override=query_tokens[0])
                detail_input = gather_node_tokens(spatial_token, hard_idx)
                score_gate = torch.clamp(selected_score * selected_score.shape[-1], min=0.0, max=self.detail_gate_max)
                if self.detail_input_gate_alpha > 0:
                    input_gate = 1.0 + self.detail_input_gate_alpha * (score_gate - 1.0)
                    input_gate = torch.clamp(input_gate, min=0.0, max=self.detail_gate_max)
                    detail_input = detail_input * input_gate.unsqueeze(-1)
                detail_out_subset = self.detailSandglassAttn.decode(detail_hidden, detail_input, query_override=query_tokens[1])

                node_gate = 1.0 + self.detail_output_gate_alpha * (score_gate - 1.0)
                node_gate = torch.clamp(node_gate, min=0.0, max=self.detail_gate_max)
                detail_out_subset = detail_out_subset * (self.detail_residual_alpha * detail_gamma[:, None, None] * node_gate.unsqueeze(-1))
                detail_full = torch.zeros_like(spatial_token)
                detail_full.scatter_add_(1, hard_idx.unsqueeze(-1).expand(-1, -1, detail_out_subset.shape[-1]), detail_out_subset)
                decoded_state = base_out + detail_full
            else:
                decoded_state = self.sandglassAttn.decode(decoded_state,spatial_token,query_override=query_tokens)

        out, final_state = self._finalize_prediction(
            decoded_state=decoded_state,
            spatial_token=spatial_token,
            hidden_state=hidden_state,
            time_tokens=time_tokens,
            time_tokens_idx=time_tokens_idx,
        )

        if return_analysis and self.use_sandglassAttn and self.selective_detail:
            base_pred, _ = self._finalize_prediction(
                decoded_state=base_out,
                spatial_token=spatial_token,
                hidden_state=hidden_state,
                time_tokens=time_tokens,
                time_tokens_idx=time_tokens_idx,
            )
            analysis = {
                "base_pred": base_pred.detach(),
                "full_pred": out.detach(),
                "detail_pred": (out - base_pred).detach(),
                "detail_score": self._restore_node_order(detail_score.detach()),
                "priority": self._restore_node_order(priority.detach()),
                "base_cover": self._restore_node_order(base_cover.detach()),
                "selected_mask": self._restore_node_order(selected_mask.detach()),
                "selected_score": selected_score.detach(),
                "detail_gamma": detail_gamma.detach(),
                "memory_node_conf": self._restore_node_order(memory_node_conf.detach()) if memory_node_conf is not None else None,
                "slow_prior": self._restore_node_order(slow_prior.detach()) if slow_prior is not None else None,
                "fast_prior": self._restore_node_order(fast_prior.detach()) if fast_prior is not None else None,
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

        self.adj_mx = torch.tensor(adj_mx).cuda()
        self.dis_mx = torch.tensor(dis_mx).cuda()
        self.d_mx = self.adj_mx.sum(dim=1)
        N = self.adj_mx.shape[0]
        self.alpha = torch.tensor([1.05] * N).cuda() + torch.softmax(self.d_mx,dim=0)*5 
        self.node_order,self.node_order_rev = topological_sort(adj_mx)


# if __name__ == "__main__":
    
    # model = Phi4ST_GNN(8)

    # data = torch.rand(1,12,8)

    # print(model(x=data))

    # optimizer = torch.optim.Adam(params=filter(lambda x: x.requires_grad ,model.parameters()),lr=1e-3)

    # model.save('test.pth')

    # model.load('test.pth')
