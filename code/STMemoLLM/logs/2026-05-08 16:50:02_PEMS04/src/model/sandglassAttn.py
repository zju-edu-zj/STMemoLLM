import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from model.position import PositionalEncoding

class SAG(nn.Module):
    def __init__(self, sag_dim, sag_tokens, emb_dim, sample_len, features, dropout):
        super().__init__()

        self.sag_tokens = sag_tokens
        self.num_heads = 4
        self.sag_dim = sag_dim

        self.hyper_nodes = nn.Parameter(torch.randn(1,sag_tokens,sag_dim))
        #self.pe = nn.Identity()
        self.pe = PositionalEncoding(num_hiddens=sag_dim,dropout=dropout,max_len=1024)

        self.emc_mha = nn.MultiheadAttention(embed_dim=sag_dim,num_heads=self.num_heads,batch_first=True, dropout=dropout)
        self.dec_mha = nn.MultiheadAttention(embed_dim=sag_dim,num_heads=self.num_heads,batch_first=True, dropout=dropout,vdim=emb_dim)

        self.enc_fc = nn.Linear(in_features=sag_dim,out_features=emb_dim)
        self.dec_fc = nn.Linear(in_features=sag_dim,out_features=emb_dim)

        self.x_fc = nn.Linear(in_features=emb_dim,out_features=sag_dim)


        self.en_ln = nn.LayerNorm(emb_dim)
        self.de_ln = nn.LayerNorm(emb_dim)
        

    def encode(self,x,query_override=None,attn_bias=None):
        #x(B,N,D)
        B,N,H = x.shape

        kv = self.x_fc(x)

        if query_override is None:
            q = self.pe(self.hyper_nodes).repeat(B,1,1)
        else:
            if query_override.dim() != 3:
                raise ValueError(f"query_override must be 3D (B,N',H); got {tuple(query_override.shape)}")
            if query_override.shape[0] != B or query_override.shape[1] != self.sag_tokens or query_override.shape[2] != self.sag_dim:
                raise ValueError(
                    f"query_override shape mismatch: expected ({B},{self.sag_tokens},{self.sag_dim}), got {tuple(query_override.shape)}"
                )
            q = self.pe(query_override)

        attn_mask = None
        if attn_bias is not None:
            if attn_bias.dim() != 3:
                raise ValueError(f"attn_bias must be 3D (B,N',N); got shape={tuple(attn_bias.shape)}")
            if attn_bias.shape[0] != B or attn_bias.shape[1] != self.sag_tokens or attn_bias.shape[2] != N:
                raise ValueError(
                    f"attn_bias shape mismatch: expected (B,{self.sag_tokens},{N}), got {tuple(attn_bias.shape)}"
                )
            attn_mask = attn_bias.repeat_interleave(self.num_heads, dim=0)

        out,attn_weights = self.emc_mha(
            query=q,
            key=self.pe(kv),
            value=kv,
            attn_mask=attn_mask,
        ) #B,N',D

        out = self.enc_fc(out)

        out = self.en_ln(out)

        return out,attn_weights,q

    def decode(self,hidden_state,x,query_override=None):
        #hidden_state(B,N',D)
        B,_,_ = hidden_state.shape

        q = self.pe(self.x_fc(x))
        if query_override is None:
            k = self.pe(self.hyper_nodes).repeat(B,1,1)
        else:
            if query_override.dim() != 3:
                raise ValueError(f"query_override must be 3D (B,N',H); got {tuple(query_override.shape)}")
            if query_override.shape[0] != B or query_override.shape[2] != self.sag_dim:
                raise ValueError(f"query_override batch/hidden mismatch: got {tuple(query_override.shape)}")
            k = self.pe(query_override)
        v = hidden_state

        out,_ = self.dec_mha(query=q,key=k,value=v) #B,N,H

        out = self.dec_fc(out)

        out = self.de_ln(out)

        return out
