import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ParametricMemory(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        model_dim: int,
        mem_num: int = 128,
        mem_dim: int = 64,
        use_gate: bool = True,
        init_scale: float = 0.02,
    ) -> None:
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.model_dim = int(model_dim)
        self.mem_num = int(mem_num)
        self.mem_dim = int(mem_dim)
        self.use_gate = bool(use_gate)

        self.memory = nn.Parameter(torch.randn(self.mem_num, self.mem_dim) * init_scale)
        self.Wq = nn.Linear(self.model_dim, self.mem_dim, bias=False)
        self.We1 = nn.Parameter(torch.randn(self.num_nodes, self.mem_num) * init_scale)
        self.We2 = nn.Parameter(torch.randn(self.num_nodes, self.mem_num) * init_scale)
        self.proj = nn.Linear(self.mem_dim, self.model_dim, bias=False)

        if self.use_gate:
            self.gate = nn.Sequential(
                nn.Linear(self.model_dim * 2, self.model_dim),
                nn.Sigmoid(),
            )
        else:
            self.gate = None

    def supports(self, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
        E1 = self.We1 @ self.memory
        E2 = self.We2 @ self.memory

        S12 = F.relu(E1 @ E2.t())
        S21 = F.relu(E2 @ E1.t())

        g1 = torch.clamp(F.softmax(S12, dim=-1), min=eps)
        g2 = torch.clamp(F.softmax(S21, dim=-1), min=eps)
        return g1, g2

    def node_prior(self, eps: float = 1e-8) -> torch.Tensor:
        g1, g2 = self.supports(eps=eps)
        p = 0.5 * (g1.sum(dim=0) + g2.sum(dim=0))
        p = torch.clamp(p, min=eps)
        return p / p.sum()

    def attend(
        self,
        z: torch.Tensor,
        temperature: float = 0.2,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qm = self.Wq(z)
        query = F.normalize(qm, dim=-1)
        memory = F.normalize(self.memory, dim=-1)
        logits = torch.matmul(query, memory.t()) / max(float(temperature), 1e-6)
        attn = F.softmax(logits, dim=-1)
        v = torch.matmul(attn, self.memory)
        return qm, attn, v

    def inject(self, z: torch.Tensor, v: torch.Tensor, return_gate: bool = False):
        vh = self.proj(v)
        if self.gate is None:
            out = z + vh
            if return_gate:
                return out, z.new_ones(())
            return out
        g = self.gate(torch.cat([z, vh], dim=-1))
        out = z + g * vh
        if return_gate:
            return out, g.mean()
        return out

    def info_nce_loss(
        self,
        qm: torch.Tensor,
        attn: torch.Tensor,
        temperature: float = 0.1,
    ) -> torch.Tensor:
        query = F.normalize(qm, dim=-1)
        memory = F.normalize(self.memory, dim=-1)
        logits = torch.matmul(query, memory.t()) / max(float(temperature), 1e-6)
        target = attn.detach().argmax(dim=-1)
        return F.cross_entropy(logits.reshape(-1, self.mem_num), target.reshape(-1))

    def balance_loss(self, attn: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        usage = attn.mean(dim=(0, 1))
        usage = usage / usage.sum().clamp_min(eps)
        return (usage * torch.log(usage * self.mem_num + eps)).sum()

    def aux_losses(
        self,
        qm: torch.Tensor,
        attn: torch.Tensor,
        margin: float = 1.0,
        detach_posneg: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mem_num < 2:
            pos = torch.matmul(attn, self.memory)
            if detach_posneg:
                pos = pos.detach()
            zero = qm.new_zeros(())
            return zero, F.mse_loss(qm, pos)

        top2 = torch.topk(attn, k=2, dim=-1).indices
        mem_sel = self.memory[top2]
        pos = mem_sel[:, :, 0, :]
        neg = mem_sel[:, :, 1, :]
        if detach_posneg:
            pos = pos.detach()
            neg = neg.detach()

        L_cmp = F.mse_loss(qm, pos)
        d_pos = torch.linalg.norm(qm - pos, dim=-1)
        d_neg = torch.linalg.norm(qm - neg, dim=-1)
        L_sep = F.relu(d_pos - d_neg + margin).mean()
        return L_sep, L_cmp
