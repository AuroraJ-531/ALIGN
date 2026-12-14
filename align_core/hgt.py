"""P4 typed, relation-conditioned Heterogeneous Graph Transformer."""

from __future__ import annotations

import math

import torch
from torch import nn


NODE_TYPES = ("requirement_atom", "code_statement")
RELATIONS = {
    "AST_PARENT": ("code_statement", "code_statement"),
    "AST_CHILD": ("code_statement", "code_statement"),
    "DEF_USE": ("code_statement", "code_statement"),
    "DEF_USE_REVERSE": ("code_statement", "code_statement"),
    "CFG": ("code_statement", "code_statement"),
    "CANDIDATE": ("requirement_atom", "code_statement"),
    "CANDIDATE_REVERSE": ("code_statement", "requirement_atom"),
}


def _edge_softmax(scores: torch.Tensor, destination: torch.Tensor) -> torch.Tensor:
    # Destination-wise softmax, vectorized over both edges and attention heads.
    destinations=int(destination.max())+1
    index=destination[:,None].expand_as(scores)
    max_by_dst=scores.new_full((destinations,scores.shape[1]),float('-inf'))
    max_by_dst.scatter_reduce_(0,index,scores.detach(),reduce='amax',include_self=True)
    numerator=(scores-max_by_dst[destination]).exp()
    denominator=scores.new_zeros(max_by_dst.shape).scatter_add_(0,index,numerator)
    return numerator/denominator[destination]



class HGTLayer(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, q0_dim: int, dropout: float):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.query = nn.ModuleDict({kind: nn.Linear(hidden_dim, hidden_dim) for kind in NODE_TYPES})
        self.key = nn.ModuleDict({kind: nn.Linear(hidden_dim, hidden_dim) for kind in NODE_TYPES})
        self.value = nn.ModuleDict({kind: nn.Linear(hidden_dim, hidden_dim) for kind in NODE_TYPES})
        self.relation_key = nn.ModuleDict({name: nn.Linear(hidden_dim, hidden_dim, bias=False)
                                           for name in RELATIONS})
        self.relation_value = nn.ModuleDict({name: nn.Linear(hidden_dim, hidden_dim, bias=False)
                                             for name in RELATIONS})
        self.relation_prior = nn.ParameterDict({name: nn.Parameter(torch.zeros(heads)) for name in RELATIONS})
        self.output = nn.ModuleDict({kind: nn.Linear(hidden_dim, hidden_dim) for kind in NODE_TYPES})
        self.norm = nn.ModuleDict({kind: nn.LayerNorm(hidden_dim) for kind in NODE_TYPES})
        self.dropout = nn.Dropout(dropout)
        self.q0_dim = q0_dim
        if q0_dim:
            self.q0_key = nn.Linear(q0_dim, hidden_dim, bias=False)
            self.q0_value = nn.Linear(q0_dim, hidden_dim, bias=False)
            self.q0_gate = nn.Linear(q0_dim, heads)

    def forward(self, node_x: dict[str, torch.Tensor], edge_index: dict[str, torch.Tensor],
                q0_features: torch.Tensor, q0_evaluated: torch.Tensor) -> dict[str, torch.Tensor]:
        aggregated = {kind: torch.zeros_like(node_x[kind]) for kind in NODE_TYPES}
        for relation, index in edge_index.items():
            if relation not in RELATIONS:
                raise ValueError(f"Unknown relation: {relation}")
            if index.ndim != 2 or index.shape[0] != 2 or index.dtype != torch.long:
                raise ValueError(f"{relation} edges must be long [2, E]")
            if index.shape[1] == 0:
                continue
            src_type, dst_type = RELATIONS[relation]
            source, destination = index
            if source.min() < 0 or source.max() >= len(node_x[src_type]):
                raise ValueError(f"{relation} source index out of bounds")
            if destination.min() < 0 or destination.max() >= len(node_x[dst_type]):
                raise ValueError(f"{relation} destination index out of bounds")
            query = self.query[dst_type](node_x[dst_type][destination]).view(-1, self.heads, self.head_dim)
            key = self.relation_key[relation](self.key[src_type](node_x[src_type][source])).view(
                -1, self.heads, self.head_dim)
            value = self.relation_value[relation](self.value[src_type](node_x[src_type][source])).view(
                -1, self.heads, self.head_dim)
            if self.q0_dim and relation in {"CANDIDATE", "CANDIDATE_REVERSE"}:
                if len(q0_features) != index.shape[1] or len(q0_evaluated) != index.shape[1]:
                    raise ValueError("Q0 features must align with candidate edges")
                evaluated = q0_evaluated.to(value.dtype).view(-1, 1, 1)
                key = key + evaluated * self.q0_key(q0_features).view(-1, self.heads, self.head_dim)
                q0_value = self.q0_value(q0_features).view(-1, self.heads, self.head_dim)
                gate = torch.sigmoid(self.q0_gate(q0_features)).unsqueeze(-1) * evaluated
                value = value + gate * q0_value
            score = (query * key).sum(-1) / math.sqrt(self.head_dim) + self.relation_prior[relation]
            attention = _edge_softmax(score, destination)
            message = (attention.unsqueeze(-1) * value).reshape(-1, self.hidden_dim)
            aggregated[dst_type].index_add_(0, destination, message)
        return {
            kind: self.norm[kind](node_x[kind] + self.dropout(self.output[kind](aggregated[kind])))
            for kind in NODE_TYPES
        }


class RelationConditionedHGT(nn.Module):
    def __init__(self, hidden_dim: int = 256, heads: int = 4, layers: int = 2,
                 q0_dim: int = 0, dropout: float = 0.1):
        super().__init__()
        if layers < 1:
            raise ValueError("HGT requires at least one layer")
        self.layers = nn.ModuleList([
            HGTLayer(hidden_dim, heads, q0_dim, dropout) for _ in range(layers)
        ])
        self.q0_dim = q0_dim

    def forward(self, atom_x: torch.Tensor, code_x: torch.Tensor,
                ast_parent: torch.Tensor, candidate_index: torch.Tensor,
                q0_features: torch.Tensor, q0_evaluated: torch.Tensor,
                def_use: torch.Tensor, cfg: torch.Tensor) -> dict[str, torch.Tensor]:
        if q0_features.shape != (candidate_index.shape[1], self.q0_dim):
            raise ValueError("Q0 tensor shape does not match mode/candidates")
        if q0_evaluated.shape != (candidate_index.shape[1],):
            raise ValueError("Q0 evaluated mask shape mismatch")
        edges = {
            "AST_PARENT": ast_parent,
            "AST_CHILD": ast_parent.flip(0),
            "DEF_USE": def_use,
            "DEF_USE_REVERSE": def_use.flip(0),
            "CFG": cfg,
            "CANDIDATE": candidate_index,
            "CANDIDATE_REVERSE": candidate_index.flip(0),
        }
        nodes = {"requirement_atom": atom_x, "code_statement": code_x}
        for layer in self.layers:
            nodes = layer(nodes, edges, q0_features, q0_evaluated)
        return nodes
