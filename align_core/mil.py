"""P5 hierarchical, interpretable Edge-MIL aggregation."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def program_bce_loss(program_logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if program_logit.shape != target.shape:
        raise ValueError("Program target/logit shape mismatch")
    if not torch.all((target == 0) | (target == 1)):
        raise ValueError("Program target must be 0=CONFORM or 1=VIOLATE")
    return F.binary_cross_entropy_with_logits(program_logit, target.float())


def _smooth_max(values: torch.Tensor, temperature: float) -> torch.Tensor:
    if values.numel() == 0:
        return values.new_zeros(())
    scaled = values / temperature
    return temperature * (torch.logsumexp(scaled, dim=0) - math.log(values.numel()))


class HierarchicalEdgeMIL(nn.Module):
    """Edge -> atom -> requirement -> program risk with contribution traces."""

    def __init__(self, hidden_dim: int = 256, atom_temperature: float = 1.0,
                 program_temperature: float = 0.5, dropout: float = 0.1, edge_pool: str = "logmeanexp"):
        super().__init__()
        if atom_temperature <= 0 or program_temperature <= 0:
            raise ValueError("MIL temperatures must be positive")
        if edge_pool not in {"logmeanexp", "max"}:
            raise ValueError("Invalid edge pooling strategy")
        self.edge_pool = edge_pool
        self.atom_temperature = atom_temperature
        self.program_temperature = program_temperature
        self.edge_representation = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(hidden_dim)
        )
        self.edge_violation = nn.Linear(hidden_dim, 1)
        self.edge_attention = nn.Linear(hidden_dim, 1)
        self.atom_fusion = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.atom_violation = nn.Linear(hidden_dim, 1)
        self.atom_attention = nn.Linear(hidden_dim, 1)
        self.requirement_attention = nn.Linear(hidden_dim, 1)
        self.program_context = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )
        self.edge_peak_scale = nn.Parameter(torch.tensor(0.0))
        self.atom_peak_scale = nn.Parameter(torch.tensor(0.0))
        self.requirement_peak_scale = nn.Parameter(torch.tensor(0.0))
        self.evidence_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, atom_x: torch.Tensor, code_x: torch.Tensor, candidate_index: torch.Tensor,
                requirement_index: torch.Tensor | None = None,
                edge_delta: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if atom_x.ndim != 2 or code_x.ndim != 2 or atom_x.shape[1] != code_x.shape[1]:
            raise ValueError("Atom/code embeddings must have compatible [N, D] shapes")
        if len(atom_x) == 0 or len(code_x) == 0:
            raise ValueError("At least one atom and code node are required")
        if candidate_index.shape[0] != 2 or candidate_index.dtype != torch.long:
            raise ValueError("candidate_index must be long [2, E]")
        source, destination = candidate_index
        if source.numel() and (source.min() < 0 or source.max() >= len(atom_x)
                              or destination.min() < 0 or destination.max() >= len(code_x)):
            raise ValueError("Candidate edge index out of bounds")
        if requirement_index is None:
            requirement_index = torch.zeros(len(atom_x), dtype=torch.long, device=atom_x.device)
        if requirement_index.shape != (len(atom_x),) or requirement_index.min() < 0:
            raise ValueError("requirement_index must be nonnegative and align with atoms")

        if source.numel():
            edge_input = torch.cat((atom_x[source], code_x[destination],
                                    torch.abs(atom_x[source] - code_x[destination]),
                                    atom_x[source] * code_x[destination]), dim=-1)
            edge_repr = self.edge_representation(edge_input)
            if edge_delta is not None:
                edge_repr = edge_repr + edge_delta
            edge_logits = self.edge_violation(edge_repr).squeeze(-1)
        else:
            edge_repr = atom_x.new_empty((0, atom_x.shape[1]))
            edge_logits = atom_x.new_empty((0,))

        atom_repr = atom_x.clone()
        atom_logits = atom_x.new_zeros((len(atom_x),))
        atom_has_evidence = torch.zeros(len(atom_x), dtype=torch.bool, device=atom_x.device)
        edge_given_atom = torch.zeros_like(edge_logits)
        for atom_id in range(len(atom_x)):
            indices = torch.where(source == atom_id)[0]
            if not indices.numel():
                continue
            weights = torch.softmax(self.edge_attention(edge_repr[indices]).squeeze(-1), dim=0)
            evidence = (weights.unsqueeze(-1) * edge_repr[indices]).sum(0)
            fused = self.atom_fusion(torch.cat((atom_x[atom_id], evidence), dim=-1))
            atom_repr[atom_id] = fused
            atom_logits[atom_id] = (self.atom_violation(fused).squeeze(-1)
                                    + F.softplus(self.edge_peak_scale)
                                    * (edge_logits[indices].max() if self.edge_pool == "max"
                                       else _smooth_max(edge_logits[indices], self.atom_temperature)))
            atom_has_evidence[atom_id] = True
            edge_given_atom[indices] = weights

        requirement_count = int(requirement_index.max().item()) + 1
        requirement_repr = atom_x.new_zeros((requirement_count, atom_x.shape[1]))
        requirement_logits = atom_x.new_zeros((requirement_count,))
        requirement_has_evidence = torch.zeros(requirement_count, dtype=torch.bool, device=atom_x.device)
        atom_given_requirement = atom_x.new_zeros((len(atom_x),))
        for req_id in range(requirement_count):
            atom_ids = torch.where(requirement_index == req_id)[0]
            all_weights = torch.softmax(self.atom_attention(atom_repr[atom_ids]).squeeze(-1), dim=0)
            requirement_repr[req_id] = (all_weights.unsqueeze(-1) * atom_repr[atom_ids]).sum(0)
            evidence_ids = atom_ids[atom_has_evidence[atom_ids]]
            if not evidence_ids.numel():
                continue
            risk_weights = torch.softmax(self.atom_attention(atom_repr[evidence_ids]).squeeze(-1), dim=0)
            weighted_risk = (risk_weights * atom_logits[evidence_ids]).sum()
            requirement_logits[req_id] = (weighted_risk + F.softplus(self.atom_peak_scale)
                                          * _smooth_max(atom_logits[evidence_ids], self.program_temperature))
            atom_given_requirement[evidence_ids] = risk_weights
            requirement_has_evidence[req_id] = True

        if requirement_has_evidence.any():
            req_ids = torch.where(requirement_has_evidence)[0]
            req_weights = torch.softmax(self.requirement_attention(requirement_repr[req_ids]).squeeze(-1), dim=0)
            program_evidence_logit = ((req_weights * requirement_logits[req_ids]).sum()
                                      + F.softplus(self.requirement_peak_scale)
                                      * _smooth_max(requirement_logits[req_ids], self.program_temperature))
            requirement_contribution = requirement_logits.new_zeros(requirement_count)
            requirement_contribution[req_ids] = req_weights
        else:
            program_evidence_logit = atom_x.new_zeros(())
            requirement_contribution = requirement_logits.new_zeros(requirement_count)

        atom_contribution = atom_given_requirement * requirement_contribution[requirement_index]
        edge_contribution = edge_given_atom * atom_contribution[source] if source.numel() else edge_logits
        context = torch.cat((atom_x.mean(0), code_x.mean(0)), dim=0)
        context_logit = self.program_context(context).reshape(())
        program_logit = context_logit + F.softplus(self.evidence_scale) * program_evidence_logit
        return {
            "edge_violation_logits": edge_logits,
            "edge_violation_risk": torch.sigmoid(edge_logits),
            "atom_risk_representations": atom_repr,
            "atom_violation_logits": atom_logits,
            "atom_has_candidate_evidence": atom_has_evidence,
            "requirement_risk_representations": requirement_repr,
            "requirement_violation_logits": requirement_logits,
            "requirement_has_candidate_evidence": requirement_has_evidence,
            "program_evidence_logit": program_evidence_logit,
            "program_logit": program_logit.reshape(1),
            "program_probability_violate": torch.sigmoid(program_logit).reshape(1),
            "edge_evidence_contribution": edge_contribution,
            "atom_evidence_contribution": atom_contribution,
            "requirement_evidence_contribution": requirement_contribution,
        }
