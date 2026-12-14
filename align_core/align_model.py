"""Isolated ALIGN graph and cross-encoding interventions."""
from copy import deepcopy

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from data import graph
from model import Model, edge_tensor
from p2_semantic import UNCERTAIN, distribution, jobs, topk_indices
from verifier import Evidence, verify_graph


class CompactEvidence(nn.Module):
    """Mask invalid edges before projection and omit the inactive UNKNOWN channel."""
    def __init__(self, fusion):
        super().__init__()
        self.relation = fusion.relation
        # Match all unaffected initial parameters and generator states.
        with torch.random.fork_rng(devices=[]):
            self.evidence = nn.Linear(6, fusion.evidence.out_features, bias=False)
        with torch.no_grad():
            self.evidence.weight.copy_(fusion.evidence.weight[:, (0, 1, 3, 4, 5, 6)])

    def forward(self, relation, evidence, valid, weight, use_mask):
        if not use_mask:
            raise ValueError("Compact evidence requires the archival validity mask")
        delta = self.relation(relation)
        indices = valid.nonzero(as_tuple=True)[0]
        if indices.numel():
            observed = evidence[indices][:, (0, 1, 3, 4, 5, 6)]
            delta = torch.index_add(delta, 0, indices, weight * self.evidence(observed))
        return delta


def mix_prior(prior, student, rank):
    gate = rank.reshape(-1, 1).reciprocal()
    return (student + gate * prior) / (1 + gate)


class ALIGN(Model):
    def __init__(self, cfg):
        super().__init__(cfg)
        if cfg["compact_evidence"]:
            self.fusion = CompactEvidence(self.fusion)
        if cfg["cross"]:
            # Warm-start the new projection from the statement projection. All
            # backbone and LoRA weights are shared, with no additional encoder.
            self.pair_project = deepcopy(self.encoder.projections["code_statement"])

    def pair_tokens(self, candidate, graph_data):
        tokenizer = self.encoder.tokenizer
        sep = tokenizer.eos_token_id
        if sep is None:
            raise ValueError("The pinned CodeT5+ tokenizer has no </s> token")
        key = (candidate, "pair_tokens")
        if key in self._formal_tokens:
            return self._formal_tokens[key]
        spans = graph_data["spans"]
        lines = candidate.code.splitlines()
        tokenize = lambda text, budget: tokenizer(
            text, add_special_tokens=False, truncation=True, max_length=budget
        )["input_ids"]
        atoms = [tokenize(atom.raw_text, 64) for atom in graph_data["atoms"]]
        context = {}
        pairs = []
        for edge in graph_data["edges"]:
            j = edge["span"]
            if j not in context:
                span = spans[j]
                before = "\n".join(lines[max(0, span.start_line - 3):max(0, span.start_line - 1)])
                after = "\n".join(lines[span.end_line:span.end_line + 2])
                core = tokenize(span.text, 96)
                # Bound context separately so the candidate statement survives
                # truncation, even if its preceding two lines are very long.
                context[j] = tokenize(before, 15) + core + tokenize(after, 15)
            ids = atoms[edge["atom"]] + [sep] + context[j] + [sep]
            pairs.append(ids)
        self._formal_tokens[key] = pairs
        return pairs

    def encode_pairs(self, candidate, graph_data, device):
        pack = self.pair_tokens(candidate, graph_data)
        vectors = []
        for i in range(0, len(pack), 16):
            tokens = self.encoder.tokenizer.pad(
                {"input_ids": pack[i:i + 16]}, padding=True, return_tensors="pt"
            )
            ids = tokens["input_ids"].to(device)
            mask = tokens["attention_mask"].to(device)

            def pool(token_ids, token_mask):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    hidden = self.encoder.encoder(input_ids=token_ids, attention_mask=token_mask).last_hidden_state
                mask_3d = token_mask.unsqueeze(-1)
                return (hidden.float() * mask_3d).sum(1) / mask_3d.sum(1).clamp_min(1)

            states = checkpoint(pool, ids, mask, use_reentrant=False) if self.training else pool(ids, mask)
            vectors.append(states)
        return self.pair_project(torch.cat(vectors))

    def forward(self, candidate, cache=None, prior=None):
        if not (self.cfg["rank_gate"] or self.cfg["cross"]):
            return super().forward(candidate, cache, prior)

        # Same full-arm graph and readouts as the archival Model; q's prior
        # mixture and the final edge delta are the only interventions.
        device = next(self.parameters()).device
        g = self._formal_graphs.get(candidate)
        if g is None:
            g = graph(candidate, cache or {}, self.cfg["top_k"])
            self._formal_graphs[candidate] = g
        atoms, aa = self._encode_bounded(candidate, [a.raw_text for a in g["atoms"]] or [""],
                                         "requirement_atom", device)
        statements, sa = self._encode_bounded(candidate, [s.text for s in g["spans"]] or [""],
                                              "code_statement", device)
        edges = g["edges"]
        pairs = [(e["atom"], e["span"]) for e in edges]
        idx = edge_tensor(pairs, device)
        i, j = idx
        a, s = atoms[i], statements[j]
        student = self.relation_head(torch.cat((a, s, (a - s).abs(), a * s), dim=-1)).softmax(-1)
        reliability = atoms.new_tensor([edge["reliability"] for edge in edges])
        if not g.get("semantic_frozen"):
            selected = set(topk_indices(edges, self.cfg["llm_k"]))
            for n, (edge, job) in enumerate(zip(edges, jobs(candidate, g, self.semantic_version), strict=True)):
                judgment = self.semantic_cache.preferred(job) if n in selected else None
                historical = edge.get("phase6t_prior") if n in selected and judgment is None else None
                edge["semantic_prior"] = historical["probabilities"] if historical else distribution(judgment)
            g["semantic_frozen"] = True
        q0 = atoms.new_tensor([list(e.get("semantic_prior", UNCERTAIN)) + [e["reliability"] * e["score"]]
                               for e in edges]).reshape(-1, 4)
        active = q0[:, :3] if prior is None else prior.to(device)
        rank = atoms.new_tensor([e["rank"] for e in edges])
        semantic = mix_prior(active, student, rank) if self.cfg["rank_gate"] else (active + student) * .5
        q = torch.cat((semantic, q0[:, 3:]), dim=1)
        reliable = reliability > 0
        q = torch.where(reliable[:, None], q, torch.zeros_like(q))

        evidence_map = verify_graph(candidate, g)
        evidence = [evidence_map.get(pair, Evidence()) for pair in pairs]
        valid = torch.tensor([e.evidence_valid for e in evidence], dtype=torch.bool, device=device)
        ev = atoms.new_tensor([[e.status == "SAT", e.status == "VIOLATE", e.status == "UNKNOWN",
                                e.evidence_valid, e.evidence_type == "STATIC_THRESHOLD_PROOF",
                                e.witness_reference is not None, e.confidence] for e in evidence]).reshape(-1, 7)
        nodes = self.hgt(atoms, statements, edge_tensor(g["ast"], device), idx, q, reliable,
                         edge_tensor(g["def_use"], device), edge_tensor(g["cfg"], device))
        delta = self.fusion(q, ev, valid, self.cfg["evidence_weight"], True)
        if self.cfg["cross"] and edges:
            delta = delta + self.encode_pairs(candidate, g, device)
        out = self.mil(nodes["requirement_atom"], nodes["code_statement"], idx, edge_delta=delta)
        return dict(out, graph=g, q0=q0, q_prior=active, relation_probability=student, reliability=reliability,
                    evidence_valid=valid, evidence_features=ev, encoding_audit={"atom": aa, "statement": sa})

