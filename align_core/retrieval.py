from __future__ import annotations

import collections
import math
import re
from dataclasses import dataclass


TERM_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?", re.UNICODE)
COMMON = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "be", "as", "by", "from", "it", "this", "that", "each",
    "self", "args", "kwargs", "result", "value", "values", "item", "items",
    "i", "j", "x", "y", "n", "m", "str", "int", "float", "list", "dict",
    "set", "tuple", "range", "true", "false", "none",
}

OPERATION_TERMS = {
    "output": {"print", "return", "yield", "write", "stdout"},
    "order": {"sort", "sorted", "reverse", "reversed", "compare", "<", ">"},
    "minimum": {"min", "minimum", "smallest", "<="},
    "maximum": {"max", "maximum", "largest", ">="},
    "count": {"count", "len", "sum", "number", "frequency"},
    "integer": {"int", "integer", "floor", "ceil", "round", "+", "-"},
    "boolean": {"bool", "boolean", "true", "false", "not", "and", "or"},
    "character": {"char", "character", "string", "str", "join", "split", "slice"},
    "equal": {"equal", "same", "==", "!=", "compare"},
    "add": {"add", "plus", "sum", "+", "increment"},
    "subtract": {"subtract", "minus", "difference", "-", "decrement"},
    "multiply": {"multiply", "product", "times", "*"},
    "divide": {"divide", "quotient", "/", "//", "%", "modulo"},
    "membership": {"contains", "include", "member", "in", "find", "index"},
}

AST_OPERATIONS = {
    "Return": {"output", "return"},
    "Yield": {"output", "yield"},
    "Compare": {"order", "equal", "compare", "minimum", "maximum"},
    "BoolOp": {"boolean", "and", "or"},
    "If": {"boolean", "condition", "compare"},
    "IfExp": {"boolean", "condition", "compare"},
    "BinOp": {"add", "subtract", "multiply", "divide", "integer"},
    "AugAssign": {"add", "subtract", "multiply", "divide", "integer"},
    "Subscript": {"character", "membership", "slice", "index"},
    "For": {"membership", "iteration", "count"},
    "While": {"iteration", "condition"},
}


@dataclass(frozen=True)
class Edge:
    atom_id: int
    span_id: int
    score: float
    provenance: str
    lexical_score: float
    dense_score: float | None = None
    shared_symbols: tuple[str, ...] = ()
    shared_operations: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "atom_id": self.atom_id,
            "span_id": self.span_id,
            "score": self.score,
            "provenance": self.provenance,
            "lexical_score": self.lexical_score,
            "dense_score": self.dense_score,
            "shared_symbols": list(self.shared_symbols),
            "shared_operations": list(self.shared_operations),
        }


def terms(text: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [token.lower() for token in TERM_RE.findall(text)]


def bm25_scores(query: str, spans) -> list[float]:
    documents = [collections.Counter(terms(span.text)) for span in spans]
    if not documents:
        return []
    lengths = [sum(document.values()) for document in documents]
    average_length = sum(lengths) / len(lengths) if lengths else 1.0
    document_frequency = collections.Counter(term for document in documents for term in document)
    scores = []
    for document, length in zip(documents, lengths):
        score = 0.0
        for term in terms(query):
            frequency = document[term]
            if not frequency:
                continue
            inverse = math.log(1.0 + (len(documents) - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            denominator = frequency + 1.5 * (0.25 + 0.75 * length / max(average_length, 1.0))
            score += inverse * frequency * 2.5 / denominator
        scores.append(score)
    return scores


def _symbols(span) -> set[str]:
    return {
        token.lower()
        for token in (*span.definitions, *span.uses, *span.calls)
        if token.lower() not in COMMON and len(token) > 1
    }


def _query_operations(text: str) -> set[str]:
    tokens = set(terms(text))
    found = set()
    for operation, cues in OPERATION_TERMS.items():
        if tokens & {cue for cue in cues if cue.isidentifier()} or any(cue in text for cue in cues if not cue.isidentifier()):
            found.add(operation)
    return found


def _span_operations(span) -> set[str]:
    tokens = set(terms(span.text)) | {token.lower() for token in span.calls}
    found = set(AST_OPERATIONS.get(span.statement_type, set()))
    for operation, cues in OPERATION_TERMS.items():
        if tokens & {cue for cue in cues if cue.isidentifier()} or any(cue in span.text for cue in cues if not cue.isidentifier()):
            found.add(operation)
    return found


def r0_edges(atom, spans, top_k: int) -> tuple[list[Edge], list[float]]:
    scores = bm25_scores(atom.text, spans)
    ranking = sorted(range(len(spans)), key=lambda index: (-scores[index], index))
    selected = [index for index in ranking if scores[index] > 0][:top_k]
    return [
        Edge(atom.atom_id, index, scores[index], "BM25_POSITIVE", scores[index])
        for index in selected
    ], scores


def r1_edges(atom, spans, top_k: int, symbol_budget: int, operation_budget: int) -> tuple[list[Edge], list[float]]:
    base, scores = r0_edges(atom, spans, top_k)
    maximum = max(scores, default=0.0)
    normalized = [score / maximum if maximum > 0 else 0.0 for score in scores]
    seed_ids = [edge.span_id for edge in base]
    query_ops = _query_operations(atom.text)
    candidates: dict[int, Edge] = {edge.span_id: Edge(
        edge.atom_id, edge.span_id, normalized[edge.span_id], edge.provenance,
        edge.lexical_score,
    ) for edge in base}

    symbol_rows = []
    for span_id, span in enumerate(spans):
        if span_id in candidates:
            continue
        best_shared: set[str] = set()
        for seed in seed_ids:
            best_shared = max(best_shared, _symbols(span) & _symbols(spans[seed]), key=len)
        if best_shared:
            symbol_rows.append((-len(best_shared), span_id, tuple(sorted(best_shared))))
    for _, span_id, shared in sorted(symbol_rows)[:symbol_budget]:
        candidates[span_id] = Edge(
            atom.atom_id, span_id, normalized[span_id] + 0.35 + min(len(shared), 3) * 0.05,
            "AST_SYMBOL_EXPANSION", scores[span_id], shared_symbols=shared,
        )

    operation_rows = []
    for span_id, span in enumerate(spans):
        shared = query_ops & _span_operations(span)
        if shared:
            operation_rows.append((-len(shared), span_id, tuple(sorted(shared))))
    for _, span_id, shared in sorted(operation_rows)[:operation_budget]:
        prior = candidates.get(span_id)
        operation_score = normalized[span_id] + 0.45 + min(len(shared), 3) * 0.05
        if prior is None or operation_score > prior.score:
            candidates[span_id] = Edge(
                atom.atom_id, span_id, operation_score, "AST_OPERATION_EXPANSION",
                scores[span_id], shared_operations=shared,
            )
    ranked = sorted(candidates.values(), key=lambda edge: (-edge.score, edge.span_id))[:top_k]
    return ranked, scores


def with_null(edges: list[Edge], atom_id: int, null_span_id: int) -> list[Edge]:
    if edges:
        return edges
    return [Edge(atom_id, null_span_id, 0.0, "NO_EVIDENCE_NULL", 0.0)]

