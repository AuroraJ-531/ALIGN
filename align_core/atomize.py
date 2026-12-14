from __future__ import annotations

import re
from dataclasses import asdict, dataclass


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[^\s]", re.UNICODE)
CONDITION_RE = re.compile(r"\b(if|when|whenever|unless|given|provided that|in case)\b", re.I)
EXCEPTION_RE = re.compile(r"\b(otherwise|except|exception|unless|but if|special case)\b", re.I)
NEGATION_RE = re.compile(r"\b(no|not|never|without|neither|nor|cannot|can't|mustn't|non[- ]?)\b", re.I)
QUANTITY_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"at least|at most|exactly|more than|less than|fewer than|all|every|any|each)\b",
    re.I,
)
BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
ABBREVIATIONS = {"e.g.", "i.e.", "etc.", "vs.", "mr.", "ms.", "dr."}


@dataclass(frozen=True)
class RequirementAtom:
    atom_id: int
    text: str
    raw_text: str
    char_start: int
    char_end: int
    order: int
    token_length: int
    has_condition: bool
    has_exception: bool
    has_negation: bool
    has_quantity: bool
    truncated: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _paragraph_ranges(text: str) -> list[tuple[int, int]]:
    lines = list(re.finditer(r"[^\n]*(?:\n|$)", text))
    ranges: list[tuple[int, int]] = []
    start: int | None = None
    end: int | None = None
    for match in lines:
        raw = match.group(0)
        content = raw[:-1] if raw.endswith("\n") else raw
        stripped = content.strip()
        if not stripped:
            if start is not None and end is not None:
                ranges.append((start, end))
            start = end = None
            continue
        line_start = match.start()
        line_end = match.start() + len(content)
        is_bullet = bool(BULLET_RE.match(content))
        if is_bullet and start is not None and end is not None:
            ranges.append((start, end))
            start = end = None
        if start is None:
            start = line_start
        end = line_end
    if start is not None and end is not None:
        ranges.append((start, end))
    return ranges


def _sentence_ranges(text: str, start: int, end: int) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    current = start
    index = start
    while index < end:
        char = text[index]
        boundary = char in ";!?。；！？"
        if char == ".":
            prefix = text[max(start, index - 5) : index + 1].lower()
            decimal = index > start and index + 1 < end and text[index - 1].isdigit() and text[index + 1].isdigit()
            abbreviation = any(prefix.endswith(item) for item in ABBREVIATIONS)
            boundary = not decimal and not abbreviation
        if boundary and (index + 1 == end or text[index + 1].isspace()):
            ranges.append((current, index + 1))
            current = index + 1
        index += 1
    if current < end:
        ranges.append((current, end))
    return ranges


def split_requirement(text: str) -> list[RequirementAtom]:
    atoms: list[RequirementAtom] = []
    for paragraph_start, paragraph_end in _paragraph_ranges(text):
        for raw_start, raw_end in _sentence_ranges(text, paragraph_start, paragraph_end):
            raw = text[raw_start:raw_end]
            left = len(raw) - len(raw.lstrip())
            cleaned_start = raw_start + left
            bullet = BULLET_RE.match(text[cleaned_start:raw_end])
            if bullet:
                cleaned_start += bullet.end()
            while cleaned_start < raw_end and text[cleaned_start].isspace():
                cleaned_start += 1
            cleaned_end = raw_end
            while cleaned_end > cleaned_start and text[cleaned_end - 1].isspace():
                cleaned_end -= 1
            atom_text = re.sub(r"\s+", " ", text[cleaned_start:cleaned_end]).strip()
            if not atom_text:
                continue
            atoms.append(
                RequirementAtom(
                    atom_id=len(atoms),
                    text=atom_text,
                    raw_text=text[cleaned_start:cleaned_end],
                    char_start=cleaned_start,
                    char_end=cleaned_end,
                    order=len(atoms),
                    token_length=len(TOKEN_RE.findall(atom_text)),
                    has_condition=bool(CONDITION_RE.search(atom_text)),
                    has_exception=bool(EXCEPTION_RE.search(atom_text)),
                    has_negation=bool(NEGATION_RE.search(atom_text)),
                    has_quantity=bool(QUANTITY_RE.search(atom_text)),
                )
            )
    if not atoms and text.strip():
        start = len(text) - len(text.lstrip())
        end = len(text.rstrip())
        atom_text = re.sub(r"\s+", " ", text[start:end]).strip()
        atoms.append(
            RequirementAtom(
                atom_id=0,
                text=atom_text,
                raw_text=text[start:end],
                char_start=start,
                char_end=end,
                order=0,
                token_length=len(TOKEN_RE.findall(atom_text)),
                has_condition=bool(CONDITION_RE.search(atom_text)),
                has_exception=bool(EXCEPTION_RE.search(atom_text)),
                has_negation=bool(NEGATION_RE.search(atom_text)),
                has_quantity=bool(QUANTITY_RE.search(atom_text)),
            )
        )
    return atoms


def atom_bin(count: int) -> str:
    return "5+" if count >= 5 else str(count)


def duplicate_atom_count(atoms: list[RequirementAtom]) -> int:
    normalized = [re.sub(r"\W+", " ", atom.text.lower()).strip() for atom in atoms]
    return len(normalized) - len(set(normalized))
