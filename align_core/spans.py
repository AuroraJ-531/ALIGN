from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[^\s]", re.UNICODE)


@dataclass(frozen=True)
class CodeSpan:
    span_id: int
    text: str
    statement_type: str
    start_line: int
    end_line: int
    start_char: int
    end_char: int
    ast_depth: int
    token_length: int
    parser_mode: str
    enclosing_function: str
    definitions: tuple[str, ...]
    uses: tuple[str, ...]
    calls: tuple[str, ...]

    def to_dict(self) -> dict:
        row = asdict(self)
        row["definitions"] = list(self.definitions)
        row["uses"] = list(self.uses)
        row["calls"] = list(self.calls)
        return row


@dataclass(frozen=True)
class SpanExtraction:
    spans: tuple[CodeSpan, ...]
    parser_success: bool
    parser_error: str
    code_line_count: int
    nonempty_line_count: int
    cyclomatic_complexity: int
    has_function_call: bool
    has_conditional: bool
    has_loop: bool
    return_count: int
    multiple_return_paths: bool
    def_use_edges: tuple[tuple[int, int], ...]
    call_edges: tuple[tuple[int, int], ...]
    ast_parent_edges: tuple[tuple[int, int], ...]
    sequence_edges: tuple[tuple[int, int], ...]


def _line_starts(code: str) -> list[int]:
    starts = [0]
    for match in re.finditer("\n", code):
        starts.append(match.end())
    return starts


def _byte_column_to_char(line: str, byte_column: int) -> int:
    return len(line.encode("utf-8")[:byte_column].decode("utf-8", errors="ignore"))


def _offset(code: str, starts: list[int], line_no: int, byte_column: int) -> int:
    lines = code.splitlines(keepends=True)
    index = max(0, min(line_no - 1, len(lines) - 1))
    return starts[index] + _byte_column_to_char(lines[index], byte_column)


def _parents_and_depths(tree: ast.AST) -> tuple[dict[ast.AST, ast.AST], dict[ast.AST, int]]:
    parents: dict[ast.AST, ast.AST] = {}
    depths: dict[ast.AST, int] = {tree: 0}
    stack = [tree]
    while stack:
        node = stack.pop()
        for child in ast.iter_child_nodes(node):
            parents[child] = node
            depths[child] = depths[node] + 1
            stack.append(child)
    return parents, depths


def _local_nodes(statement: ast.stmt):
    stack: list[ast.AST] = [statement]
    first = True
    while stack:
        node = stack.pop()
        yield node
        children = list(ast.iter_child_nodes(node))
        for child in reversed(children):
            if not first and isinstance(child, ast.stmt):
                continue
            if first and isinstance(child, ast.stmt):
                continue
            stack.append(child)
        first = False


def _names(statement: ast.stmt) -> tuple[set[str], set[str], set[str]]:
    definitions: set[str] = set()
    uses: set[str] = set()
    calls: set[str] = set()
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        definitions.add(statement.name)
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions.update(arg.arg for arg in statement.args.args)
    for node in _local_nodes(statement):
        if isinstance(node, ast.Name):
            (definitions if isinstance(node.ctx, (ast.Store, ast.Param)) else uses).add(node.id)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calls.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                calls.add(node.func.attr)
    return definitions, uses, calls


def _enclosing_function(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> str:
    current = parents.get(node)
    while current is not None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return current.name
        current = parents.get(current)
    return "<module>"


def _nearest_statement_parent(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> ast.stmt | None:
    current = parents.get(node)
    while current is not None:
        if isinstance(current, ast.stmt):
            return current
        current = parents.get(current)
    return None


def extract_spans(code: str) -> SpanExtraction:
    lines = code.splitlines() or [code]
    nonempty = sum(bool(line.strip()) for line in lines)
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        starts = _line_starts(code)
        spans = []
        for line_index, line in enumerate(lines, 1):
            if not line.strip():
                continue
            left = len(line) - len(line.lstrip())
            start = starts[line_index - 1] + left
            end = starts[line_index - 1] + len(line.rstrip())
            text = code[start:end]
            spans.append(
                CodeSpan(
                    span_id=len(spans),
                    text=text,
                    statement_type="LineFallback",
                    start_line=line_index,
                    end_line=line_index,
                    start_char=start,
                    end_char=end,
                    ast_depth=-1,
                    token_length=len(TOKEN_RE.findall(text)),
                    parser_mode="LINE_FALLBACK",
                    enclosing_function="<unknown>",
                    definitions=(),
                    uses=(),
                    calls=(),
                )
            )
        return SpanExtraction(
            spans=tuple(spans),
            parser_success=False,
            parser_error=f"{type(error).__name__}: {error}",
            code_line_count=len(lines),
            nonempty_line_count=nonempty,
            cyclomatic_complexity=0,
            has_function_call=False,
            has_conditional=False,
            has_loop=False,
            return_count=0,
            multiple_return_paths=False,
            def_use_edges=(),
            call_edges=(),
            ast_parent_edges=(),
            sequence_edges=tuple((i, i + 1) for i in range(max(0, len(spans) - 1))),
        )

    starts = _line_starts(code)
    parents, depths = _parents_and_depths(tree)
    statements = [node for node in ast.walk(tree) if isinstance(node, ast.stmt) and hasattr(node, "lineno")]
    statements.sort(key=lambda node: (node.lineno, node.col_offset, depths[node], getattr(node, "end_lineno", node.lineno)))
    spans: list[CodeSpan] = []
    node_to_span: dict[ast.stmt, int] = {}
    for statement_index, statement in enumerate(statements):
        start = _offset(code, starts, statement.lineno, statement.col_offset)
        end_line = getattr(statement, "end_lineno", None)
        end_col = getattr(statement, "end_col_offset", None)
        if end_line is None or end_col is None:
            descendant_lines = [getattr(node, "lineno", statement.lineno) for node in ast.walk(statement)]
            end_line = max(descendant_lines or [statement.lineno])
            next_statement = statements[statement_index + 1] if statement_index + 1 < len(statements) else None
            if next_statement is not None and next_statement.lineno == statement.lineno:
                end_line = statement.lineno
                end = _offset(code, starts, next_statement.lineno, next_statement.col_offset)
                while end > start and code[end - 1] in " \t;":
                    end -= 1
            else:
                end = starts[end_line - 1] + len(lines[end_line - 1].rstrip())
        else:
            end = _offset(code, starts, end_line, end_col)
        definitions, uses, calls = _names(statement)
        text = code[start:end]
        span_id = len(spans)
        node_to_span[statement] = span_id
        spans.append(
            CodeSpan(
                span_id=span_id,
                text=text,
                statement_type=type(statement).__name__,
                start_line=statement.lineno,
                end_line=end_line,
                start_char=start,
                end_char=end,
                ast_depth=depths[statement],
                token_length=len(TOKEN_RE.findall(text)),
                parser_mode="AST_STATEMENT",
                enclosing_function=_enclosing_function(statement, parents),
                definitions=tuple(sorted(definitions)),
                uses=tuple(sorted(uses)),
                calls=tuple(sorted(calls)),
            )
        )

    def_use: set[tuple[int, int]] = set()
    for left in spans:
        if not left.definitions:
            continue
        for right in spans:
            if left.span_id != right.span_id and set(left.definitions) & set(right.uses):
                def_use.add((left.span_id, right.span_id))
    function_defs = {
        next(iter(span.definitions)): span.span_id
        for span in spans
        if span.statement_type in {"FunctionDef", "AsyncFunctionDef"} and span.definitions
    }
    call_edges = {
        (span.span_id, function_defs[name])
        for span in spans
        for name in span.calls
        if name in function_defs and function_defs[name] != span.span_id
    }
    ast_parent = set()
    for statement, child_id in node_to_span.items():
        parent = _nearest_statement_parent(statement, parents)
        if parent in node_to_span:
            ast_parent.add((node_to_span[parent], child_id))
    by_context: dict[tuple[str, int], list[CodeSpan]] = {}
    for span in spans:
        by_context.setdefault((span.enclosing_function, span.ast_depth), []).append(span)
    sequence = set()
    for values in by_context.values():
        values.sort(key=lambda span: (span.start_line, span.start_char))
        sequence.update((left.span_id, right.span_id) for left, right in zip(values, values[1:]))

    branch_nodes = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.IfExp, ast.Try, ast.comprehension)
    match_type = getattr(ast, "Match", None)
    if match_type is not None:
        branch_nodes = branch_nodes + (match_type,)
    bool_extra = sum(max(0, len(node.values) - 1) for node in ast.walk(tree) if isinstance(node, ast.BoolOp))
    complexity = 1 + sum(isinstance(node, branch_nodes) for node in ast.walk(tree)) + bool_extra
    return_count = sum(isinstance(node, ast.Return) for node in ast.walk(tree))
    return SpanExtraction(
        spans=tuple(spans),
        parser_success=True,
        parser_error="",
        code_line_count=len(lines),
        nonempty_line_count=nonempty,
        cyclomatic_complexity=complexity,
        has_function_call=any(isinstance(node, ast.Call) for node in ast.walk(tree)),
        has_conditional=any(
            isinstance(node, (ast.If, ast.IfExp)) or (match_type is not None and isinstance(node, match_type))
            for node in ast.walk(tree)
        ),
        has_loop=any(isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.comprehension)) for node in ast.walk(tree)),
        return_count=return_count,
        multiple_return_paths=return_count >= 2,
        def_use_edges=tuple(sorted(def_use)),
        call_edges=tuple(sorted(call_edges)),
        ast_parent_edges=tuple(sorted(ast_parent)),
        sequence_edges=tuple(sorted(sequence)),
    )


def span_bin(count: int) -> str:
    if count == 1:
        return "1"
    if count <= 3:
        return "2-3"
    if count <= 7:
        return "4-7"
    return "8+"
