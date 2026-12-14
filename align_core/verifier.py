"""Static verifier for a narrow, auditable stdin/stdout threshold contract."""

import ast
import operator
import re
from dataclasses import dataclass

COMPARATORS={ast.GtE:operator.ge,ast.Gt:operator.gt,ast.LtE:operator.le,ast.Lt:operator.lt}
PHRASES={'greater than or equal to':operator.ge,'greater than':operator.gt,
         'less than or equal to':operator.le,'less than':operator.lt}
CONTRACT=re.compile(
    r'Read one integer (\w+)\. If \1 is (greater than or equal to|greater than|less than or equal to|less than)'
    r' (-?\d{1,9}), print "([A-Za-z0-9_-]+)"; otherwise print "([A-Za-z0-9_-]+)"\.')

@dataclass(frozen=True)
class Evidence:
    status: str='UNKNOWN'
    evidence_valid: bool=False
    evidence_type: str='NONE'
    witness_reference: dict | None=None
    code_location: tuple[int,int] | None=None
    confidence: float=0.

def literal(node):
    if isinstance(node,ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
        if isinstance(node.operand,ast.Constant) and type(node.operand.value) is int:
            return -node.operand.value
    return None

def match_print(body):
    if len(body)!=1 or not isinstance(body[0],ast.Expr):
        return None
    value=body[0].value
    if (isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='print'
        and len(value.args)==1 and not value.keywords and isinstance(value.args[0],ast.Constant)
        and type(value.args[0].value) is str):
        return value.args[0].value

def integer_input(node):
    if not isinstance(node,ast.Assign) or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):
        return None
    value=node.value
    if not isinstance(value,ast.Call) or ast.dump(value)!=ast.dump(ast.parse('int(input())',mode='eval').body):
        return None
    return node.targets[0].id

def verify_graph(candidate,graph):
    # Full-program proof is allowed only for this complete two-statement grammar.
    req=' '.join(candidate.requirement.split())
    contract=CONTRACT.fullmatch(req)
    if not contract:
        return {}
    try:
        body=ast.parse(candidate.code).body
    except SyntaxError:
        return {}
    if len(body)!=2 or not isinstance(body[1],ast.If):
        return {}
    variable=integer_input(body[0])
    branch=body[1]
    test=branch.test
    if (variable is None or not isinstance(test,ast.Compare) or len(test.ops)!=1
        or type(test.ops[0]) not in COMPARATORS or not isinstance(test.left,ast.Name)
        or test.left.id!=variable):
        return {}
    boundary=literal(test.comparators[0])
    yes,no=match_print(branch.body),match_print(branch.orelse)
    if boundary is None or yes is None or no is None:
        return {}
    _,phrase,threshold,out_yes,out_no=contract.groups()
    threshold=int(threshold)
    # Both predicates are constant in the intervals delimited by these points.
    points=sorted({t+d for t in (threshold,boundary) for d in (-1,0,1)})
    witness=None
    for x in points:
        want=out_yes if PHRASES[phrase](x,threshold) else out_no
        actual=yes if COMPARATORS[type(test.ops[0])](x,boundary) else no
        if want!=actual:
            witness=dict(stdin=f'{x}\n',expected_stdout=want+'\n',derived_stdout=actual+'\n',
                         replay_status='STATIC_ONLY')
            break
    ev=Evidence('VIOLATE' if witness else 'SAT',True,'STATIC_THRESHOLD_PROOF',
                witness,(branch.lineno,branch.end_lineno),1.)
    eligible=[(edge['span'],graph['spans'][edge['span']]) for edge in graph['edges']
              if req.endswith(' '.join(graph['atoms'][edge['atom']].raw_text.split()))
              and graph['spans'][edge['span']].start_line==branch.lineno]
    if not eligible:
        return {}
    j=eligible[0][0]
    return {(edge['atom'],j):ev for edge in graph['edges'] if edge['span']==j
            and 'print' in graph['atoms'][edge['atom']].raw_text}
