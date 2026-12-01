"""Audit device equations for multilinearity in their dynamic unknowns and ports."""
from VeraGridEngine.Utils.Symbolic.symbolic import BinOp, Const, UnOp, Var


def expression_degree(expression, unknowns: set[int]):
    """Reject repeated factors, unknown denominators, and nonlinear functions."""
    if isinstance(expression, Var):
        present = {expression.uid} if expression.uid in unknowns else set()
        return present, len(present)
    if isinstance(expression, Const):
        return set(), 0
    if isinstance(expression, UnOp):
        return expression_degree(expression.operand, unknowns)
    if isinstance(expression, BinOp):
        left, left_degree = expression_degree(expression.left, unknowns)
        right, right_degree = expression_degree(expression.right, unknowns)
        if expression.op in ('+', '-'):
            return left|right, max(left_degree, right_degree)
        if expression.op == '*':
            if left & right:
                raise ValueError(f'Repeated unknown in product: {expression}')
            return left|right, left_degree+right_degree
        if expression.op == '/' and not right:
            return left, left_degree
        if expression.op == '**' and not left and not right:
            return set(), 0
    variables = {v.uid for v in expression.get_vars()} & unknowns
    if variables:
        raise ValueError(f'Non-polynomial unknown dependence: {expression}')
    return set(), 0


def audit_model(model):
    """Check runtime state/algebraic equations, excluding initialization formulas."""
    owners = model.get_all_blocks()
    unknowns = {v.uid for owner in owners for v in [*owner.state_vars, *owner.algebraic_vars, *owner.in_vars]}
    degrees = [expression_degree(eq, unknowns)[1] for owner in owners
               for eq in [*owner.state_eqs, *owner.algebraic_eqs]]
    return dict(multilinear=True, equations=len(degrees), maximum_total_degree=max(degrees, default=0))
