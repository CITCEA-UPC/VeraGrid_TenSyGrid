"""Select the original limiter branch for a local small-signal operating point."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

from zero_diff_ml_case import *
from VeraGridEngine.Utils.Symbolic.symbolic import Expr,Var,Const,BinOp,UnOp,Func,Func2


def local_branch(expr,bindings):
    if isinstance(expr,(Var,Const)):return expr
    if isinstance(expr,BinOp):return BinOp(local_branch(expr.left,bindings),expr.op,local_branch(expr.right,bindings)).simplify()
    if isinstance(expr,UnOp):return UnOp(expr.op,local_branch(expr.operand,bindings)).simplify()
    if isinstance(expr,Func):
        if expr.op in ('heaviside','sign'):return Const(float(expr.eval_uid(bindings)))
        return Func(local_branch(expr.arg,bindings),expr.op).simplify()
    if isinstance(expr,Func2):
        if expr.name in ('min','max'):
            left=float(expr.arg1.eval_uid(bindings));right=float(expr.arg2.eval_uid(bindings))
            selected=expr.arg1 if (left<=right if expr.name=='min' else left>=right) else expr.arg2
            return local_branch(selected,bindings)
        return Func2(expr.name,local_branch(expr.arg1,bindings),local_branch(expr.arg2,bindings)).simplify()
    raise TypeError(type(expr))


def select_grid_branch(grid,problem):
    x=problem.get_x0()
    bindings={uid:float(x[index]) for uid,index in problem._uid2idx_vars.items()}
    bindings.update({var.uid:float(val) for var,val in zip(problem._variable_parameters,problem._variable_parameters_values)})
    bindings.update({var.uid:float(val) for var,val in zip(problem._constant_parameters,problem._constant_params)})
    bindings[problem._glob_time.uid]=0.
    grid=copy.deepcopy(grid)
    for device in grid.get_injection_devices_iter():
        for block in device.rms_model.get_all_blocks():
            block.state_eqs=[local_branch(eq,bindings) for eq in block.state_eqs]
            block.algebraic_eqs=[local_branch(eq,bindings) for eq in block.algebraic_eqs]
    return grid
