# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

from VeraGridEngine.Simulations.Rms.jacobian_assembler import JacobianAssembler

import numpy as np
from scipy import sparse

from VeraGridEngine.Simulations.EMT.problems.emt_problem_dae import EmtProblemDae
from VeraGridEngine.Simulations.Rms.problems.rms_problem_multilinear import (
    RmsProblemMultilinear, MultilinearJacobianPlan, MultilinearJacobianBlocks,
)
from VeraGridEngine.enumerations import DynamicIntegrationMethod
from VeraGridEngine.Utils.Symbolic.symbolic import BinOp, Const, Func, Func2, UnOp, Var, get_expr_factors


class EmtProblemMultilinear(EmtProblemDae):
    """
    EMT DAE problem with multilinear-oriented utilities.

    This class keeps the regular EMT symbolic assembly from ``EmtProblemDae``
    and shares cached raw S/Phi evaluation, numerical Jacobian plans and
    descriptor layouts with ``RmsProblemMultilinear``. The EMT-specific part is parameter substitution:
    EMT runtime and constant values are stored in ``_event_params_values`` and
    ``_constant_params_values``.
    """

    __slots__ = (
        "Phi",
        "S",
        "_ml_all_vars_sa",
        "_ml_all_basis_vars",
        "_ml_idx_vars",
        "_ml_uid_to_basis_idx",
        "_ml_uid_to_idx_full",
        "_multilinear_fallback_reason",
        "_ml_runtime_parameters",
        "_ml_runtime_basis",
        "_ml_runtime_residual",
        "_ml_runtime_jacobian",
        "_ml_runtime_blocks",
        "_ml_jacobian_plan",
        "_ml_descriptor_plan",
    )

    def __init__(self, *args, **kwargs) -> None:
        """Initialize the multilinear EMT problem."""
        super().__init__(*args, **kwargs)
        self.Phi: sparse.csr_matrix | None = None
        self.S: sparse.csc_matrix | None = None
        self._ml_all_vars_sa: list[Var] | None = None
        self._ml_all_basis_vars: list[Var] | None = None
        self._ml_idx_vars: list[int] | None = None
        self._ml_uid_to_basis_idx: dict[int, int] | None = None
        self._ml_uid_to_idx_full: dict[int, int] | None = None
        self._multilinear_fallback_reason: str | None = None
        self._ml_runtime_parameters: np.ndarray | None = None
        self._invalidate_multilinear_runtime()

    def _invalidate_multilinear_runtime(self) -> None:
        """Invalidate numerical buffers after coefficient or equation changes."""
        self._ml_runtime_basis = None
        self._ml_runtime_residual = None
        self._ml_runtime_jacobian = None
        self._ml_runtime_blocks = None
        self._ml_jacobian_plan = None
        self._ml_descriptor_plan = None

    def _prepare_runtime_basis(self, x: np.ndarray, dx: np.ndarray) -> np.ndarray:
        """Prepare raw DAE inputs with EMT's boundary parameter storage."""
        if getattr(self.options, "explicit", False):
            raise ValueError("Input-aware explicit EMT exports use their dedicated evaluator")
        self.build_multilinear_matrices()
        n_variables = len(self._state_vars) + len(self._algebraic_vars)
        if x.shape != (n_variables,) or dx.shape != (len(self._diff_vars),):
            raise ValueError("EMT multilinear evaluation requires ordered one-dimensional x and dx vectors")
        basis = np.concatenate((x, dx))
        if self._ml_runtime_basis is None or not np.array_equal(basis, self._ml_runtime_basis):
            self._ml_runtime_basis = basis
            self._ml_runtime_residual = None
            self._ml_runtime_jacobian = None
        return self._ml_runtime_basis

    # Raw evaluation and buffer layouts are identical to RMS. EMT solvers retain
    # ownership of their discrete residuals, boundary updates and history terms.
    evaluate_equations = RmsProblemMultilinear.evaluate_equations
    evaluate_rhs = RmsProblemMultilinear.evaluate_rhs
    evaluate_jacobian_partials = RmsProblemMultilinear.evaluate_jacobian_partials
    _prepare_descriptor_matrices = RmsProblemMultilinear._prepare_descriptor_matrices
    get_small_signal_matrices = RmsProblemMultilinear.get_small_signal_matrices

    def _ensure_multilinear_index_cache(self) -> None:
        """Build and cache multilinear index maps reused across methods."""
        if self._ml_all_vars_sa is not None:
            return
        else:
            pass

        all_vars_sa = list(self._state_vars) + list(self._algebraic_vars)
        all_basis_vars = all_vars_sa + list(self._diff_vars)

        self._ml_all_vars_sa = all_vars_sa
        self._ml_all_basis_vars = all_basis_vars
        self._ml_idx_vars = [self._uid2idx_vars[v.uid] for v in all_vars_sa]
        self._ml_uid_to_basis_idx = {v.uid: i for i, v in enumerate(all_basis_vars)}
        self._ml_uid_to_idx_full = dict(self._ml_uid_to_basis_idx)

    def build_multilinear_matrices(self, force_rebuild: bool = False, *,
                                   parameter_values: np.ndarray | None = None
                                   ) -> tuple[sparse.csc_matrix, sparse.csr_matrix]:
        """
        Build ``(S, Phi)`` multilinear matrices from the EMT problem equations.

        ``S`` encodes monomial structure as ``variables x monomials`` and
        ``Phi`` encodes equation coefficients as ``equations x monomials``.
        Equation structure is fixed; use force_rebuild after equation/literal edits.
        Numeric parameter changes refresh the cached coefficients automatically.
        parameter_values, when supplied, contains runtime then constant parameters
        for this evaluation and does not modify the problem's boundary values.
        """
        if getattr(self.options, "explicit", False):
            return self.build_multilinear_matrices_fast()
        current = (np.concatenate((self._event_params_values, self._constant_params_values))
                   if parameter_values is None else np.asarray(parameter_values, dtype=float))
        n_runtime = len(self._variable_parameters)
        if current.shape != (n_runtime + len(self._constant_parameters),):
            raise ValueError("EMT multilinear parameter vector must contain runtime then constant values")
        if (not force_rebuild and self.S is not None and self.Phi is not None
                and np.array_equal(current, getattr(self, "_ml_runtime_parameters", None))):
            return self.S, self.Phi
        if force_rebuild:
            self._ml_all_vars_sa = None
        self._ensure_multilinear_index_cache()
        all_eqs = list(self._state_eqs) + list(self._algebraic_eqs)
        all_vars = self._ml_all_basis_vars
        uid_to_idx = self._ml_uid_to_basis_idx

        param_by_uid: dict[int, float] = {}
        subs_map: dict = {}

        for p, val in zip(self._variable_parameters, current[:n_runtime]):
            value = float(val)
            param_by_uid[p.uid] = value
            subs_map[p] = Const(value)

        for p, val in zip(self._constant_parameters, current[n_runtime:]):
            value = float(val)
            param_by_uid[p.uid] = value
            subs_map[p] = Const(value)

        all_eqs = [eq.subs(subs_map) for eq in all_eqs]

        s_cols: list[tuple[tuple[int, float], ...]] = []
        monom_to_idx: dict[tuple[tuple[int, float], ...], int] = {}
        phi_rows: list[dict[int, float]] = []

        for equation_index, eq in enumerate(all_eqs):
            eq_row: dict[int, float] = {}
            mono_terms = self._collect_monomials(eq.simplify())

            for mono in mono_terms:
                seen_state_uids: set[int] = set()
                for factor in get_expr_factors(mono):
                    reduced = factor.subs(subs_map).simplify()
                    state_vars = [v for v in reduced.get_vars() if v.uid in uid_to_idx]
                    unique_state_vars = {v.uid: v for v in state_vars}
                    if len(unique_state_vars) > 1:
                        raise ValueError(
                            "EMT equation is not multilinear: one unresolved factor contains "
                            f"multiple state variables (equation {equation_index}: {reduced})"
                        )
                    if len(unique_state_vars) == 1:
                        state_var = next(iter(unique_state_vars.values()))
                        if state_var.uid in seen_state_uids:
                            raise ValueError(
                                "EMT equation is not multi-affine: a variable occurs more than "
                                f"once in one monomial (equation {equation_index}: {mono})"
                            )
                        seen_state_uids.add(state_var.uid)
                        try:
                            second = reduced.diff(state_var).diff(state_var).simplify()
                            second_value = self._expr_to_float(second)
                        except (TypeError, ValueError, NotImplementedError) as exc:
                            raise ValueError(
                                "EMT equation contains a state-dependent nonlinear function that "
                                f"cannot be represented by S/Phi (equation {equation_index}: {reduced})"
                            ) from exc
                        if abs(second_value) > 1e-12:
                            raise ValueError(
                                "EMT equation is nonlinear in one variable and cannot be represented "
                                f"by multi-affine S/Phi (equation {equation_index}: {reduced})"
                            )
                monom_tuple, gain = self._term_to_monomial(
                    factors=get_expr_factors(mono),
                    base_gain=1.0,
                    uid_to_idx=uid_to_idx,
                    param_by_uid=param_by_uid,
                )
                if monom_tuple is None:
                    continue

                col_idx = monom_to_idx.get(monom_tuple)
                if col_idx is None:
                    col_idx = len(s_cols)
                    monom_to_idx[monom_tuple] = col_idx
                    s_cols.append(monom_tuple)

                eq_row[col_idx] = eq_row.get(col_idx, 0.0) + gain

            phi_rows.append(eq_row)

        n_vars = len(all_vars)
        n_mon = len(s_cols)
        n_eq = len(all_eqs)

        s_row: list[int] = []
        s_col: list[int] = []
        s_val: list[float] = []
        for j, mon in enumerate(s_cols):
            for i, val in mon:
                s_row.append(i)
                s_col.append(j)
                s_val.append(val)

        p_row: list[int] = []
        p_col: list[int] = []
        p_val: list[float] = []
        for i, row in enumerate(phi_rows):
            for j, val in row.items():
                p_row.append(i)
                p_col.append(j)
                p_val.append(val)

        S = sparse.csc_matrix((s_val, (s_row, s_col)), shape=(n_vars, n_mon))
        Phi = sparse.csr_matrix((p_val, (p_row, p_col)), shape=(n_eq, n_mon))
        self.S = S
        self.Phi = Phi
        self._ml_runtime_parameters = current.copy()
        self._invalidate_multilinear_runtime()
        return S, Phi

    def build_multilinear_matrices_fast(
        self, *, symbolic_inputs: list[Var] | None = None,
    ) -> tuple[sparse.csc_matrix, sparse.csr_matrix]:
        """Build S/Phi directly from polynomial coefficient maps.

        Each monomial is a tuple of distinct basis-variable indices. With
        ``options.explicit``, the basis is states followed by model inputs;
        otherwise it includes states, algebraics and derivative variables.
        ``symbolic_inputs`` keeps selected runtime parameters as extra basis
        variables during extraction, allowing a grid reduction to retain an
        event reference instead of fixing it to its current numeric value.
        """
        self._ensure_multilinear_index_cache()
        explicit = getattr(self.options, "explicit", False)
        if explicit and (self._algebraic_vars or len(self._state_eqs) != len(self._state_vars)):
            raise ValueError("Explicit S/Phi requires one state equation per state and no algebraic variables")
        input_vars = (list(self.sys_block.in_vars) if explicit else [])
        if symbolic_inputs:
            known_uids = {var.uid for var in input_vars}
            for variable in symbolic_inputs:
                if variable.uid not in known_uids:
                    input_vars.append(variable)
                    known_uids.add(variable.uid)
        input_uids = {variable.uid for variable in input_vars}
        basis = ([*self._state_vars, *input_vars] if explicit
                 else [*self._ml_all_basis_vars, *input_vars])
        uid_to_idx = {variable.uid: index for index, variable in enumerate(basis)}
        parameters = {
            variable.uid: float(value)
            for variable, value in zip(self._variable_parameters, self._event_params_values)
            if variable.uid not in input_uids
        }
        parameters.update({
            variable.uid: float(value)
            for variable, value in zip(self._constant_parameters, self._constant_params_values)
        })
        cache: dict[int, dict[tuple[int, ...], float]] = {}

        def add(left, right, sign=1.0):
            result = dict(left)
            for monomial, coefficient in right.items():
                result[monomial] = result.get(monomial, 0.0) + sign * coefficient
                if result[monomial] == 0.0:
                    del result[monomial]
            return result

        def multiply(left, right):
            result: dict[tuple[int, ...], float] = {}
            for left_monomial, left_gain in left.items():
                for right_monomial, right_gain in right.items():
                    if set(left_monomial).intersection(right_monomial):
                        raise ValueError("EMT equation is not multi-affine: a state repeats in a product")
                    monomial = tuple(sorted(left_monomial + right_monomial))
                    result[monomial] = result.get(monomial, 0.0) + left_gain * right_gain
            return {monomial: value for monomial, value in result.items() if value != 0.0}

        def polynomial(expr):
            cached = cache.get(id(expr))
            if cached is not None:
                return cached
            if isinstance(expr, Const):
                if expr.value is None:
                    raise ValueError("Undefined constant in EMT equation")
                result = {(): float(expr.value)}
            elif isinstance(expr, Var):
                if expr.uid in uid_to_idx:
                    result = {(uid_to_idx[expr.uid],): 1.0}
                elif expr.uid in parameters:
                    result = {(): parameters[expr.uid]}
                else:
                    raise ValueError(f"Unresolved symbol in EMT equation: {expr.name}")
            elif isinstance(expr, UnOp) and expr.op == "-":
                result = {monomial: -value for monomial, value in polynomial(expr.operand).items()}
            elif isinstance(expr, BinOp):
                left = polynomial(expr.left)
                right = polynomial(expr.right)
                if expr.op == "+":
                    result = add(left, right)
                elif expr.op == "-":
                    result = add(left, right, -1.0)
                elif expr.op == "*":
                    result = multiply(left, right)
                elif expr.op == "/" and set(right).issubset({()}):
                    denominator = right.get((), 0.0)
                    if abs(denominator) <= 1e-15:
                        raise ValueError("Zero denominator in EMT equation")
                    result = {monomial: value / denominator for monomial, value in left.items()}
                elif expr.op == "**" and set(right).issubset({()}):
                    exponent = right.get((), 0.0)
                    if exponent == 0.0:
                        result = {(): 1.0}
                    elif exponent == 1.0:
                        result = left
                    elif set(left).issubset({()}):
                        result = {(): left.get((), 0.0) ** exponent}
                    else:
                        raise ValueError("State-dependent power is not multi-affine")
                else:
                    raise ValueError(f"Unsupported state-dependent EMT operation: {expr.op}")
            elif isinstance(expr, (Func, Func2)):
                if any(variable.uid in uid_to_idx for variable in expr.get_vars()):
                    raise ValueError("State-dependent function is not multi-affine")
                result = {(): float(expr.eval_uid(parameters))}
            else:
                raise ValueError(f"Unsupported EMT expression node: {type(expr).__name__}")
            cache[id(expr)] = result
            return result

        equations = list(self._state_eqs) + list(self._algebraic_eqs)
        rows = [polynomial(equation) for equation in equations]
        monomials = sorted({monomial for row in rows for monomial in row})
        col_by_monomial = {monomial: index for index, monomial in enumerate(monomials)}
        s_rows = [index for monomial in monomials for index in monomial]
        s_cols = [column for column, monomial in enumerate(monomials) for _ in monomial]
        S = sparse.csc_matrix(
            (np.ones(len(s_rows)), (s_rows, s_cols)),
            shape=(len(basis), len(monomials)),
        )
        p_rows = [row_index for row_index, row in enumerate(rows) for _ in row]
        p_cols = [col_by_monomial[monomial] for row in rows for monomial in row]
        p_values = [value for row in rows for value in row.values()]
        Phi = sparse.csr_matrix(
            (p_values, (p_rows, p_cols)),
            shape=(len(equations), len(monomials)),
        )
        if not symbolic_inputs:
            self.S, self.Phi = S, Phi
            self._ml_runtime_parameters = None
            self._invalidate_multilinear_runtime()
        return S, Phi

    def linearize_matrices(self) -> tuple[sparse.csr_matrix, sparse.csc_matrix]:
        """Return ``(Phi, S)`` for callers that use the linearize-matrices API name."""
        S, Phi = self.build_multilinear_matrices()
        return Phi, S

    def get_floquet_jacobian_evaluator(self, default_jacobian_evaluator=None):
        """Return an EMT Floquet Jacobian evaluator backed by multilinear ``S/Phi``.

        The returned callable follows the compiled EMT Jacobian evaluator signature
        used by ``BlockEmtFloquetOperator`` and returns the discrete residual
        Jacobian for the current integration method.
        """
        # The explicit export has input rows whose values change over time;
        # this Floquet adapter expects only state/algebraic/derivative rows.
        if getattr(self.options, "explicit", False):
            if default_jacobian_evaluator is not None:
                return default_jacobian_evaluator
            raise ValueError("Explicit input-aware S/Phi cannot be used by the DAE Floquet adapter")
        self._ensure_multilinear_index_cache()
        try:
            S, Phi = self.build_multilinear_matrices()
        except ValueError as exc:
            if default_jacobian_evaluator is None:
                raise
            self._multilinear_fallback_reason = str(exc)
            return default_jacobian_evaluator

        n_state_alg = len(self._state_vars) + len(self._algebraic_vars)
        n_states = len(self._state_vars)
        n_diff = len(self._diff_vars)
        uid_to_col = {var.uid: idx for idx, var in enumerate(self._ml_all_vars_sa)}

        p_row: list[int] = []
        p_col: list[int] = []
        p_val: list[float] = []
        for diff_idx, diff_var in enumerate(self._diff_vars):
            base_var = diff_var.base_var
            if base_var is None:
                continue
            col = uid_to_col.get(base_var.uid)
            if col is None:
                continue
            p_row.append(diff_idx)
            p_col.append(col)
            p_val.append(1.0)

        diff_to_state_alg = sparse.csc_matrix((p_val, (p_row, p_col)), shape=(n_diff, n_state_alg), dtype=float)
        # Keep derivative structure while coefficients follow the integration rule.
        assembler = JacobianAssembler()
        plan = MultilinearJacobianPlan(S, Phi)
        blocks_cache = None
        source = (S, Phi)


        def _alpha(h: float) -> float:
            method = self.options.integration_method
            if method == DynamicIntegrationMethod.DaeTrapezoidal:
                return 2.0 / h
            if method == DynamicIntegrationMethod.DaeBDF2:
                return 1.5 / h
            return 1.0 / h

        def _history_derivatives(d_history) -> np.ndarray:
            values = np.zeros(n_state_alg, dtype=float)
            if d_history is None:
                return values

            raw = np.asarray(d_history, dtype=float)
            if raw.size >= n_state_alg:
                values[:] = raw[:n_state_alg]
                return values

            for diff_idx, diff_var in enumerate(self._diff_vars):
                if diff_idx >= raw.size:
                    break
                base_var = diff_var.base_var
                if base_var is None:
                    continue
                col = uid_to_col.get(base_var.uid)
                if col is not None:
                    values[col] = raw[diff_idx]
            return values

        def _diff_values(states, history, d_history, h: float, history2):
            method = self.options.integration_method
            x = np.asarray(states, dtype=float)[:n_state_alg]
            x_prev = x if history is None else np.asarray(history, dtype=float)[:n_state_alg]
            if method == DynamicIntegrationMethod.DaeTrapezoidal:
                dx_prev = _history_derivatives(d_history)
                dx_full = (2.0 / h) * (x - x_prev) - dx_prev
            elif method == DynamicIntegrationMethod.DaeBDF2:
                x_prev2 = x_prev if history2 is None else np.asarray(history2, dtype=float)[:n_state_alg]
                dx_full = (1.5 * x - 2.0 * x_prev + 0.5 * x_prev2) / h
            else:
                dx_full = (x - x_prev) / h

            values = np.zeros(n_diff, dtype=float)
            for diff_idx, diff_var in enumerate(self._diff_vars):
                base_var = diff_var.base_var
                if base_var is None:
                    continue
                col = uid_to_col.get(base_var.uid)
                if col is not None:
                    values[diff_idx] = dx_full[col]
            return values

        def multilinear_jacobian(states, params=None, history=None, d_history=None, h=None, history2=None):
            step = float(self.options.time_step if h is None else h)
            state_alg = np.asarray(states, dtype=float)[:n_state_alg]
            basis = np.zeros(n_state_alg + n_diff, dtype=float)
            basis[:n_state_alg] = state_alg
            basis[n_state_alg:] = _diff_values(
                states=states,
                history=history,
                d_history=d_history,
                h=step,
                history2=history2,
            )

            nonlocal plan, blocks_cache, source
            # Floquet callers supply the parameters at each trajectory boundary.
            # Re-extraction occurs only when their numeric values actually change.
            try:
                current_S, current_Phi = self.build_multilinear_matrices(parameter_values=params)
            except ValueError as exc:
                if default_jacobian_evaluator is None:
                    raise
                self._multilinear_fallback_reason = str(exc)
                return default_jacobian_evaluator(
                    states=states, params=params, history=history,
                    d_history=d_history, h=h, history2=history2)
            if current_S is not source[0] or current_Phi is not source[1]:
                source = (current_S, current_Phi)
                plan = MultilinearJacobianPlan(current_S, current_Phi)
                blocks_cache = None
            residual_jac = plan.update(source[0], basis)
            if blocks_cache is None:
                blocks_cache = MultilinearJacobianBlocks(residual_jac, n_states, n_state_alg)
            blocks_cache.update(residual_jac)
            alpha = _alpha(step)
            j11, j12, j21, j22 = assembler.project_derivative_partials(
                n_states, *blocks_cache.blocks, diff_to_state_alg,
                derivative_scale=alpha, fixed_patterns=True)
            return assembler.assemble_jacobian_bdf(
                n_states, alpha, j11, j12, j21, j22)

        return multilinear_jacobian

    def get_floquet_ak_stack(self, trajectory, h, jac_evaluator=None, static_params=None):
        """Force the existing LU-cached Floquet operator for multilinear EMT.

        The current explicit ``A_k`` stack shortcut is a one-step state-map path,
        while the LU operator already handles the trapezoidal/BDF history terms used
        by EMT simulations. Returning ``None`` keeps the driver polymorphic and routes
        it through ``get_floquet_jacobian_evaluator``.
        """
        return None

    _term_to_monomial = RmsProblemMultilinear._term_to_monomial
    _collect_monomials = RmsProblemMultilinear._collect_monomials
    _expr_to_float = staticmethod(RmsProblemMultilinear._expr_to_float)
    build_sparse_h_from_s_phi = RmsProblemMultilinear.build_sparse_h_from_s_phi
    fit_cptensor_from_s_phi = RmsProblemMultilinear.fit_cptensor_from_s_phi
    evaluate_residual_from_cptensor = RmsProblemMultilinear.evaluate_residual_from_cptensor
    exact_phi_from_s = RmsProblemMultilinear.exact_phi_from_s
    exact_residual_from_s_phi = RmsProblemMultilinear.exact_residual_from_s_phi
    linearize_multilinear = RmsProblemMultilinear.linearize_multilinear
    get_E_matrix = RmsProblemMultilinear.get_E_matrix
    get_static_state_matrix = RmsProblemMultilinear.get_static_state_matrix
    _compute_jacobian_sparse_from_S = staticmethod(RmsProblemMultilinear._compute_jacobian_sparse_from_S)


__all__ = [
    "EmtProblemMultilinear",
]
