"""Exact sparse-E method from the local VeraGrid checkout, isolated in a benchmark subclass."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

from typing import List
import numpy as np
import scipy.sparse as sp
from controlled_matched_probe import SeededDae
from VeraGridEngine.basic_structures import Vec
from VeraGridEngine.Utils.Symbolic.symbolic import Expr, Var
from VeraGridEngine.Utils.Symbolic.compiled_functions import SymbolicJacobian

class SparseESeededDae(SeededDae):
    __slots__ = ()
    def get_E_matrix(self, x: Vec, dx: Vec) -> sp.csc_matrix:
            """Build the DAE derivative matrix in sparse global-variable order.

            :param x: Initialized state and algebraic values.
            :param dx: Initialized derivative values.
            :return: Sparse derivative matrix with state identity removed.
            """
            # Differentiate against the compact derivative-variable set first.
            all_eqs: List[Expr] = self._state_eqs + self._algebraic_eqs
            xdot: List[Var] = self._diff_vars
            E_call: SymbolicJacobian = SymbolicJacobian(
                eqs=all_eqs,
                variables=xdot,
                compiler_names_dict=self._compiler_names_dict,
                alias_names_dict=self._alias_names_dict,
                VARS_NAME=self.VARS_NAME,
                DIFF_NAME=self.DIFF_NAME,
                EVENT_PARAMS_NAME=self.VARIABLE_PARAMS_NAME,
                PARAMS_NAME=self.CONSTANT_PARAMS_NAME,
                static=True
            )

            n_states: int = self.get_states_number()
            vp: Vec | None = self._variable_parameters_values
            cp: Vec | None = self._constant_params
            n_vars: int = self._n_vars
            E_partial: sp.csc_matrix = E_call(x, dx, vp, cp, h=0).tocsc()

            # Project each derivative column onto its base variable. Sparse matrix
            # multiplication sums duplicate destinations without a dense n² array.
            derivative_indices: np.ndarray = np.empty(len(xdot), dtype=np.int64)
            variable_indices: np.ndarray = np.empty(len(xdot), dtype=np.int64)
            mapped_count: int = 0
            derivative_index: int
            derivative_var: Var
            for derivative_index, derivative_var in enumerate(xdot):
                base_var: Var | None = derivative_var.base_var
                if base_var is None:
                    pass
                else:
                    variable_index: int | None = self._uid2idx_vars.get(base_var.uid, None)
                    if variable_index is None:
                        pass
                    else:
                        derivative_indices[mapped_count] = derivative_index
                        variable_indices[mapped_count] = variable_index
                        mapped_count += 1

            projection: sp.csc_matrix = sp.csc_matrix(
                (np.ones(mapped_count, dtype=float),
                 (derivative_indices[:mapped_count], variable_indices[:mapped_count])),
                shape=(len(xdot), n_vars),
            )
            state_indices: np.ndarray = np.arange(n_states, dtype=np.int64)
            state_identity: sp.csc_matrix = sp.csc_matrix(
                (np.ones(n_states, dtype=float), (state_indices, state_indices)),
                shape=(n_vars, n_vars),
            )
            E_value: sp.csc_matrix = (E_partial @ projection - state_identity).tocsc()
            return E_value
