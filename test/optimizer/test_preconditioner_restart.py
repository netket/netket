# Copyright 2026 The NetKet Authors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg
import numpy as np

from netket.optimizer.linear_operator import DenseOperator
from netket.optimizer.preconditioner import AbstractLinearPreconditioner
from netket.optimizer.solver import solve


class FixedPreconditioner(AbstractLinearPreconditioner, mutable=True):
    def lhs_constructor(self, vstate, step=None):
        # vstate is the fixed DenseOperator in these tests.
        return vstate


def test_solver_restart():
    matrix = jnp.diag(jnp.array([2.0, 9.0], dtype=jnp.float32))
    op = DenseOperator(matrix=matrix)
    rhs = jnp.array([1.0, 2.0], dtype=jnp.float32)
    expected = rhs / jnp.diag(matrix)

    for options, restart in (
        ({}, False),
        ({"solver_restart": False}, False),
        ({"solver_restart": True}, True),
    ):
        guesses = []

        def solver(A, b, *, x0=None):
            guesses.append(x0)
            # First solve converges; then allow only one iteration.
            maxiter = 2 if len(guesses) == 1 else 1
            return cg(A, b, x0=x0, maxiter=maxiter, tol=1e-6, atol=0)

        preconditioner = FixedPreconditioner(solver, **options)
        first = preconditioner(op, rhs)
        np.testing.assert_allclose(first, expected, rtol=1e-5, atol=1e-6)
        second = preconditioner(op, rhs)
        assert guesses[0] is None

        if restart:
            assert guesses[1] is None
            assert float(jnp.linalg.norm(matrix @ second - rhs)) > 0.1
        else:
            np.testing.assert_array_equal(guesses[1], first)
            np.testing.assert_allclose(
                second, expected, rtol=1e-5, atol=1e-6
            )


def test_direct_solver_restart():
    matrix = jnp.diag(jnp.array([2.0, 9.0], dtype=jnp.float32))
    op = DenseOperator(matrix=matrix)
    right_sides = (
        jnp.array([1.0, 2.0]),
        jnp.array([3.0, 4.0]),
        jnp.array([1.0, 2.0]),
    )

    for restart in (False, True):
        guesses = []

        def solver(A, b, *, x0=None):
            guesses.append(x0)
            return solve(A, b, x0=x0)

        preconditioner = FixedPreconditioner(solver, solver_restart=restart)
        outputs = []
        for rhs in right_sides:
            out = preconditioner(op, rhs)
            outputs.append(out)
            np.testing.assert_allclose(
                out, rhs / jnp.diag(matrix), rtol=1e-5, atol=1e-6
            )
        assert guesses[0] is None

        if restart:
            assert guesses[1] is None and guesses[2] is None
        else:
            np.testing.assert_array_equal(guesses[1], outputs[0])
            np.testing.assert_array_equal(guesses[2], outputs[1])
