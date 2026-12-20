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

"""`VMC_SR(sr_dtype=...)` sets the dtype of the SR metric and solve, not of the
network: a float32 model with `sr_dtype=float64` factorizes a float64 QGT/NTK
and still gets float32 updates."""

import jax
import jax.numpy as jnp
import optax
import pytest

import netket as nk
from netket._src.ngd.sr_srt_common import _sr_srt_common
from netket._src.ngd.srt_onthefly import srt_onthefly

from .. import common

ntk_onthefly_vals = [
    pytest.param(False, False, id="SR+Jacobian"),
    pytest.param(True, True, id="NTK+OnTheFly"),
    pytest.param(True, False, id="NTK+Jacobian"),
]


def _factorization_dtypes(jaxpr) -> list:
    """Operand dtypes of every cholesky, recursing into sub-jaxprs."""
    dtypes = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "cholesky":
            dtypes.append(eqn.invars[0].aval.dtype)
        for param in eqn.params.values():
            for sub in param if isinstance(param, tuple | list) else (param,):
                if isinstance(sub, jax.extend.core.ClosedJaxpr):
                    dtypes += _factorization_dtypes(sub.jaxpr)
                elif isinstance(sub, jax.extend.core.Jaxpr):
                    dtypes += _factorization_dtypes(sub)
    return dtypes


@common.skipif_multiple_devices("traces the jaxpr, which differs across devices")
@pytest.mark.parametrize("sr_dtype", [None, jnp.float64])
@pytest.mark.parametrize("use_ntk, on_the_fly", ntk_onthefly_vals)
def test_sr_dtype_sets_the_metric_dtype(use_ntk, on_the_fly, sr_dtype):
    hi = nk.hilbert.Spin(0.5, 4)
    ham = nk.operator.Ising(hi, nk.graph.Chain(4), h=1.0)
    vstate = nk.vqs.MCState(
        nk.sampler.MetropolisLocal(hi),
        nk.models.RBM(alpha=1, param_dtype=jnp.float32),
        n_samples=64,
        seed=0,
        sampler_seed=0,
    )
    driver = nk.driver.VMC_SR(
        ham,
        optax.sgd(0.01),
        variational_state=vstate,
        diag_shift=1e-3,
        use_ntk=use_ntk,
        on_the_fly=on_the_fly,
        sr_dtype=sr_dtype,
    )
    assert driver.sr_dtype == (None if sr_dtype is None else jnp.dtype(sr_dtype))

    # the jitted kernel VMC_SR calls (`sr`/`srt` are partials of `_sr_srt_common`)
    if on_the_fly:
        kernel, extra = srt_onthefly.__wrapped__, {}
    else:
        kernel, extra = _sr_srt_common.__wrapped__, {"use_ntk": use_ntk}
    samples = jax.lax.collapse(vstate.samples, 0, vstate.samples.ndim - 1)
    traced = kernel.trace(
        vstate._apply_fun,
        vstate.local_estimators(ham),
        vstate.parameters,
        vstate.model_state,
        samples,
        diag_shift=1e-3,
        solver_fn=driver._linear_solver,
        mode=driver.mode,
        sr_dtype=driver.sr_dtype,
        **extra,
    )
    dtypes = _factorization_dtypes(traced.jaxpr.jaxpr)
    expected = jnp.float32 if sr_dtype is None else sr_dtype
    assert dtypes and all(d == expected for d in dtypes), dtypes

    driver.run(2)
    assert all(p.dtype == jnp.float32 for p in jax.tree.leaves(vstate.parameters))
