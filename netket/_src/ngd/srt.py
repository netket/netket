from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from netket import jax as nkjax
from netket import config
from netket.utils import timing
from netket.utils.types import Array

from netket._src.ngd.kwargs import wrap_solver_in_matrix_dtype


@timing.timed
@partial(
    jax.jit,
    static_argnames=(
        "solver_fn",
        "mode",
        "sr_dtype",
    ),
)
def _compute_srt_update(
    O_L,
    dv,
    *,
    diag_shift: float | Array,
    solver_fn: Callable[[Array, Array], Array],
    mode: str,
    proj_reg: float | Array | None = None,
    momentum: float | Array | None = None,
    old_updates: Array | None = None,
    params_structure,
    sr_dtype=None,
):
    # Solve in the metric's dtype: rhs cast to it, always returns (x, info).
    solver_fn = wrap_solver_in_matrix_dtype(solver_fn)

    if momentum is not None:
        dv -= momentum * (O_L @ old_updates)

    # Here we reshard the jacobian from being sharded along the sample axis to being
    # sharded along the parameter axis, which we pad
    # (#ns, np) -> (ns, #np)
    # In theory jax could figure this out, but maybe he does not, so we do it by hand.
    O_LT = O_L
    if config.netket_sharding:
        O_LT = nkjax.sharding.pad_axis_for_sharding(O_LT, axis=1, padding_value=0.0)
        O_LT = jax.lax.with_sharding_constraint(
            O_LT,
            NamedSharding(jax.sharding.get_abstract_mesh(), P(None, "S")),
        )
        dv = jax.lax.with_sharding_constraint(
            dv, NamedSharding(jax.sharding.get_abstract_mesh(), P())
        )

    # This does the contraction (ns, #np) x (#np, ns) -> (ns, ns), in sr_dtype.
    # When using sharding the sum over #ns is done automatically.
    # When using MPI we need to do it manually with an allreduce_sum.
    O_LT = nkjax.astype_with_precision(O_LT, sr_dtype)
    # HIGHEST: true float32 products for a float32 metric. By default, GPUs round
    # float32 matmul inputs to TF32 (10-bit mantissa), which loses the small
    # eigenvalues the diagonal shift regularises; float64 is unaffected. Costs
    # about as much as float64 on H100/H200; a 3-pass TF32 dot algorithm
    # (jax.lax.DotAlgorithmPreset.TF32_TF32_F32_X3) is a faster near-float32 option.
    matrix = jnp.matmul(O_LT, O_LT.T, precision=jax.lax.Precision.HIGHEST)
    matrix_side = matrix.shape[-1]  # * it can be ns or 2*ns, depending on mode

    shifted_matrix = jax.lax.add(
        matrix, diag_shift * jnp.eye(matrix_side, dtype=matrix.dtype)
    )
    # replicate

    if proj_reg is not None:
        shifted_matrix = jax.lax.add(
            shifted_matrix, jnp.full_like(shifted_matrix, proj_reg / matrix_side)
        )

    aus_vector, info = solver_fn(shifted_matrix, dv)
    # Back-project in the Jacobian's dtype (a mixed-dtype product would promote,
    # and copy, the whole Jacobian).
    aus_vector = aus_vector.astype(O_L.dtype)

    # (np, #ns) x (#ns) -> (np).
    updates = O_L.T @ aus_vector
    if momentum is not None:
        updates += momentum * old_updates
        old_updates = updates

    # If complex mode and we have complex parameters, we need
    # To repack the real coefficients in order to get complex updates
    if mode == "complex" and nkjax.tree_leaf_iscomplex(params_structure):
        num_p = updates.shape[-1] // 2
        updates = updates[:num_p] + 1j * updates[num_p:]

    if config.netket_sharding:
        out_shardings = NamedSharding(
            jax.sharding.get_abstract_mesh(), P(*(None,) * updates.ndim)
        )
        updates = jax.lax.with_sharding_constraint(updates, out_shardings)

    return updates, old_updates, info
