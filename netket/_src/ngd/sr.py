from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from netket import jax as nkjax
from netket.utils.types import Array

from netket import config

from netket._src.ngd.kwargs import ensure_accepts_kwargs
from netket._src.ngd.kwargs import wrap_solver_in_matrix_dtype


@partial(
    jax.jit,
    static_argnames=(
        "solver_fn",
        "mode",
        "sr_dtype",
    ),
)
def _compute_sr_update(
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
    # We concretize the solver function to ensure it accepts the additional argument `dv`.
    # Typically solvers only accept the matrix and the right-hand side.
    solver_fn = ensure_accepts_kwargs(solver_fn, "dv")
    # Solve in the metric's dtype: rhs cast to it, always returns (x, info).
    solver_fn = wrap_solver_in_matrix_dtype(solver_fn)

    if proj_reg is not None:
        raise ValueError("proj_reg not implemented for SR")

    # The force and the QGT are contracted in sr_dtype.
    O = nkjax.astype_with_precision(O_L, sr_dtype)
    dv = dv.astype(O.dtype)

    # (np, #ns) x (#ns) -> (np) - where the sum over #ns is done automatically
    # HIGHEST: no TF32 for a float32 metric (see srt.py).
    F = jnp.matmul(O.T, dv, precision=jax.lax.Precision.HIGHEST)

    # Add momentum term to F: F + λ μ dθ_{i-1}
    if momentum is not None:
        F = F + diag_shift * momentum * old_updates

    # This does the contraction (np, #ns) x (#ns, np) -> (np, np).
    matrix = jnp.matmul(O.T, O, precision=jax.lax.Precision.HIGHEST)
    matrix_side = matrix.shape[-1]  # * it can be ns or 2*ns, depending on mode

    shifted_matrix = jax.lax.add(
        matrix, diag_shift * jnp.eye(matrix_side, dtype=matrix.dtype)
    )
    updates, info = solver_fn(shifted_matrix, F, dv=dv)
    updates = updates.astype(O_L.dtype)

    if momentum is not None:
        old_updates = updates

    # If complex mode and we have complex parameters, we need
    # To repack the real coefficients in order to get complex updates
    if mode == "complex" and nkjax.tree_leaf_iscomplex(params_structure):
        num_p = updates.shape[-1] // 2
        updates = updates[:num_p] + 1j * updates[num_p:]

    if config.netket_sharding:
        updates = jax.lax.with_sharding_constraint(
            updates, NamedSharding(jax.sharding.get_abstract_mesh(), P())
        )

    return updates, old_updates, info
