# Copyright 2025 The NetKet Authors - All rights reserved.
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

# ruff: noqa: E402

__test__ = False  # Prevent pytest from collecting this module for doctests

"""
Serializers for NetKet types, registered with nqxpack.

This module was moved from nqxpack into netket so that netket owns the
serialization logic for its own types. It is loaded by nqxpack through the
``nqxpack_registry`` entry point declared in netket's ``pyproject.toml``.
"""

from functools import partial
import inspect
import io

import numpy as np

from nqxpack._src.lib_v1.custom_types import (
    register_serialization,
    register_automatic_serialization,
    register_deserialization,
    has_custom_serializer,
)
from nqxpack._src.lib_v1.options import SaveOption
from nqxpack._src.contextmgr import current_context

import jax
import jax.numpy as jnp
from flax import serialization

from netket.utils.version_check import module_version


# ---------------------------------------------------------------------------
# Sharding utilities (moved from nqxpack._src.distributed)
# ---------------------------------------------------------------------------


def _replicate_sharding():
    """Create a replicated sharding that works with both old and new JAX versions."""
    if module_version("jax") >= (0, 7, 0):
        from jax.sharding import NamedSharding
        from jax.sharding import PartitionSpec as P

        return NamedSharding(jax.sharding.get_abstract_mesh(), P())
    else:
        from jax.sharding import PositionalSharding

        return PositionalSharding(jax.devices()).replicate()


def _replicate(x):
    if isinstance(x, jax.Array) and not x.is_fully_addressable:
        return jax.lax.with_sharding_constraint(x, _replicate_sharding())
    return x


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

from netket.graph import Lattice


def serialize_Lattice(g):
    return {
        "basis_vectors": g.basis_vectors,
        "extent": g.extent.tolist(),
        "pbc": g.pbc.tolist(),
        "site_offsets": g._site_offsets,
        "point_group": g._point_group,
        "max_neighbor_order": g._max_neighbor_order,
    }


register_serialization(Lattice, serialize_Lattice)


# ---------------------------------------------------------------------------
# Hilbert spaces
# ---------------------------------------------------------------------------

from netket.hilbert import Spin, Qubit, Fock
from netket.hilbert import SpinOrbitalFermions
from netket.hilbert.constraint import ExtraConstraint


# NetKet > 3.23 (netket/netket#2305) removed `Spin(inverted_ordering=)` and only
# supports the default ordering (`inverted_ordering=False`).
_SPIN_HAS_INVERTED_ORDERING = (
    "inverted_ordering" in inspect.signature(Spin.__init__).parameters
)


def serialize_Spin(hi):
    data = {
        "s": hi._s,
        "N": hi.size,
        "total_sz": hi._total_sz,
        "constraint": hi.constraint if hi._total_sz is None else None,
    }
    if _SPIN_HAS_INVERTED_ORDERING:
        data["inverted_ordering"] = hi._inverted_ordering
    return data


def deserialize_Spin(obj):
    inverted_ordering = obj.pop("inverted_ordering", None)
    if _SPIN_HAS_INVERTED_ORDERING:
        if inverted_ordering is not None:
            obj["inverted_ordering"] = inverted_ordering
    elif inverted_ordering:
        raise ValueError(
            "This file stores a Spin Hilbert space with `inverted_ordering=True`, "
            "which is not supported by the installed NetKet version (removed in "
            "netket/netket#2305). Load it with NetKet <= 3.23."
        )
    return Spin(**obj)


# The deserializer is registered separately so that the saved `_target_` stays
# `netket.hilbert.Spin`, keeping new files loadable by older nqxpack versions.
register_serialization(Spin, serialize_Spin)
register_deserialization(Spin, deserialize_Spin)

register_automatic_serialization(Qubit, N="size")
register_automatic_serialization(
    Fock,
    "n_max",
    "n_particles",
    N="size",
)


def serialize_SpinOrbitalFermions(hi):
    data = {
        "n_orbitals": hi.n_orbitals,
        "s": hi.spin,
    }
    constraint = hi.constraint
    if hi.spin is None:
        data["n_fermions"] = hi.n_fermions
    elif any(s is not None for s in hi.n_fermions_per_spin):
        data["n_fermions_per_spin"] = hi.n_fermions_per_spin

    # Set the constraint as None for the default constraint
    if any(s is not None for s in hi.n_fermions_per_spin):
        if isinstance(constraint, ExtraConstraint):
            constraint = constraint.extra_constraint
        else:
            constraint = None
    data["constraint"] = constraint
    return data


register_serialization(SpinOrbitalFermions, serialize_SpinOrbitalFermions)

from netket.hilbert import DoubledHilbert


def serialize_DoubledHilbert(hi):
    return {
        "hilb": hi.physical,
    }


def deserialize_DoubledHilbert(obj):
    return DoubledHilbert(obj["hilb"])


register_serialization(
    DoubledHilbert,
    serialize_DoubledHilbert,
    deserialization_fun=deserialize_DoubledHilbert,
)

from netket.hilbert.tensor_hilbert import TensorHilbert
from netket.hilbert.tensor_hilbert_discrete import TensorDiscreteHilbert


def serialize_TensorHilbert(hi):
    return {"_args_": hi._hilbert_spaces}


register_serialization(
    TensorHilbert,
    serialize_TensorHilbert,
)
register_serialization(
    TensorDiscreteHilbert,
    serialize_TensorHilbert,
)


# ---------------------------------------------------------------------------
# Hilbert constraints
# ---------------------------------------------------------------------------

from netket.hilbert.constraint import SumConstraint, SumOnPartitionConstraint

register_automatic_serialization(SumConstraint, "sum_value")
register_automatic_serialization(SumOnPartitionConstraint, "sum_values", "sizes")
register_automatic_serialization(ExtraConstraint, "base_constraint", "extra_constraint")


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------

from netket.sampler import (
    MetropolisSampler,
    ExactSampler,
    ARDirectSampler,
    ParallelTemperingSampler,
)

register_automatic_serialization(
    MetropolisSampler,
    "hilbert",
    "rule",
    "sweep_size",
    "reset_chains",
    "n_chains",
    "chunk_size",
    "machine_pow",
    "dtype",
    array_to_list=True,
)
register_automatic_serialization(
    ExactSampler, "hilbert", "machine_pow", "dtype", array_to_list=True
)
# ARDirectSampler.machine_pow is not a constructor argument (it lives on the
# model), so we only serialize the hilbert space and the dtype.
register_automatic_serialization(ARDirectSampler, "hilbert", "dtype")


def serialize_ParallelTemperingSampler(sampler):
    data = {
        "hilbert": sampler.hilbert,
        "rule": sampler.rule,
        "sweep_size": sampler.sweep_size,
        "reset_chains": sampler.reset_chains,
        "n_chains": sampler.n_chains,
        "chunk_size": sampler.chunk_size,
        "machine_pow": np.asarray(sampler.machine_pow).tolist(),
        "dtype": sampler.dtype,
    }
    # The temperatures are either an explicit (sorted) vector of betas, or a named
    # distribution ("lin"/"log") together with the number of replicas. These two
    # ways of specifying them are mutually exclusive in the constructor.
    if sampler._beta_distribution == "custom":
        data["betas"] = np.asarray(sampler._beta_sorted).tolist()
    else:
        data["betas"] = sampler._beta_distribution
        data["n_replicas"] = sampler.n_replicas
    return data


register_serialization(ParallelTemperingSampler, serialize_ParallelTemperingSampler)


# ---------------------------------------------------------------------------
# Sampler rules
# ---------------------------------------------------------------------------

from netket.sampler.rules import (
    ExchangeRule,
    FixedRule,
    GaussianRule,
    GlobalSpinFlipRule,
    HamiltonianRule,
    LangevinRule,
    LocalRule,
    MultipleRules,
    TensorRule,
)

register_automatic_serialization(FixedRule)
register_automatic_serialization(LocalRule)
register_automatic_serialization(GlobalSpinFlipRule)
register_automatic_serialization(ExchangeRule, "clusters", array_to_list=True)
register_automatic_serialization(
    MultipleRules, "rules", "probabilities", array_to_list=True
)
register_automatic_serialization(TensorRule, "hilbert", "rules")
register_automatic_serialization(HamiltonianRule, "operator")
# Continuous-space rules
register_automatic_serialization(GaussianRule, "sigma")
register_automatic_serialization(LangevinRule, "dt", "chunk_size")


# FermionHopRule extends ExchangeRule but requires a SpinOrbitalFermions hilbert
# space in its constructor and re-expands the clusters over the spin subsectors
# when `spin_symmetric=True`. The rule only stores the fully-expanded `clusters`
# (and `probabilities`), not the hilbert space, so we cannot use the automatic
# serialization. On deserialization we rebuild it with `spin_symmetric=False` (so
# the stored clusters are used as-is, without being expanded a second time). The
# constructor still requires a SpinOrbitalFermions instance for an `isinstance`
# check, but with `spin_symmetric=False` it is otherwise unused, so a minimal
# dummy hilbert is sufficient to reconstruct an identical rule.
from netket.sampler.rules.fermion_2nd import FermionHopRule


def serialize_FermionHopRule(rule):
    res = {"clusters": np.asarray(rule.clusters).tolist()}
    if rule.probabilities is not None:
        res["probabilities"] = np.asarray(rule.probabilities).tolist()
    return res


def deserialize_FermionHopRule(data):
    clusters = np.asarray(data["clusters"])
    n_orbitals = int(clusters.max()) + 1 if clusters.size else 1
    dummy_hilbert = SpinOrbitalFermions(n_orbitals)
    rule = FermionHopRule(
        dummy_hilbert, clusters=clusters.tolist(), spin_symmetric=False
    )
    if "probabilities" in data:
        rule = rule.replace(probabilities=jnp.asarray(data["probabilities"]))
    return rule


register_serialization(
    FermionHopRule, serialize_FermionHopRule, deserialize_FermionHopRule
)


# ---------------------------------------------------------------------------
# Group theory
# ---------------------------------------------------------------------------

from netket.graph.space_group import Translation, Permutation, TranslationGroup


def serialize_translation(t):
    if module_version("netket") >= (3, 18, 0):
        return {
            "inverse_permutation_array": t.inverse_permutation_array.tolist(),
            "displacement": t._vector.tolist(),
        }
    else:
        return {
            "permutation": t.permutation.wrapped.tolist(),
            "displacement": t._vector.tolist(),
        }


register_serialization(Translation, serialize_translation)


def serialize_permutation(t):
    if module_version("netket") >= (3, 18, 0):
        return {
            "inverse_permutation_array": t.inverse_permutation_array.tolist(),
            "name": t._name,
        }
    else:
        return {
            "permutation": t.permutation.wrapped.tolist(),
            "name": t._name,
        }


register_serialization(Permutation, serialize_permutation)


def serialize_translationgroup(tg):
    return {"lattice": tg.lattice, "axes": tg.axes}


def deserialize_translationgroup(obj):
    if "elems" in obj:
        # this was serialized with an old version of netket
        from netket.graph.space_group import PermutationGroup

        return PermutationGroup(**obj)
    else:
        return TranslationGroup(**obj)


register_serialization(
    TranslationGroup,
    serialize_translationgroup,
    deserialization_fun=deserialize_translationgroup,
)


# ---------------------------------------------------------------------------
# Model frameworks
# ---------------------------------------------------------------------------

from netket.utils.model_frameworks.nnx import NNXWrapper

register_automatic_serialization(NNXWrapper, "graphdef")


# ---------------------------------------------------------------------------
# Variational states
# ---------------------------------------------------------------------------

from netket.vqs import MCMixedState, MCState, FullSumState
from netket.jax.sharding import shard_along_axis


def _sort_numeric_string_keys(d):
    """Recursively sort dicts with numeric string keys into lists to restore
    the original structure that ``to_state_dict`` converted from lists to dicts.

    ``flax.serialization.to_state_dict`` converts lists to dicts with string
    keys (e.g. ``{'0': a, '1': b, ...}``).  When the number of entries >= 10,
    alphabetical iteration order (``'0','1','10','11',...,'2',...``) no longer
    matches the original numerical order, causing ``jax.tree.flatten`` to
    return leaves in the wrong order.  This helper restores the list form so
    that ``jax.tree.flatten`` produces leaves in the correct order.
    """
    if isinstance(d, dict):
        d = {k: _sort_numeric_string_keys(v) for k, v in d.items()}
        # If all keys are non-negative integer strings, convert to a list
        # sorted by the numeric value.
        if d and all(k.isdigit() for k in d.keys()):
            sorted_items = sorted(d.items(), key=lambda kv: int(kv[0]))
            return [v for _, v in sorted_items]
    elif isinstance(d, (list, tuple)):
        return type(d)(_sort_numeric_string_keys(v) for v in d)
    return d


def _unpack_variables(state_dict, obj):
    if "variables_structure" in obj:
        variables_sd = _sort_numeric_string_keys(state_dict["variables"])
        variables_flat, _ = jax.tree.flatten(variables_sd)
        variables = jax.tree.unflatten(obj["variables_structure"], variables_flat)
        del obj["variables_structure"]
    else:
        variables = state_dict["variables"]
    return variables


def _serialize_model_field(state):
    """Choose what to serialize for a variational state's model.

    By default we write ``state._model`` (the framework-native static model: a
    flax module, an nnx graphdef wrapper, an equinox static partition, ...),
    exactly as before.

    However, some frameworks wrap the user's model into an opaque static
    container (``flax.nnx`` -> graphdef, ``equinox`` -> static partition) that
    hides the original class. If a custom serializer has been registered for
    that original class, we instead serialize ``state.model`` -- the *unwrapped*
    model -- so that the registered serializer fires. This lets packages provide
    a relocatable serialization (e.g. bundling source/config) for their models
    even when netket would otherwise store a graphdef referencing the class by
    import path.

    Models whose concrete class has no registered serializer are completely
    unaffected: the check is on the class (no unwrap is triggered) and the
    returned object is ``state._model`` as before.
    """
    framework = getattr(state, "_model_framework", None)
    static_model = state._model
    if framework is not None:
        concrete_cls = framework.wrapped_model_class(static_model)
    else:
        concrete_cls = type(static_model)

    if has_custom_serializer(concrete_cls):
        # unwrap (e.g. nnx.merge / eqx.combine) so the registered serializer for
        # `concrete_cls` is dispatched on the real model instance.
        return state.model
    return static_model


def serialize_mcstate(
    state: MCState,
) -> dict:
    asset_manager = current_context().asset_manager

    # If saving sample cache, and the cache is there, save it.
    save_samples = (
        current_context().option("save_sample_cache") and state._samples is not None
    )

    state_dict = serialization.to_state_dict(state)
    if save_samples:
        # netket stores `_sampler_state_previous` to reproduce the cached samples
        # on reload; since we store the samples, keep the consistent current state.
        state_dict["sampler_state"] = serialization.to_state_dict(state.sampler_state)
    state_dict = jax.tree.map(_replicate, state_dict)
    variables_structure = jax.tree.structure(state.variables)
    asset_manager.write_msgpack("state.msgpack", state_dict)

    if save_samples:
        asset_manager.write_msgpack(
            "samples.msgpack", {"samples": _replicate(state._samples)}
        )

    return {
        "sampler": state.sampler,
        "model": _serialize_model_field(state),
        "variables_structure": variables_structure,
    }


def deserialize_vstate(
    cls,
    obj,
) -> MCState:
    asset_manager = current_context().asset_manager

    state_dict = asset_manager.read_msgpack("state.msgpack")
    variables = _unpack_variables(state_dict, obj)
    state = cls(**obj, variables=variables)
    state = serialization.from_state_dict(state, state_dict)

    # Self-describing: the samples cache is present iff it was saved with
    # `save_sample_cache=True`. The restored sampler state is the one consistent
    # with these samples (see `serialize_mcstate`).
    if asset_manager.has_asset("samples.msgpack"):
        samples = jnp.asarray(asset_manager.read_msgpack("samples.msgpack")["samples"])
        state._samples = shard_along_axis(samples, axis=0)

    return state


register_serialization(
    MCState,
    serialize_mcstate,
    partial(deserialize_vstate, MCState),
    options=[
        SaveOption(
            "save_sample_cache",
            bool,
            default=False,
            doc="Store the cached Monte-Carlo samples (`state._samples`) if present "
            "so they need not be regenerated after reload. **Does not change the samples "
            "obtained after reloading**. Just the speed!",
        ),
    ],
)


def serialize_mcmixedstate(state: MCMixedState) -> dict:
    asset_manager = current_context().asset_manager

    state_dict = serialization.to_state_dict(state)
    state_dict = jax.tree.map(_replicate, state_dict)
    asset_manager.write_msgpack("state.msgpack", state_dict)

    return {
        "sampler": state.sampler,
        "sampler_diag": state.diagonal.sampler,
        "model": _serialize_model_field(state),
    }


def deserialize_mcmixedstate(obj) -> MCMixedState:
    asset_manager = current_context().asset_manager

    state_dict = asset_manager.read_msgpack("state.msgpack")
    variables = _unpack_variables(state_dict, obj)
    state = MCMixedState(**obj, variables=variables)
    state = serialization.from_state_dict(state, state_dict)
    return state


register_serialization(MCMixedState, serialize_mcmixedstate, deserialize_mcmixedstate)


def serialize_fullsumstate(state: FullSumState, *, mixed_state: bool = False) -> dict:
    asset_manager = current_context().asset_manager

    state_dict = serialization.to_state_dict(state)
    state_dict = jax.tree.map(_replicate, state_dict)
    asset_manager.write_msgpack("state.msgpack", state_dict)

    if not mixed_state:
        hilbert = state.hilbert
    else:
        hilbert = state.hilbert.physical

    return {
        "hilbert": hilbert,
        "model": _serialize_model_field(state),
    }


register_serialization(
    FullSumState, serialize_fullsumstate, partial(deserialize_vstate, FullSumState)
)


# ---------------------------------------------------------------------------
# HashableArray
# ---------------------------------------------------------------------------

from netket.utils import HashableArray


def serialize_hashable_array(obj):
    asset_manager = current_context().asset_manager
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(obj))
    asset_manager.write_asset("array.npy", buffer.getvalue())
    return {}


def deserialize_hashable_array(obj):
    asset_manager = current_context().asset_manager
    array = np.load(io.BytesIO(asset_manager.read_asset("array.npy")))
    return HashableArray(array)


register_serialization(
    HashableArray,
    serialization_fun=serialize_hashable_array,
    deserialization_fun=deserialize_hashable_array,
)


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

from scipy.sparse import issparse, coo_matrix


def _pack_array(array):
    if isinstance(array, np.ndarray):
        return array
    elif issparse(array):
        array = array.tocoo()
        return {
            "_target_": "scipy.sparse.coo_matrix",
            "data": array.data,
            "row": array.row,
            "col": array.col,
            "shape": list(array.shape),
        }
    else:
        raise ValueError(f"Unsupported array type: {type(array)}")


def _unpack_array(array, dtype=None):
    if isinstance(array, np.ndarray):
        if dtype is not None:
            array = array.astype(dtype)
        return array
    elif isinstance(array, dict) and array.get("_target_") == "scipy.sparse.coo_matrix":
        return coo_matrix(
            (array["data"], (array["row"], array["col"])),
            shape=array["shape"],
            dtype=dtype,
        )


# LocalOperator
from netket.operator import LocalOperatorJax, LocalOperatorNumba


def serialize_LocalOperator(op):
    operators = [_pack_array(term) for term in op.operators]
    current_context().asset_manager.write_msgpack("operators.msgpack", operators)

    acting_on = [list(int(o) for o in ao) for ao in op.acting_on]

    return {
        "hilbert": op.hilbert,
        "acting_on": acting_on,
        "constants": op.constant.item(),
        "dtype": op.dtype,
    }


def deserialize_LocalOperator(cls, obj):
    operators = current_context().asset_manager.read_msgpack("operators.msgpack")
    operators = [_unpack_array(arr, dtype=obj["dtype"]) for arr in operators]

    return cls(
        hilbert=obj["hilbert"],
        operators=operators,
        acting_on=obj["acting_on"],
        constant=obj["constants"],
        dtype=obj["dtype"],
    )


register_serialization(
    LocalOperatorNumba,
    serialize_LocalOperator,
    partial(deserialize_LocalOperator, LocalOperatorNumba),
)
register_serialization(
    LocalOperatorJax,
    serialize_LocalOperator,
    partial(deserialize_LocalOperator, LocalOperatorJax),
)


# PauliStrings
from netket.operator import PauliStringsJax, PauliStringsNumba


def serialize_PauliStrings(op):
    ctx = current_context()
    asset_manager = ctx.asset_manager

    buffer = io.BytesIO()
    np.savez_compressed(buffer, operators=op.operators, weights=op.weights)
    asset_manager.write_asset("data.npz", buffer.getvalue())

    return {
        "hilbert": op.hilbert,
        "cutoff": op._cutoff,
        "dtype": op.dtype,
    }


def deserialize_PauliStrings(cls, obj):
    ctx = current_context()
    asset_manager = ctx.asset_manager

    data = np.load(io.BytesIO(asset_manager.read_asset("data.npz")))
    operators = data["operators"]
    weights = data["weights"]

    return cls(
        hilbert=obj["hilbert"],
        operators=operators,
        weights=weights,
        cutoff=obj["cutoff"],
        dtype=obj["dtype"],
    )


register_serialization(
    PauliStringsNumba,
    serialize_PauliStrings,
    partial(deserialize_PauliStrings, PauliStringsNumba),
)
register_serialization(
    PauliStringsJax,
    serialize_PauliStrings,
    partial(deserialize_PauliStrings, PauliStringsJax),
)


# Ising
from netket.operator import IsingJax, IsingNumba


def serialize_Ising(op):
    return {
        "hilbert": op.hilbert,
        "graph": op.edges.tolist(),
        "h": op.h.item(),
        "J": op.J.item(),
        "dtype": op.dtype,
    }


register_serialization(IsingNumba, serialize_Ising)
register_serialization(IsingJax, serialize_Ising)
