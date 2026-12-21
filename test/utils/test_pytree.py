import warnings
from typing import Generic, TypeVar

import numpy as np

import jax
import jax.numpy as jnp
import pytest
from flax import serialization

from netket.utils.struct import Pytree, dataclass, field, static_field, property_cached
from netket.utils.struct.pytree_serialization_sharding import (
    from_flax_state_dict_sharding_relaxed,
)


class TestPytree:
    def test_attribute_error(self):
        class Foo(Pytree):
            x: int = static_field()

            def __init__(self, y) -> None:
                self.x = 2
                self.y = y

        with pytest.raises(AttributeError):
            Foo(y=3)

        class Foo(Pytree, dynamic_nodes=True):
            x: int = static_field()

            def __init__(self, y) -> None:
                self.x = 2
                self.y = y

        Foo(y=3)

    def test_imm(self):
        class Foo(Pytree):
            x: int = static_field()
            y: int

            def __init__(self, y) -> None:
                self.x = 2
                self.y = y

        pytree = Foo(y=3)

        leaves = jax.tree_util.tree_leaves(pytree)
        assert leaves == [3]

        pytree = jax.tree_util.tree_map(lambda x: x * 2, pytree)
        assert pytree.x == 2
        assert pytree.y == 6

        pytree = pytree.replace(x=3)
        assert pytree.x == 3
        assert pytree.y == 6

        with pytest.raises(
            AttributeError, match="is immutable, trying to update field"
        ):
            pytree.x = 4

    def test_immutable_pytree_dataclass(self):
        @dataclass(_frozen=True)
        class Foo(Pytree):
            y: int = field()
            x: int = static_field(default=2)

        pytree = Foo(y=3)

        leaves = jax.tree_util.tree_leaves(pytree)
        assert leaves == [3]

        pytree = jax.tree_util.tree_map(lambda x: x * 2, pytree)
        assert pytree.x == 2
        assert pytree.y == 6

        pytree = pytree.replace(x=3)
        assert pytree.x == 3
        assert pytree.y == 6

        with pytest.raises(AttributeError):
            pytree.x = 4

    def test_jit(self):
        class Foo(Pytree):
            a: int
            b: int = static_field()

            def __init__(self, a, b):
                self.a = a
                self.b = b

        module = Foo(a=1, b=2)

        @jax.jit
        def f(m: Foo):
            return m.a + m.b

        assert f(module) == 3

    def test_flax_serialization(self):
        class Bar(Pytree, dynamic_nodes=True):
            a: int = static_field()

            def __init__(self, a, b):
                self.a = a
                self.b = b

        class Foo(Pytree):
            bar: Bar
            c: int
            d: int = static_field()

            def __init__(self, bar, c, d):
                self.bar = bar
                self.c = c
                self.d = d

        foo: Foo = Foo(bar=Bar(a=1, b=2), c=3, d=4)

        state_dict = serialization.to_state_dict(foo)

        assert state_dict == {
            "bar": {
                "b": 2,
            },
            "c": 3,
        }

        state_dict["bar"]["b"] = 5

        foo = serialization.from_state_dict(foo, state_dict)

        assert foo.bar.b == 5

        del state_dict["bar"]["b"]

        with pytest.raises(ValueError, match="Missing field"):
            serialization.from_state_dict(foo, state_dict)

        state_dict["bar"]["b"] = 5

        # add unknown field
        state_dict["x"] = 6

        with pytest.raises(ValueError, match="Unknown field"):
            serialization.from_state_dict(foo, state_dict)

    def test_generics(self):
        T = TypeVar("T")

        class MyClass(Pytree, Generic[T]):
            def __init__(self, x: T):
                self.x = x

        MyClass[int]

    def test_key_paths(self):
        class Bar(Pytree):
            a: int = 1
            b: int = static_field(default=2)

            def __init__(self, a=1, b=2):
                self.a = a
                self.b = b

        class Foo(Pytree):
            x: int = 2
            y: int = static_field(default=1)
            z: Bar = field(default_factory=Bar)

            def __init__(self, x=3, y=4, z=None):
                self.x = x
                self.y = y
                if z is None:
                    z = Bar()
                self.z = z

        foo = Foo()

        path_values, treedef = jax.tree_util.tree_flatten_with_path(foo)
        path_values = [(list(map(str, path)), value) for path, value in path_values]

        assert path_values[0] == ([".x"], 3)
        assert path_values[1] == ([".z", ".a"], 1)

    def test_setter_attribute_allowed(self):
        n = None

        class SetterDescriptor:
            def __set__(self, _, value):
                nonlocal n
                n = value

        class Foo(Pytree):
            x = SetterDescriptor()

        foo = Foo()
        foo.x = 1

        assert n == 1

    def test_replace_unknown_fields_error(self):
        class Foo(Pytree):
            pass

        with pytest.raises(ValueError, match="Trying to replace unknown fields"):
            Foo().replace(y=1)

    def test_dataclass_inheritance(self):
        @dataclass
        class A(Pytree):
            a: int = 1
            b: int = static_field(default=2)

        @dataclass
        class B(A):
            c: int = 3

        pytree = B()
        leaves = jax.tree_util.tree_leaves(pytree)
        assert leaves == [1, 3]

    def test_pytree_with_new(self):
        class A(Pytree):
            a: int

            def __init__(self, a):
                self.a = a

            def __new__(cls, a):
                return super().__new__(cls)

        pytree = A(a=1)

        pytree = jax.tree_util.tree_map(lambda x: x * 2, pytree)

    @pytest.mark.parametrize("dynamic_nodes", [True, False])
    def test_deterministic_order(self, dynamic_nodes):
        class A(Pytree, dynamic_nodes=dynamic_nodes):
            if not dynamic_nodes:
                a: int
                b: int

            def __init__(self, order: bool):
                if order:
                    self.a = 1
                    self.b = 2
                else:
                    self.b = 2
                    self.a = 1

        p1 = A(order=True)
        p2 = A(order=False)

        leaves1 = jax.tree_util.tree_leaves(p1)
        leaves2 = jax.tree_util.tree_leaves(p2)

        assert leaves1 == leaves2

    def test_default(self):
        class Foo(Pytree):
            a: int
            b: int = static_field(default=2)
            c: int = static_field(default_factory=lambda: "ciao")

            def __init__(self, a, b=None):
                self.a = a
                if b is not None:
                    self.b = b

        module = Foo(a=1)
        assert module.a == 1
        assert module.b == 2
        assert module.c == "ciao"

        module = Foo(a=1, b=3)
        assert module.a == 1
        assert module.b == 3
        assert module.c == "ciao"

        @jax.jit
        def f(m: Foo):
            return m.a + m.b

        assert f(module) == 4


class TestMutablePytree:
    def test_pytree(self):
        class Foo(Pytree, mutable=True):
            x: int = static_field()
            y: int

            def __init__(self, y) -> None:
                self.x = 2
                self.y = y

        pytree = Foo(y=3)

        leaves = jax.tree_util.tree_leaves(pytree)
        assert leaves == [3]

        pytree = jax.tree_util.tree_map(lambda x: x * 2, pytree)
        assert pytree.x == 2
        assert pytree.y == 6

        pytree = pytree.replace(x=3)
        assert pytree.x == 3
        assert pytree.y == 6

        # test mutation
        pytree.x = 4
        assert pytree.x == 4

    @pytest.mark.parametrize("dynamic_nodes", [True, False])
    def test_no_new_fields_after_init(self, dynamic_nodes):
        class Foo(Pytree, mutable=True, dynamic_nodes=dynamic_nodes):
            x: int = static_field()

            def __init__(self, x):
                self.x = x

        foo = Foo(x=1)
        foo.x = 2

        with pytest.raises(AttributeError, match=r"Cannot add new fields to"):
            foo.y = 2

    def test_pytree_dataclass(self):
        with pytest.raises(TypeError):

            @dataclass
            class _Foo(Pytree, mutable=True):
                y: int = field()
                x: int = static_field(default=2)

        @dataclass(_frozen=False)
        class Foo(Pytree, mutable=True):
            y: int = field()
            x: int = static_field(default=2)

        pytree: Foo = Foo(y=3)

        leaves = jax.tree_util.tree_leaves(pytree)
        assert leaves == [3]

        pytree = jax.tree_util.tree_map(lambda x: x * 2, pytree)
        assert pytree.x == 2
        assert pytree.y == 6

        pytree = pytree.replace(x=3)
        assert pytree.x == 3
        assert pytree.y == 6

        # test mutation
        pytree.x = 4
        assert pytree.x == 4

    def test_dataclass_inheritance(self):
        class A(Pytree):
            y: int = field()
            x: int = static_field(default=2)

            def __init__(self, x, y):
                self.x = x
                self.y = y

        @dataclass
        class B(A):
            z: int

        b = B(1, 2, z=5)

        assert b.x == 1
        assert b.y == 2
        assert b.z == 5

        assert jax.tree_util.tree_leaves(b) == [2, 5]

        # pre init and post init are not supported when inheriting from a Pytree
        with pytest.raises(TypeError, match="__pre_init__"):

            @dataclass
            class C(A):
                z: int

                def __pre_init__(self, x, y, kk):
                    args, kwargs = super().__pre_init__(x, y)
                    kwargs["z"] = kk
                    return args, kwargs

        with pytest.raises(TypeError, match="__post_init__"):

            @dataclass
            class D(A):
                z: int

                def __post_init__(self):
                    pass

    def test_field_ignore(self):
        """Test that field(pytree_ignore=True) drops fields from pytree flattening"""

        class ClassWithIgnoredField(Pytree):
            a: int
            b: int = field(pytree_node=False, pytree_ignore=True)

            def __init__(self, a, b):
                self.a = a
                self.b = b

        obj = ClassWithIgnoredField(1, 2)
        flat, struct = jax.tree_util.tree_flatten(obj)

        # Only 'a' should be in flat since 'b' is ignored
        assert flat == [1]
        assert obj.b == 2  # but 'b' is still accessible

        # Structure should be same as empty object
        empty_obj = ClassWithIgnoredField(0, 0)
        empty_flat, empty_struct = jax.tree_util.tree_flatten(empty_obj)
        assert struct == empty_struct

    def test_property_cached_ignore(self):
        """Test that property_cached(pytree_ignore=True) drops cached values from pytree flattening"""

        class ClassWithCachedProperty(Pytree):
            a: int

            def __init__(self, a):
                self.a = a

            @property_cached(pytree_ignore=True)
            def cached_property(self) -> int:
                return self.a * 2

        obj = ClassWithCachedProperty(5)
        # Access the property to ensure it's cached
        assert obj.cached_property == 10
        # Verify the cache exists
        assert getattr(obj, "__cached_property_cache") == 10

        flat, struct = jax.tree_util.tree_flatten(obj)

        # Only 'a' should be in flat since cached_property is ignored
        assert flat == [5]
        assert obj.cached_property == 10  # but cached property is still accessible

        # Structure should be same as uncached object
        uncached_obj = ClassWithCachedProperty(0)
        uncached_flat, uncached_struct = jax.tree_util.tree_flatten(uncached_obj)
        assert struct == uncached_struct


def test_serialize_unwraps_keys():
    @dataclass
    class TreeWithKey(Pytree):
        a: jax.Array
        b: jax.Array

    obj = TreeWithKey(jax.random.key(1), jax.random.PRNGKey(2))

    bts = serialization.to_bytes(obj)

    obj_target = TreeWithKey(jax.random.key(0), jax.random.PRNGKey(2))
    obj_load = serialization.from_bytes(obj_target, bts)
    assert jnp.issubdtype(obj_load.a.dtype, jax.dtypes.prng_key)
    assert np.all(jax.random.key_data(obj.a) == jax.random.key_data(obj_load.a))
    assert not jnp.issubdtype(obj_load.b.dtype, jax.dtypes.prng_key)
    assert np.all(obj.b == obj_load.b)


@pytest.mark.skipif(jax.process_count() > 1, reason="warning only emitted on process 0")
@pytest.mark.parametrize("serialized_shape", [(2, 2), (0, 2)])
def test_relaxed_deserialization_warns_when_discarding(serialized_shape):
    target = jnp.zeros((4, 2))
    serialized = jnp.ones(serialized_shape)

    with pytest.warns(UserWarning, match="keep the target data unchanged"):
        result = from_flax_state_dict_sharding_relaxed(
            target, serialized, name="sigma", ignore_errors=True
        )

    assert np.array_equal(result, target)


def test_relaxed_deserialization_no_warning_on_exact_size():
    target = jnp.zeros((2, 2))
    serialized = jnp.ones((2, 2))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = from_flax_state_dict_sharding_relaxed(
            target, serialized, name="sigma", ignore_errors=True
        )

    assert caught == []
    assert np.array_equal(result, serialized)


@pytest.mark.skipif(jax.process_count() > 1, reason="warning only emitted on process 0")
def test_relaxed_deserialization_truncation_warns_once():
    target = jnp.zeros((2, 2))
    serialized = jnp.ones((4, 2))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = from_flax_state_dict_sharding_relaxed(
            target, serialized, name="sigma", ignore_errors=True
        )

    assert len(caught) == 1
    assert "ignoring the extra data" in str(caught[0].message)
    assert np.array_equal(result, serialized[:2])


@pytest.mark.skipif(jax.process_count() > 1, reason="fakes the process index")
def test_relaxed_deserialization_no_warning_on_nonzero_process(monkeypatch):
    # The warning is guarded by process_index() == 0, mirroring the
    # truncation warning, so only one process warns in multi-process runs.
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    target = jnp.zeros((4, 2))
    serialized = jnp.ones((2, 2))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = from_flax_state_dict_sharding_relaxed(
            target, serialized, name="sigma", ignore_errors=True
        )

    assert caught == []
    assert np.array_equal(result, target)
