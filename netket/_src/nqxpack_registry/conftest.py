# Prevent pytest from collecting the nqxpack_registry modules.
# These modules import nqxpack, which is an optional dependency not installed
# in the test/doctest environment. They are loaded via the nqxpack_registry
# entry point only when nqxpack is installed.
collect_ignore = ["__init__.py", "serialization.py"]
