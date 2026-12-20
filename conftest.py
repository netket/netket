# Root-level pytest configuration.
# Prevent collection of the nqxpack_registry directory during doctest runs.
# These modules import nqxpack, which is an optional dependency not installed
# in the test environment. They are loaded via the nqxpack_registry entry
# point only when nqxpack is installed.
collect_ignore_glob = ["netket/_src/nqxpack_registry/*"]
