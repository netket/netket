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

"""
NQXPack serialization registry for NetKet types.

This module is loaded by nqxpack through the ``nqxpack_registry`` entry point.
Importing it registers serializers for all NetKet types (Hilbert spaces,
samplers, operators, variational states, ...) with nqxpack.
"""

__test__ = False  # Prevent pytest from collecting this module for doctests

from netket._src.nqxpack_registry import serialization  # noqa: F401
