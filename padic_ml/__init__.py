# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""padic_ml: continuous p-adic optimization on Berkovich spaces."""

from padic_ml import _array
from padic_ml import _movement
from padic_ml import _tangent
from padic_ml import losses
from padic_ml import ops
from padic_ml import optimizers

__version__ = '0.1'

Domain = _movement.Domain
PArray = _array.PArray
PInfo = _array.PInfo
Slopes = _tangent.Slopes
array = _array.array
asarray = _array.asarray
grad = _tangent.grad
pinfo = _array.pinfo
value_and_grad = _tangent.value_and_grad

# Array and p-adic ops live at the top level, matching jax.numpy; ops stays
# off __all__ until the module is renamed to _ops.
absolute = ops.absolute
add = ops.add
concatenate = ops.concatenate
ispadic = ops.ispadic
matmul = ops.matmul
multiply = ops.multiply
negative = ops.negative
power = ops.power
reshape = ops.reshape
stack = ops.stack
subtract = ops.subtract
sum = ops.sum  # pylint: disable=redefined-builtin
to_expansion = ops.to_expansion
transpose = ops.transpose
where = ops.where

__all__ = [
    'Domain',
    'PArray',
    'PInfo',
    'Slopes',
    'absolute',
    'add',
    'array',
    'asarray',
    'concatenate',
    'grad',
    'ispadic',
    'losses',
    'matmul',
    'multiply',
    'negative',
    'optimizers',
    'pinfo',
    'power',
    'reshape',
    'stack',
    'subtract',
    'sum',
    'to_expansion',
    'transpose',
    'value_and_grad',
    'where',
]
