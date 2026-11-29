# Copyright 2026 FlagOS Contributors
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

import logging

import torch

from flag_gems.ops._gather_sparse_backward import _gather_sparse_backward
from flag_gems.ops.copy import copy_
from flag_gems.ops.gather import gather as _generic_gather
from flag_gems.ops.gather import gather_backward as _generic_gather_backward
from flag_gems.ops.scatter import scatter_
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


def gather(inp, dim, index, out=None, sparse_grad=False):
    if inp.dtype != torch.bfloat16:
        return _generic_gather(inp, dim, index, out, sparse_grad)
    if index.numel() == 0:
        return (
            torch.empty_like(index, dtype=inp.dtype, device=inp.device)
            if out is None
            else out
        )

    # PyTorch treats scalar tensors as length-one vectors for gather indexing.
    if inp.ndim == 0:
        inp = inp.reshape(1)
    if index.ndim == 0:
        kernel_out = out.reshape(1) if out is not None else None
        result = _generic_gather(inp, dim, index.reshape(1), kernel_out, sparse_grad)
        return result.reshape(())
    return _generic_gather(inp, dim, index, out, sparse_grad)


def gather_backward(grad, self, dim, index, sparse_grad):
    logger.debug("GEMS_THEAD GATHER_BACKWARD")
    if grad.dtype != torch.bfloat16:
        return _generic_gather_backward(grad, self, dim, index, sparse_grad)

    if sparse_grad:
        return _gather_sparse_backward(self, dim, index, grad)
    if index.numel() == 0:
        return grad.new_zeros(self.shape)
    if index.ndim == 0:
        index = index.reshape(1)
        grad = grad.reshape(1)

    # The scatter kernel promotes each gradient value to its destination dtype.
    # Keep the index and gradient strides, then round the accumulated result once.
    shape = self.shape if self.ndim else (1,)
    with torch_device_fn.device(grad.device):
        accum = grad.new_zeros(shape, dtype=torch.float32)
        scatter_(accum, dim, index, grad, reduce="add")
        result = torch.empty_like(accum, dtype=grad.dtype)
        copy_(result, accum)
        return result if self.ndim else result.reshape(())
