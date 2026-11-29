# Copyright 2026, The FlagOS Contributors.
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
#
import logging

import torch

from flag_gems.ops._linalg_svd import _linalg_svd as _generic_linalg_svd_internal
from flag_gems.ops.linalg_svd import linalg_svd as _generic_linalg_svd

logger = logging.getLogger(__name__)


def _linalg_svd(A, full_matrices=False, compute_uv=True, *, driver=None):
    if A.dtype != torch.bfloat16:
        return _generic_linalg_svd_internal(A, full_matrices, compute_uv, driver=driver)

    logger.debug("GEMS_THEAD _LINALG_SVD BF16")
    with torch.autocast(device_type=A.device.type, enabled=False):
        factors = _generic_linalg_svd_internal(
            A.float(), full_matrices, compute_uv, driver=driver
        )
    return tuple(factor.to(A.dtype) for factor in factors)


def linalg_svd(A, full_matrices=True, *, driver=None):
    if A.dtype != torch.bfloat16:
        return _generic_linalg_svd(A, full_matrices, driver=driver)

    logger.debug("GEMS_THEAD LINALG_SVD BF16")
    # ATen's internal entry attaches the SVD backward to the FP32 factors.
    with torch.autocast(device_type=A.device.type, enabled=False):
        factors = torch.ops.aten._linalg_svd.default(
            A.float(), full_matrices, True, driver=driver
        )
    return tuple(factor.to(A.dtype) for factor in factors)
