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


from ._adaptive_avg_pool3d_backward import _adaptive_avg_pool3d_backward
from ._conv_depthwise2d import _conv_depthwise2d
from ._flash_attention_forward import _flash_attention_forward
from ._resize_output_ import _resize_output_
from ._scaled_dot_product_fused_attention_overrideable import (
    _scaled_dot_product_fused_attention_overrideable,
)
from ._unsafe_masked_index_put_accumulate import _unsafe_masked_index_put_accumulate
from ._upsample_nearest_exact2d_backward import _upsample_nearest_exact2d_backward
from .adaptive_max_pool2d_backward import adaptive_max_pool2d_backward
from .adaptive_max_pool3d_backward import adaptive_max_pool3d_backward
from .add import add
from .addmm import addmm, addmm_out
from .addmm_ import addmm_
from .addmv_ import addmv_
from .as_strided_scatter import as_strided_scatter
from .baddbmm import baddbmm, baddbmm_out
from .baddbmm_ import baddbmm_
from .bmm import bmm, bmm_out
from .cdist import _cdist_backward, _cdist_forward, cdist
from .cholesky_inverse import cholesky_inverse
from .clone import clone
from .compute_linear_combination import _compute_linear_combination
from .conv_tbc_backward import conv_tbc_backward
from .conv_transpose1d import conv_transpose1d, conv_transpose1d_output_size
from .conv_transpose3d import conv_transpose3d
from .cross_attention import cross_attention
from .cudnn_batch_norm_backward import cudnn_batch_norm_backward, make_3d_for_bn
from .cudnn_convolution import cudnn_convolution
from .diagonal_scatter import diagonal_scatter
from .div import true_divide, true_divide_out
from .embedding_dense_backward import embedding_dense_backward
from .erfc import erfc
from .fill import fill_scalar_
from .fractional_max_pool2d_backward import fractional_max_pool2d_backward
from .fused_rms_norm_backward import _fused_rms_norm_backward
from .gather import gather, gather_backward
from .gcd_ import gcd, gcd_
from .greater_ import greater_
from .grid_sampler_3d_backward import grid_sampler_3d_backward
from .gru import gru
from .igamma import igamma
from .index import index
from .index_copy_ import index_copy, index_copy_
from .lcm import lcm, lcm_
from .linalg_cholesky import linalg_cholesky
from .linalg_det import _linalg_det, _linalg_det_autograd, linalg_det
from .linalg_lu_factor_ex import (
    linalg_lu_factor_ex,
    linalg_lu_factor_ex_autograd,
    linalg_lu_factor_ex_out,
)
from .linalg_matrix_power import linalg_matrix_power, linalg_matrix_power_out
from .linalg_svd import _linalg_svd, linalg_svd
from .linalg_svdvals import linalg_svdvals
from .linear import linear
from .linear_autocast import linear_autocast
from .linear_backward import linear_backward
from .log_normal_ import log_normal_, log_normal_heur_block, log_normal_heur_num_warps
from .log_sigmoid_backward import log_sigmoid_backward, log_sigmoid_backward_out
from .matmul_bias_activation import matmul_bias_activation
from .max_pool3d_with_indices_backward import max_pool3d_with_indices_backward
from .mm import mm, mm_out
from .mm_w8a8_int8 import mm_w8a8_int8, mm_w8a8_int8_out
from .mul import mul
from .mv import mv
from .mvlgamma import mvlgamma
from .native_layer_norm import native_layer_norm
from .nll_loss_backward import nll_loss_backward
from .nonzero import nonzero
from .nonzero_numpy import nonzero_numpy
from .nuclear_norm import nuclear_norm
from .poisson_nll_loss import poisson_nll_loss
from .quantized_lstm import quantized_lstm
from .reflection_pad3d_backward import reflection_pad3d_backward
from .renorm import renorm, renorm_
from .repeat import repeat
from .replication_pad2d import replication_pad2d
from .replication_pad3d_backward import replication_pad3d_backward
from .rms_norm_w8a16_fp8 import rms_norm_w8a16_fp8
from .router_gemm import router_gemm
from .scatter_reduce_ import scatter_reduce, scatter_reduce_, scatter_reduce_out
from .sdpa_math import _scaled_dot_product_attention_math
from .sigmoid import sigmoid, sigmoid_
from .silu import silu, silu_, silu_backward
from .softmax import softmax, softmax_backward, softmax_backward_out, softmax_out
from .softplus_backward import softplus_backward
from .sort import sort, sort_stable
from .special_chebyshev_polynomial_t import special_chebyshev_polynomial_t
from .special_chebyshev_polynomial_u import special_chebyshev_polynomial_u
from .special_chebyshev_polynomial_w import (
    special_chebyshev_polynomial_w,
    special_chebyshev_polynomial_w_out,
)
from .special_erfc import special_erfc
from .special_erfinv import special_erfinv, special_erfinv_, special_erfinv_out
from .special_gammainc import special_gammainc
from .special_gammaln import special_gammaln
from .special_gammaln_out import special_gammaln_out
from .special_hermite_polynomial_h import (
    special_hermite_polynomial_h,
    special_hermite_polynomial_h_tensor_tensor,
)
from .special_legendre_polynomial_p import special_legendre_polynomial_p
from .special_multigammaln import special_multigammaln
from .special_round import special_round
from .special_round_out import special_round_out
from .special_shifted_chebyshev_polynomial_w import (
    special_shifted_chebyshev_polynomial_w,
)
from .sum import sum_dim
from .tile import tile
from .to import to_copy
from .topk_w8a16_fp8 import topk_w8a16_fp8
from .triangular_solve import triangular_solve, triangular_solve_out
from .unbind_copy import unbind_copy
from .unique_dim import unique_dim
from .upsample_lanczos2d_aa_vec import _upsample_lanczos2d_aa_vec

__all__ = [
    "_adaptive_avg_pool3d_backward",
    "_cdist_backward",
    "_cdist_forward",
    "_compute_linear_combination",
    "_conv_depthwise2d",
    "_flash_attention_forward",
    "_fused_rms_norm_backward",
    "_linalg_det",
    "_linalg_det_autograd",
    "_linalg_svd",
    "_resize_output_",
    "_scaled_dot_product_attention_math",
    "_scaled_dot_product_fused_attention_overrideable",
    "_unsafe_masked_index_put_accumulate",
    "_upsample_lanczos2d_aa_vec",
    "_upsample_nearest_exact2d_backward",
    "adaptive_max_pool2d_backward",
    "adaptive_max_pool3d_backward",
    "add",
    "addmm",
    "addmm_",
    "addmm_out",
    "addmv_",
    "as_strided_scatter",
    "baddbmm",
    "baddbmm_",
    "baddbmm_out",
    "bmm",
    "bmm_out",
    "cdist",
    "cholesky_inverse",
    "clone",
    "conv_tbc_backward",
    "conv_transpose1d",
    "conv_transpose1d_output_size",
    "conv_transpose3d",
    "cross_attention",
    "cudnn_batch_norm_backward",
    "cudnn_convolution",
    "diagonal_scatter",
    "embedding_dense_backward",
    "erfc",
    "fill_scalar_",
    "fractional_max_pool2d_backward",
    "gather",
    "gather_backward",
    "gcd",
    "gcd_",
    "greater_",
    "grid_sampler_3d_backward",
    "gru",
    "igamma",
    "index",
    "index_copy",
    "index_copy_",
    "lcm",
    "lcm_",
    "linalg_cholesky",
    "linalg_det",
    "linalg_lu_factor_ex",
    "linalg_lu_factor_ex_autograd",
    "linalg_lu_factor_ex_out",
    "linalg_matrix_power",
    "linalg_matrix_power_out",
    "linalg_svd",
    "linalg_svdvals",
    "linear",
    "linear_autocast",
    "linear_backward",
    "log_normal_",
    "log_normal_heur_block",
    "log_normal_heur_num_warps",
    "log_sigmoid_backward",
    "log_sigmoid_backward_out",
    "make_3d_for_bn",
    "matmul_bias_activation",
    "max_pool3d_with_indices_backward",
    "mm",
    "mm_out",
    "mm_w8a8_int8",
    "mm_w8a8_int8_out",
    "mul",
    "mv",
    "mvlgamma",
    "native_layer_norm",
    "nll_loss_backward",
    "nonzero",
    "nonzero_numpy",
    "nuclear_norm",
    "poisson_nll_loss",
    "quantized_lstm",
    "reflection_pad3d_backward",
    "renorm",
    "renorm_",
    "repeat",
    "replication_pad2d",
    "replication_pad3d_backward",
    "rms_norm_w8a16_fp8",
    "router_gemm",
    "scatter_reduce",
    "scatter_reduce_",
    "scatter_reduce_out",
    "sigmoid",
    "sigmoid_",
    "silu",
    "silu_",
    "silu_backward",
    "softmax",
    "softmax_backward",
    "softmax_backward_out",
    "softmax_out",
    "softplus_backward",
    "sort",
    "sort_stable",
    "special_chebyshev_polynomial_t",
    "special_chebyshev_polynomial_u",
    "special_chebyshev_polynomial_w",
    "special_chebyshev_polynomial_w_out",
    "special_erfc",
    "special_erfinv",
    "special_erfinv_",
    "special_erfinv_out",
    "special_gammainc",
    "special_gammaln",
    "special_gammaln_out",
    "special_hermite_polynomial_h",
    "special_hermite_polynomial_h_tensor_tensor",
    "special_legendre_polynomial_p",
    "special_multigammaln",
    "special_round",
    "special_round_out",
    "special_shifted_chebyshev_polynomial_w",
    "sum_dim",
    "tile",
    "to_copy",
    "topk_w8a16_fp8",
    "triangular_solve",
    "triangular_solve_out",
    "true_divide",
    "true_divide_out",
    "unbind_copy",
    "unique_dim",
]
