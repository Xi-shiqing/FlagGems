#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
template <typename T, int Width> struct alignas(sizeof(T) * Width) Packet {
  T values[Width];
};

__device__ float add(float a, float b) { return a + b; }

__device__ __nv_bfloat16 add(__nv_bfloat16 a, __nv_bfloat16 b) {
  return __float2bfloat16_rn(__bfloat162float(a) + __bfloat162float(b));
}

template <typename T, int Width>
__global__ void inplace_add_vectors(T *dst, const T *src, int size) {
  const int lane = blockIdx.x * blockDim.x + threadIdx.x;
  const int packets = size / Width;
  if (lane < packets) {
    auto x = reinterpret_cast<const Packet<T, Width> *>(dst)[lane];
    const auto y = reinterpret_cast<const Packet<T, Width> *>(src)[lane];
#pragma unroll
    for (int i = 0; i < Width; ++i) {
      x.values[i] = add(x.values[i], y.values[i]);
    }
    reinterpret_cast<Packet<T, Width> *>(dst)[lane] = x;
  }
  if (lane < size % Width) {
    const int offset = packets * Width + lane;
    dst[offset] = add(dst[offset], src[offset]);
  }
}

template <typename T, int Width>
void launch(T *dst, const T *src, int size, cudaStream_t stream) {
  constexpr int threads = 128;
  const int packets = (size + Width - 1) / Width;
  const int blocks = (packets + threads - 1) / threads;
  inplace_add_vectors<T, Width><<<blocks, threads, 0, stream>>>(dst, src, size);
}

template <typename T>
void launch_aligned(T *dst, const T *src, int size, cudaStream_t stream) {
  const auto addresses = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
  if (sizeof(T) == 2 && addresses % (8 * sizeof(T)) == 0) {
    launch<T, 8>(dst, src, size, stream);
  } else if (addresses % (4 * sizeof(T)) == 0) {
    launch<T, 4>(dst, src, size, stream);
  } else if (addresses % (2 * sizeof(T)) == 0) {
    launch<T, 2>(dst, src, size, stream);
  } else {
    launch<T, 1>(dst, src, size, stream);
  }
}
} // namespace

void launch_inplace_add(at::Tensor &dst, const at::Tensor &src) {
  const c10::cuda::CUDAGuard guard(dst.device());
  const auto stream = at::cuda::getCurrentCUDAStream(dst.get_device()).stream();
  const int size = static_cast<int>(dst.numel());
  if (dst.scalar_type() == at::kFloat) {
    launch_aligned(dst.mutable_data_ptr<float>(), src.const_data_ptr<float>(), size, stream);
  } else {
    launch_aligned(reinterpret_cast<__nv_bfloat16 *>(dst.mutable_data_ptr<at::BFloat16>()),
                   reinterpret_cast<const __nv_bfloat16 *>(src.const_data_ptr<at::BFloat16>()),
                   size, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
