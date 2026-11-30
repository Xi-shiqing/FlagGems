#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/stack.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <cstdint>
#include <memory>

void launch_inplace_add(at::Tensor &dst, const at::Tensor &src);

namespace {
bool supported(const at::Tensor &dst, const at::Tensor &src, const at::Scalar &alpha) {
  if ((dst.scalar_type() != at::kFloat && dst.scalar_type() != at::kBFloat16) ||
      src.scalar_type() != dst.scalar_type() || !dst.is_cuda() || src.device() != dst.device() ||
      dst.layout() != at::kStrided || src.layout() != at::kStrided || dst.is_nested() || src.is_nested() ||
      dst.is_neg() || src.is_neg() || dst.has_names() || src.has_names() || dst.sizes() != src.sizes() ||
      !dst.is_contiguous() || !src.is_contiguous() || dst.numel() < 64 || dst.numel() > (1 << 21) ||
      alpha.isBoolean() || alpha.isComplex() || alpha.toDouble() != 1.0) {
    return false;
  }
  // Self-add is safe. Delegate partial overlaps to the previous implementation.
  const auto a = reinterpret_cast<uintptr_t>(dst.const_data_ptr());
  const auto b = reinterpret_cast<uintptr_t>(src.const_data_ptr());
  const auto bytes = static_cast<uintptr_t>(dst.numel() * dst.element_size());
  return a == b || (a < b ? b - a : a - b) >= bytes;
}

class InplaceAdd final : public c10::OperatorKernel {
 public:
  explicit InplaceAdd(const c10::OperatorHandle &op)
      : previous_(op.getComputedKernelForDispatchKey(c10::DispatchKey::CUDA)) {
  }

  void operator()(const c10::OperatorHandle &op, c10::DispatchKeySet keys, torch::jit::Stack *stack) {
    constexpr size_t num_args = 3;
    auto dst = torch::jit::peek(*stack, 0, num_args).toTensor();
    const auto &src = torch::jit::peek(*stack, 1, num_args).toTensor();
    const auto alpha = torch::jit::peek(*stack, 2, num_args).toScalar();
    if (!supported(dst, src, alpha)) {
      previous_.callBoxed(op, keys, stack);
      return;
    }
    launch_inplace_add(dst, src);
    torch::jit::drop(*stack, num_args);
    torch::jit::push(*stack, std::move(dst));
  }

 private:
  c10::SafeKernelFunction previous_;
};

class Registration {
 public:
  Registration()
      : lib_(std::make_unique<torch::Library>(
            torch::Library::IMPL, "aten", c10::DispatchKey::CUDA, __FILE__, __LINE__)) {
    auto op = c10::Dispatcher::singleton().findSchemaOrThrow("aten::add_", "Tensor");
    lib_->impl("add_.Tensor", torch::CppFunction::makeFromBoxedFunctor(std::make_unique<InplaceAdd>(op)));
  }

  void destroy() {
    lib_.reset();
  }

 private:
  std::unique_ptr<torch::Library> lib_;
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  pybind11::class_<Registration>(module, "Registration")
      .def(pybind11::init<>())
      .def("destroy", &Registration::destroy);
}
