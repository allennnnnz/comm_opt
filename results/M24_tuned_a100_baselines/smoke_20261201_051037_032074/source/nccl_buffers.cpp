#include <torch/extension.h>

#include <dlfcn.h>
#include <nccl.h>

#include <memory>
#include <string>

// Allocate and free using the exact library that owns the communication window.
at::Tensor allocate_registered_buffer(const std::string& path, int64_t numel,
                                      int64_t device) {
  TORCH_CHECK(numel > 0, "NCCL allocation must be nonempty");
  auto lib = std::shared_ptr<void>(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL),
                                   [](void* handle) { if (handle) dlclose(handle); });
  TORCH_CHECK(lib, "could not open NCCL library ", path, ": ", dlerror());
  auto alloc = reinterpret_cast<decltype(&ncclMemAlloc)>(dlsym(lib.get(), "ncclMemAlloc"));
  auto release = reinterpret_cast<decltype(&ncclMemFree)>(dlsym(lib.get(), "ncclMemFree"));
  TORCH_CHECK(alloc && release, "NCCL library lacks memory registration allocation symbols ", path);
  void* storage = nullptr;
  auto status = alloc(&storage, numel * sizeof(at::BFloat16));
  TORCH_CHECK(status == ncclSuccess && storage, "ncclMemAlloc failed with code ", status);
  auto release_storage = [lib, release](void* ptr) { release(ptr); };
  return at::from_blob(storage, {numel}, std::move(release_storage),
                       at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA, device));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("allocate", &allocate_registered_buffer);
}
