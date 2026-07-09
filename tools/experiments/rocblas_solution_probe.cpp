#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocblas/internal/rocblas-beta.h>

namespace {

void check_hip(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s failed: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

void check_rocblas(rocblas_status status, const char* what) {
  if (status != rocblas_status_success) {
    std::fprintf(stderr, "%s failed: rocblas_status=%d\n", what,
                 static_cast<int>(status));
    std::exit(1);
  }
}

void* alloc_bytes(size_t bytes) {
  void* ptr = nullptr;
  check_hip(hipMalloc(&ptr, bytes), "hipMalloc");
  check_hip(hipMemset(ptr, 0, bytes), "hipMemset");
  return ptr;
}

void probe_shape(rocblas_handle handle, int m, int n, int k) {
  constexpr size_t bf16_size = 2;
  const int lda = k;
  const int ldb = k;
  const int ldc = m;
  const int ldd = m;

  void* a = alloc_bytes(static_cast<size_t>(lda) * m * bf16_size);
  void* b = alloc_bytes(static_cast<size_t>(ldb) * n * bf16_size);
  void* c = alloc_bytes(static_cast<size_t>(ldc) * n * bf16_size);
  void* d = c;

  float alpha = 1.0f;
  float beta = 0.0f;
  rocblas_int list_size = 0;
  check_rocblas(
      rocblas_gemm_ex_get_solutions(
          handle, rocblas_operation_transpose, rocblas_operation_none, m, n, k,
          &alpha, a, rocblas_datatype_bf16_r, lda, b,
          rocblas_datatype_bf16_r, ldb, &beta, c, rocblas_datatype_bf16_r, ldc,
          d, rocblas_datatype_bf16_r, ldd, rocblas_datatype_f32_r,
          rocblas_gemm_algo_standard, rocblas_gemm_flags_none, nullptr,
          &list_size),
      "rocblas_gemm_ex_get_solutions(size)");

  std::vector<rocblas_int> solutions(std::max<int>(list_size, 0));
  if (list_size > 0) {
    check_rocblas(
        rocblas_gemm_ex_get_solutions(
            handle, rocblas_operation_transpose, rocblas_operation_none, m, n,
            k, &alpha, a, rocblas_datatype_bf16_r, lda, b,
            rocblas_datatype_bf16_r, ldb, &beta, c, rocblas_datatype_bf16_r,
            ldc, d, rocblas_datatype_bf16_r, ldd, rocblas_datatype_f32_r,
            rocblas_gemm_algo_standard, rocblas_gemm_flags_none,
            solutions.data(), &list_size),
        "rocblas_gemm_ex_get_solutions(list)");
  }

  std::printf("shape M=%d N=%d K=%d solutions=%d", m, n, k, list_size);
  for (int i = 0; i < list_size; ++i) {
    std::printf(" %d", static_cast<int>(solutions[i]));
  }
  std::printf("\n");

  hipFree(a);
  hipFree(b);
  hipFree(c);
}

}  // namespace

int main() {
  check_hip(hipSetDevice(0), "hipSetDevice");
  rocblas_handle handle = nullptr;
  check_rocblas(rocblas_create_handle(&handle), "rocblas_create_handle");

  const int ns[] = {1, 2, 4, 8, 16, 128, 4096};
  const int ms[] = {14336, 16384, 34816};
  for (int n : ns) {
    for (int m : ms) {
      probe_shape(handle, m, n, 5120);
    }
  }

  check_rocblas(rocblas_destroy_handle(handle), "rocblas_destroy_handle");
  return 0;
}
