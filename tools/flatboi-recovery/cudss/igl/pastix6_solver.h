// Experimental include override for the historical libigl overlay's
// three-method solver interface. Built only into the cuDSS research executable.
#pragma once
#include <Eigen/SparseCore>
#include <algorithm>
#include <cmath>
#include <cuda_runtime_api.h>
#include <cudss.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace winding_slim {
inline void check(cudaError_t e, const char *operation) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(e));
}
inline void check(cudssStatus_t e, const char *operation) {
  if (e != CUDSS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": cuDSS status " +
                             std::to_string(int(e)));
}

template <class T> struct Buffer {
  T *ptr = nullptr;
  Buffer() = default;
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() {
    if (ptr)
      cudaFree(ptr);
  }
  void allocate(size_t count) {
    check(cudaMalloc(reinterpret_cast<void **>(&ptr), count * sizeof(T)),
          "cudaMalloc");
  }
  void upload(const T *src, size_t count) {
    check(cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice),
          "upload");
  }
};

struct Factor {
  cudssHandle_t handle = nullptr;
  cudssConfig_t config = nullptr;
  cudssData_t data = nullptr;
  cudssMatrix_t a = nullptr, x = nullptr, b = nullptr;
  Buffer<int> offsets, columns;
  Buffer<double> coefficients, solution, rhs;
  std::vector<int> source_offsets, source_rows, source_values;
  std::vector<double> values;
  bool analyzed = false;
  ~Factor() {
    if (a)
      cudssMatrixDestroy(a);
    if (x)
      cudssMatrixDestroy(x);
    if (b)
      cudssMatrixDestroy(b);
    if (data)
      cudssDataDestroy(handle, data);
    if (config)
      cudssConfigDestroy(config);
    if (handle)
      cudssDestroy(handle);
  }
  void execute(cudssPhase_t phase) {
    check(cudssExecute(handle, phase, config, data, a, x, b), "cudssExecute");
    check(cudaStreamSynchronize(nullptr), "cuDSS completion");
    int info = -1;
    size_t written = 0;
    check(cudssDataGet(handle, data, CUDSS_DATA_INFO, &info, sizeof(info),
                       &written),
          "CUDSS_DATA_INFO");
    if (written != sizeof(info) || info != 0)
      throw std::runtime_error("cuDSS numerical failure (phase " +
                               std::to_string(int(phase)) + ", info " +
                               std::to_string(info) + ")");
  }
};

class Solver {
  using Sparse = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;
  std::unique_ptr<Factor> f;
  const Sparse *original =
      nullptr; // factorize and solve occur in one solve_weighted_arap call
public:
  void analyzePattern(const Sparse &mat) {
    if (!mat.isCompressed() || mat.rows() != mat.cols() || mat.rows() <= 0 ||
        mat.rows() > std::numeric_limits<int>::max())
      throw std::runtime_error("invalid SLIM matrix");
    const int n = static_cast<int>(mat.rows());
    auto next = std::make_unique<Factor>();
    auto &s = *next;
    s.source_offsets.assign(mat.outerIndexPtr(), mat.outerIndexPtr() + n + 1);
    s.source_rows.assign(mat.innerIndexPtr(),
                         mat.innerIndexPtr() + mat.nonZeros());
    // PaStiX consumes the lower CSC triangle. The same entries, transposed,
    // already form an upper CSR triangle of the symmetric matrix.
    std::vector<int> rows(n + 1), cols;
    for (int col = 0; col < n; ++col) {
      rows[col] = static_cast<int>(cols.size());
      for (int k = s.source_offsets[col]; k < s.source_offsets[col + 1]; ++k) {
        if (s.source_rows[k] < col)
          continue;
        s.source_values.push_back(k);
        cols.push_back(s.source_rows[k]);
      }
    }
    rows[n] = static_cast<int>(cols.size());
    s.values.resize(cols.size());
    s.offsets.allocate(rows.size());
    s.columns.allocate(cols.size());
    s.coefficients.allocate(cols.size());
    s.solution.allocate(n);
    s.rhs.allocate(n);
    s.offsets.upload(rows.data(), rows.size());
    s.columns.upload(cols.data(), cols.size());
    check(cudssCreate(&s.handle), "cudssCreate");
    check(cudssConfigCreate(&s.config), "cudssConfigCreate");
    int deterministic = 1;
    check(cudssConfigSet(s.config, CUDSS_CONFIG_DETERMINISTIC_MODE,
                         &deterministic, sizeof(deterministic)),
          "deterministic mode");
    check(cudssDataCreate(s.handle, &s.data), "cudssDataCreate");
    check(cudssMatrixCreateCsr(&s.a, n, n, cols.size(), s.offsets.ptr, nullptr,
                               s.columns.ptr, s.coefficients.ptr, CUDA_R_32I,
                               CUDA_R_32I, CUDA_R_64F, CUDSS_MTYPE_SPD,
                               CUDSS_MVIEW_UPPER, CUDSS_BASE_ZERO),
          "SPD descriptor");
    check(cudssMatrixCreateDn(&s.x, n, 1, n, s.solution.ptr, CUDA_R_64F,
                              CUDSS_LAYOUT_COL_MAJOR),
          "solution descriptor");
    check(cudssMatrixCreateDn(&s.b, n, 1, n, s.rhs.ptr, CUDA_R_64F,
                              CUDSS_LAYOUT_COL_MAJOR),
          "rhs descriptor");
    f = std::move(next);
  }

  void factorize(const Sparse &mat) {
    if (!f || !mat.isCompressed() || mat.rows() != mat.cols() ||
        size_t(mat.cols() + 1) != f->source_offsets.size() ||
        size_t(mat.nonZeros()) != f->source_rows.size() ||
        !std::equal(f->source_offsets.begin(), f->source_offsets.end(),
                    mat.outerIndexPtr()) ||
        !std::equal(f->source_rows.begin(), f->source_rows.end(),
                    mat.innerIndexPtr()))
      analyzePattern(mat);
    for (size_t i = 0; i < f->values.size(); ++i) {
      f->values[i] = mat.valuePtr()[f->source_values[i]];
      if (!std::isfinite(f->values[i]))
        throw std::runtime_error("nonfinite SLIM coefficient");
    }
    f->coefficients.upload(f->values.data(), f->values.size());
    if (!f->analyzed) {
      f->execute(CUDSS_PHASE_ANALYSIS);
      f->analyzed = true;
    }
    f->execute(CUDSS_PHASE_FACTORIZATION);
    original = &mat;
  }

  Eigen::VectorXd solve(const Eigen::VectorXd &rhs) {
    if (!original || rhs.size() != original->rows() || !rhs.allFinite())
      throw std::runtime_error("invalid SLIM rhs");
    Eigen::VectorXd x(rhs.size());
    f->rhs.upload(rhs.data(), rhs.size());
    f->execute(CUDSS_PHASE_SOLVE);
    check(cudaMemcpy(x.data(), f->solution.ptr, x.size() * sizeof(double),
                     cudaMemcpyDeviceToHost),
          "download solution");
    const double residual = ((*original) * x - rhs).stableNorm();
    const double scale = original->norm() * x.stableNorm() + rhs.stableNorm();
    original = nullptr;
    if (!x.allFinite() || !std::isfinite(residual) || !std::isfinite(scale) ||
        residual > 1e-10 * scale)
      throw std::runtime_error("failed original-system backward error");
    return x;
  }
};
} // namespace winding_slim

namespace igl {
using Pastix6LLT = winding_slim::Solver;
}
