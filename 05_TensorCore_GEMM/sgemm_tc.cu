#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <device_launch_parameters.h>
#include <cublas_v2.h>
#include <mma.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>

#include "../common/cuda_check.cuh"
#include "../common/reference.h"
#include "../common/timer.cuh"
#include "../common/benchmark.cuh"

using namespace nvcuda;

#define CUBLAS_CHECK(expr)                                                    \
    do {                                                                      \
        cublasStatus_t st__ = (expr);                                         \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                  \
            std::fprintf(stderr, "cuBLAS error at %s:%d: status=%d\n",        \
                         __FILE__, __LINE__, static_cast<int>(st__));         \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// ---------------- Tensor Core TF32 Tile 配置 ----------------
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 16;
constexpr int THREADS = 256;          // 8 Warps (4 x 2)
constexpr int GROUP_M = 8;            // CTA Swizzling 分组高度
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 8;
constexpr int SMEM_BYTES = 2 * (BM * BK + BK * BN) * sizeof(float); // 32 KiB

// 复用你已经写顺手的 cp.async 搬运（带 full_tile 快路径）
template <int ROWS, int COLS, int NTHREADS = THREADS>
__device__ __forceinline__ void copy_tile_async(
    float (*dst)[COLS],
    const float* __restrict__ src,
    int row_0, int col_0,
    int rows, int cols,
    int tid)
{
    static_assert(COLS % 4 == 0, "COLS must be multiple of 4");
    const bool aligned16 = (cols % 4 == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0);
    if (aligned16) {
        constexpr int VEC_COLS = COLS / 4;
        constexpr int TOTAL_VECS = ROWS * VEC_COLS;
        const bool full_tile = (row_0 + ROWS <= rows) && (col_0 + COLS <= cols);
        if (full_tile) {
            #pragma unroll
            for (int idx = tid; idx < TOTAL_VECS; idx += NTHREADS) {
                int r = idx / VEC_COLS;
                int c = (idx % VEC_COLS) * 4;
                const float* p = src + std::size_t(row_0 + r) * cols + (col_0 + c);
                __pipeline_memcpy_async(&dst[r][c], p, 16);
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < TOTAL_VECS; idx += NTHREADS) {
                int r = idx / VEC_COLS;
                int c = (idx % VEC_COLS) * 4;
                int gr = row_0 + r;
                int gc = col_0 + c;
                bool valid = (gr < rows) && (gc + 3 < cols);
                const float* p = valid ? (src + std::size_t(gr) * cols + gc) : src;
                __pipeline_memcpy_async(&dst[r][c], p, 16, valid ? 0 : 16);
            }
        }
    } else {
        for (int idx = tid; idx < ROWS * COLS; idx += NTHREADS) {
            int r = idx / COLS;
            int c = idx % COLS;
            int gr = row_0 + r;
            int gc = col_0 + c;
            bool valid = (gr < rows) && (gc < cols);
            const float* p = valid ? (src + std::size_t(gr) * cols + gc) : src;
            __pipeline_memcpy_async(&dst[r][c], p, 4, valid ? 0 : 4);
        }
    }
}

// ============================================================
// 第 1 关：TF32 WMMA + 双缓冲 + CTA Swizzling（由你来实现！）
// ============================================================
__global__ __launch_bounds__(THREADS, 2) void gemm_wmma_tf32_gpu(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m, int n, int k)
{
    extern __shared__ __align__(16) float smem[];
    auto sa = reinterpret_cast<float (*)[BM][BK]>(smem);
    auto sb = reinterpret_cast<float (*)[BK][BN]>(smem + 2 * BM * BK);

    // TODO 1: CTA Swizzling 计算 row_blk, col_blk

    // TODO 2: 计算 tid, warpid, warp_row, warp_col（4 x 2 Warps，每 Warp 32 x 64）

    // TODO 3: 声明并清零累加片段 c_frag[?][?]

    // TODO 4: 双缓冲主循环（Prologue -> 异步搬 next -> wk 循环 load_matrix_sync + __float_to_tf32 + mma_sync -> wait + sync）

    // TODO 5: store_matrix_sync 写回全局内存 c
    (void)sa; (void)sb; (void)a; (void)b; (void)c; (void)m; (void)n; (void)k;
}

// ---------------- 校验与 Benchmark 脚手架 ----------------
bool equal_rel(const float* a, const float* b, std::size_t size,
               float rtol = 2e-3f, float atol = 1e-2f)
{
    for (std::size_t i = 0; i < size; ++i) {
        float diff = std::fabs(a[i] - b[i]);
        if (diff > atol + rtol * std::fabs(b[i])) {
            std::printf("Mismatch at %zu: got=%f ref=%f diff=%f\n", i, a[i], b[i], diff);
            return false;
        }
    }
    return true;
}

BenchResult run_cublas_tf32(const float* dev_a, const float* dev_b, float* dev_c,
                            int m, int n, int k, bool bench)
{
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));

    const float alpha = 1.0f;
    const float beta = 0.0f;
    auto launch = [&] {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 n, m, k,
                                 &alpha,
                                 dev_b, n,
                                 dev_a, k,
                                 &beta,
                                 dev_c, n));
    };

    BenchResult res{};
    if (bench) {
        double bytes = (double)(std::size_t(m) * k + std::size_t(k) * n + std::size_t(m) * n) * 4.0;
        double flops = 2.0 * m * n * k;
        res = benchmark("cublas_tf32", launch, 10, 30, bytes, flops);
    } else {
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    return res;
}

void test_wmma_tf32(int m, int n, int k)
{
    std::size_t mk = std::size_t(m) * k;
    std::size_t nk = std::size_t(k) * n;
    std::size_t mn = std::size_t(m) * n;

    float *a = nullptr, *b = nullptr, *c = nullptr, *ref = nullptr;
    CUDA_CHECK(cudaMallocHost(&a, sizeof(float) * mk));
    CUDA_CHECK(cudaMallocHost(&b, sizeof(float) * nk));
    CUDA_CHECK(cudaMallocHost(&c, sizeof(float) * mn));
    CUDA_CHECK(cudaMallocHost(&ref, sizeof(float) * mn));

    Init(a, static_cast<int>(mk));
    Init(b, static_cast<int>(nk));
    Init(c, static_cast<int>(mn), false);
    Init(ref, static_cast<int>(mn), false);

    float *dev_a = nullptr, *dev_b = nullptr, *dev_c = nullptr, *dev_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&dev_a, sizeof(float) * mk));
    CUDA_CHECK(cudaMalloc(&dev_b, sizeof(float) * nk));
    CUDA_CHECK(cudaMalloc(&dev_c, sizeof(float) * mn));
    CUDA_CHECK(cudaMalloc(&dev_ref, sizeof(float) * mn));
    CUDA_CHECK(cudaMemcpy(dev_a, a, sizeof(float) * mk, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev_b, b, sizeof(float) * nk, cudaMemcpyHostToDevice));

    // 1. 跑 cuBLAS TF32 标尺 + 生成校验参考
    BenchResult cublas_res = run_cublas_tf32(dev_a, dev_b, dev_ref, m, n, k, true);
    CUDA_CHECK(cudaMemcpy(ref, dev_ref, sizeof(float) * mn, cudaMemcpyDeviceToHost));

    // 2. 跑你的 WMMA TF32 Kernel
    dim3 grid((n + BN - 1) / BN, (m + BM - 1) / BM);
    dim3 block(THREADS);
    CUDA_CHECK(cudaFuncSetAttribute(gemm_wmma_tf32_gpu,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    SMEM_BYTES));
    gemm_wmma_tf32_gpu<<<grid, block, SMEM_BYTES>>>(dev_a, dev_b, dev_c, m, n, k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(c, dev_c, sizeof(float) * mn, cudaMemcpyDeviceToHost));

    if (equal_rel(c, ref, mn)) {
        std::cout << "Functional GEMM_WMMA_TF32 Testing PASS (vs cuBLAS TF32)!!!" << std::endl;
    } else {
        std::cout << "Functional GEMM_WMMA_TF32 Testing WRONG!!!" << std::endl;
    }

    auto launch_wmma = [&] {
        gemm_wmma_tf32_gpu<<<grid, block, SMEM_BYTES>>>(dev_a, dev_b, dev_c, m, n, k);
    };
    double bytes = (double)(mk + nk + mn) * 4.0;
    double flops = 2.0 * m * n * k;
    BenchResult my_res = benchmark("wmma_tf32", launch_wmma, 10, 30, bytes, flops);
    std::printf("wmma_tf32 vs cublas_tf32: %.2f%%\n", 100.0 * my_res.gflops / cublas_res.gflops);

    CUDA_CHECK(cudaFree(dev_a));
    CUDA_CHECK(cudaFree(dev_b));
    CUDA_CHECK(cudaFree(dev_c));
    CUDA_CHECK(cudaFree(dev_ref));
    CUDA_CHECK(cudaFreeHost(a));
    CUDA_CHECK(cudaFreeHost(b));
    CUDA_CHECK(cudaFreeHost(c));
    CUDA_CHECK(cudaFreeHost(ref));
}

int main()
{
    int m = 4096;
    int n = 4096;
    int k = 4096;
    test_wmma_tf32(m, n, k);
    return 0;
}
