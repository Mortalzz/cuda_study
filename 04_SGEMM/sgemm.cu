#include<cuda_runtime.h>
#include <cuda_pipeline.h>
#include<device_launch_parameters.h>
#include"../common/cuda_check.cuh"
#include"../common/reference.h"
#include"../common/timer.cuh"
#include"../common/benchmark.cuh"
#include<stdio.h>
#include<iostream>

#define TILE_Y 32
#define TILE_X 32
#define TILE_K 32
#define REG_TILING 4
#define BM (TILE_Y * REG_TILING)   // block 覆盖的 C 行数
#define BN (TILE_X * REG_TILING)   // block 覆盖的 C 列数
#define BK TILE_K                  // K 方向 tile
#define WT_BM 128
#define WT_BN 128
#define WT_BK 16
#define WT_THREADS 256
#define WT_TILING 8
#define WT_SA_STRIDE (WT_BM + 4)

constexpr int WT_SMEM = 2 * (WT_BM *WT_BK + WT_BK *WT_BN) * sizeof(float); // 32 KiB
constexpr int WT_SA_SMEM = 2 * (WT_SA_STRIDE *WT_BK + WT_BK *WT_BN) * sizeof(float);
constexpr int THREADS = TILE_Y * TILE_X;
constexpr int SLOT_FLOATS = BM * BK + BK * BN;
constexpr int SHARED_BYTES = 2 * SLOT_FLOATS * sizeof(float); // 64 KiB


__global__ void gemm_naive_gpu(float *a,float *b,float *c,int m,int n,int k){
    int row_off = blockIdx.y *TILE_Y + threadIdx.y;
    int col_off = blockIdx.x *TILE_X + threadIdx.x;

    int idx = row_off * n + col_off;
    float sum = 0.0f;
    if(row_off <m && col_off<n){
        for(int i =0;i< k;i++){
            sum += a[row_off * k + i] * b[i * n + col_off];
        }
        c[idx] = sum;
    }
}

__global__ void gemm_shared_gpu(float *a,float *b,float *c,int m,int n,int k){
    __shared__ float mema[TILE_Y][TILE_X];
    __shared__ float memb[TILE_Y][TILE_X];
    int row_block = blockIdx.y * blockDim.y;
    int col_block = blockIdx.x * blockDim.x;
    int row_thread = threadIdx.y;
    int col_thread = threadIdx.x;
    float sum = 0.0f;
    int row = row_block + row_thread;
    int col = col_block + col_thread;
    for(int i =0;i<k;i+=TILE_X){
        mema[row_thread][col_thread] = (row < m && col_thread + i < k) ? a[row * k + col_thread + i] : 0.0f;
        memb[row_thread][col_thread] = (row_thread + i < k && col < n) ? b[(row_thread + i) * n + col] : 0.0f;
        __syncthreads();

        for(int j =0;j<TILE_X;j++){
            sum += mema[threadIdx.y][j] * memb[j][threadIdx.x];
        }
        __syncthreads();
    }
    if(row< m&&col<n){
        c[row * n + col] = sum;
    }
}


__device__ void load_a_float4(const float *a,float (*mema)[BK],int row_0,int tid,
                             int k_start,int m,int k,int nthreads)
{
    int total = BM * (BK / 4);
    for(int idx = tid;idx<total;idx+=nthreads){
        int r = idx / (BK /4);
        int c4 = (idx % (BK /4)) * 4;
        int gr = row_0 + r;
        int gc = c4 + k_start;
        float4 v;
        if(gr < m && gc + 3 <k){
            v = *reinterpret_cast<const float4*>(&a[gr * k + gc]);
        }else{
            v = make_float4(0, 0, 0, 0);    // 整段越界 → 全 0
        }
        *reinterpret_cast<float4*>(&mema[r][c4]) = v;
    }
}

__device__ void load_a_scalar(const float *a,float (*mema)[BK],int row_0,int tid,
                             int k_start,int m,int k,int nthreads)
{
    for(int idx =tid;idx < BM * BK;idx += nthreads){
        int r = idx / BK;
        int c = idx % BK;
        int gr = r + row_0;
        int gc = k_start + c;
        mema[r][c] = (gr< m && gc < k) ? a[gr * k + gc] : 0.0f;
    }
}

__device__ void load_b_float4(const float *b,float (*memb)[BN],int col_0,int tid,
                             int k_start,int k,int n,int nthreads)
{
    int total = BK * (BN / 4);
    for(int idx = tid;idx<total;idx+=nthreads){
        int r = idx / (BN /4);
        int c4 = (idx % (BN /4)) * 4;
        int gr = k_start + r;
        int gc = c4 + col_0;
        float4 v;
        if(gr < k && gc + 3 <n){
            v = *reinterpret_cast<const float4*>(&b[gr * n + gc]);
        }else{
            v = make_float4(0, 0, 0, 0);    // 整段越界 → 全 0
        }
        *reinterpret_cast<float4*>(&memb[r][c4]) = v;
    }
}

__device__ void load_b_scalar(const float *b,float (*memb)[BN],int col_0,int tid,
                             int k_start,int k,int n,int nthreads)
{
    for(int idx =tid;idx < BK * BN;idx += nthreads){
        int r = idx / BN;
        int c = idx % BN;
        int gr = r + k_start;
        int gc = col_0 + c;
        memb[r][c] = (gr< k && gc < n) ? b[gr * n + gc] : 0.0f;
    }
}


__global__ void gemm_reg_tiling_gpu(float *a,float *b,float *c,int m,int n,int k){
    __shared__ float mema[BM][BK];
    __shared__ float memb[BK][BN];
    float sum[REG_TILING][REG_TILING] = {0.0f};
    int row_0 = blockIdx.y * BM;
    int col_0 = blockIdx.x * BN;
    int tid =threadIdx.y * blockDim.x + threadIdx.x;
    bool a_aligned = (k % 4 == 0);
    bool b_aligned = (n % 4 == 0);
    for(int i =0;i<k;i+=BK){
        if(a_aligned){
            load_a_float4(a,mema,row_0,tid,i,m,k,TILE_Y *TILE_X);
        }else{
            load_a_scalar(a,mema,row_0,tid,i,m,k,TILE_Y *TILE_X);
        }

        if(b_aligned){
            load_b_float4(b,memb,col_0,tid,i,k,n,TILE_Y *TILE_X);
        }else{
            load_b_scalar(b,memb,col_0,tid,i,k,n,TILE_Y *TILE_X);
        }

        __syncthreads();

        for(int kk=0;kk<BK;kk++){
            float av[REG_TILING],bv[REG_TILING];
            for(int ii=0;ii<REG_TILING;ii++){
                av[ii] = mema[threadIdx.y * REG_TILING + ii][kk];
            }
            for(int jj=0;jj<REG_TILING;jj++){
                bv[jj] = memb[kk][threadIdx.x * REG_TILING +jj];
            }
            for(int ii=0;ii<REG_TILING;ii++){
                for(int jj=0;jj<REG_TILING;jj++){
                    sum[ii][jj] +=av[ii] * bv[jj];
                }
            }
        }
        __syncthreads();
    }
    for(int i =0;i<REG_TILING;i++){
        int gr = row_0 + threadIdx.y * REG_TILING + i;
        if (gr >= m) continue;
        for (int j = 0; j < REG_TILING; j++) {
            int gc = col_0 + threadIdx.x * REG_TILING + j;
            if (gc >= n) continue;
            c[gr * n + gc] = sum[i][j];
        }
    }
}

template<int ROWS,int COLS,int NTHREADS = THREADS>
__device__ __forceinline__ void copy_tile_async(float (*dst)[COLS],const float *  __restrict__ src,int row_0,int col_0,int rows,int cols,int tid){
    if(cols % 4 == 0 && (reinterpret_cast<std::uintptr_t>(src) & 15u) ==0){
        for(int idx = tid;idx< (ROWS * COLS) /4; idx +=NTHREADS){
            int r = idx / (COLS / 4);
            int c = idx % (COLS / 4) *4 ;
            int gr = row_0 + r;
            int gc = col_0 + c;
            bool valid = (gr < rows) && (gc + 3< cols);
            const float *p = valid ? src + std::size_t(gr) * cols + gc : src;
            __pipeline_memcpy_async(&dst[r][c],p,16,valid ? 0 : 16);
        }
    }else{
        for (int idx = tid; idx < ROWS * COLS; idx += NTHREADS) {
            int r = idx / COLS;
            int c = idx % COLS;
            int gr = row_0 + r;
            int gc = col_0 + c;
            bool valid = gr < rows && gc < cols;
            const float* p = valid ? src + std::size_t(gr) * cols + gc : src;
            __pipeline_memcpy_async(&dst[r][c], p, 4, valid ? 0 : 4);
        }
    }
}

__global__ __launch_bounds__(THREADS) void gemm_double_buffer_gpu(const float * __restrict__ a,const float * __restrict__ b,float * __restrict__ c,int m,int n,int k){
    extern __shared__ __align__(16) float smem[];
    auto sa = reinterpret_cast<float (*)[BM][BK]>(smem);
    auto sb = reinterpret_cast<float (*)[BK][BN]>(smem + 2 * BM * BK);
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;//块起始
    int row = threadIdx.y * REG_TILING, col = threadIdx.x * REG_TILING;//线程起始
    float acc[REG_TILING][REG_TILING] = {};
    int tiles = k / BK + (k % BK != 0);//要拿多少次

    if(tiles > 0 ){
        copy_tile_async<BM,BK>(sa[0],a,row0,0,m,k,tid);
        copy_tile_async<BK,BN>(sb[0],b,0,col0,k,n,tid);
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();

        for(int tile = 0;tile < tiles;tile++){
            int cur = tile & 1, next = cur ^ 1;
            bool has_next = tile + 1 < tiles;
            if(has_next){
                int k0 = (tile + 1) * BK;
                copy_tile_async<BM,BK>(sa[next],a,row0,k0,m,k,tid);
                copy_tile_async<BK,BN>(sb[next],b,k0,col0,k,n,tid);
                __pipeline_commit();
            }
            //计算
            float ar[2][REG_TILING],br[2][REG_TILING];
            for(int ii = 0;ii<REG_TILING;ii++){
                ar[0][ii] = sa[cur][row + ii][0];
            }
            for(int jj = 0;jj< REG_TILING;jj++){
                br[0][jj] = sb[cur][0][col +jj];
            }
            #pragma unroll
            for(int kk=0;kk<BK;kk++){
                int r_cur = kk & 1,r_next = r_cur ^1;
                bool r_has_next = kk + 1 <BK;
                if(r_has_next){
                    for(int ii =0;ii<REG_TILING;ii++){
                        ar[r_next][ii] = sa[cur][row + ii][kk + 1];
                    }
                    for(int jj =0;jj<REG_TILING;jj++){
                        br[r_next][jj] = sb[cur][kk + 1][col + jj];
                    }
                }
                for(int ii =0;ii<REG_TILING;ii++){
                    for(int jj = 0;jj<REG_TILING;jj++){
                        acc[ii][jj] +=ar[r_cur][ii] * br[r_cur][jj];
                    }
                }
            }
            if(has_next){
                __pipeline_wait_prior(0);
                __syncthreads();
            }
        }
    }

    if(n % 4 ==0 && (reinterpret_cast<std::uintptr_t>(c) & 15u) ==0){
        #pragma unroll
        for(int i =0;i<REG_TILING;i++){
            int gr = row0 + row + i;
            int gc = col0 + col;
            if(gr < m){
                if(gc + 3 < n){
                    *reinterpret_cast<float4*>(&c[gr * n + gc]) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                }else{
                    for(int j =0;j< REG_TILING;j++){
                        if(gc + j <n) c[gr * n + gc] = acc[i][j];
                    }
                }
            }
        }
    }else{
        for(int i=0;i<REG_TILING;i++){
            int gr = row0 + row + i;
            int gc = col0 + col;
            if(gr >=m) continue;
            for(int j=0;j<REG_TILING;j++){
                if(gc + j <n) c[gr * n + gc + j] = acc[i][j];
            }
        }
    }
}


__global__ __launch_bounds__(256) void gemm_warp_tiling_gpu(const float * __restrict__ a,const float * __restrict__ b,float * __restrict__ c,int m,int n,int k){
    extern __shared__ __align__(16) float smem[];
    auto sa = reinterpret_cast<float (*)[WT_BM][WT_BK]>(smem);
    auto sb = reinterpret_cast<float (*)[WT_BK][WT_BN]>(smem + 2 * WT_BM * WT_BK);
    int row_blk = blockIdx.y * WT_BM;
    int col_blk = blockIdx.x * WT_BN;
    int tid = threadIdx.x;
    int warpid = tid / 32;
    int laneid = tid % 32;
    int warp_row = (warpid / 2) * 32;
    int warp_col = (warpid % 2) * 64;
    int row_0 = warp_row + (laneid / 8) * 4;
    int row_1 = row_0 + 16;
    int col_0 = warp_col + (laneid % 8) * 4;
    int col_1 = col_0 + 32;
    float acc[WT_TILING][WT_TILING] = {};
    int tiles = k / WT_BK + (k % WT_BK != 0);//要拿多少次

    if(tiles > 0 ){
        copy_tile_async<WT_BM,WT_BK,256>(sa[0],a,row_blk,0,m,k,tid);
        copy_tile_async<WT_BK,WT_BN,256>(sb[0],b,0,col_blk,k,n,tid);
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();

        for(int tile = 0;tile < tiles;tile++){
            int cur = tile & 1, next = cur ^ 1;
            bool has_next = tile + 1 < tiles;
            if(has_next){
                int k0 = (tile + 1) * WT_BK;
                copy_tile_async<WT_BM,WT_BK,256>(sa[next],a,row_blk,k0,m,k,tid);
                copy_tile_async<WT_BK,WT_BN,256>(sb[next],b,k0,col_blk,k,n,tid);
                __pipeline_commit();
            }
            //计算
            float ar[2][WT_TILING],br[2][WT_TILING];
            #pragma unroll
            for(int ii = 0;ii<WT_TILING;ii++){
                if(ii<4){
                    ar[0][ii] = sa[cur][ii + row_0][0];
                }else{
                    ar[0][ii] = sa[cur][ii + row_1 - 4][0];
                }
            }
            #pragma unroll
            for(int jj = 0;jj< WT_TILING;jj++){
                if(jj<4){
                    br[0][jj] = sb[cur][0][jj + col_0];
                }else{
                    br[0][jj] = sb[cur][0][jj + col_1 - 4];
                }
            }
            #pragma unroll
            for(int kk=0;kk<WT_BK;kk++){
                int r_cur = kk & 1,r_next = r_cur ^1;
                bool r_has_next = kk + 1 <WT_BK;
                if(r_has_next){
                    #pragma unroll
                    for(int ii = 0;ii<WT_TILING;ii++){
                        if(ii<4){
                            ar[r_next][ii] = sa[cur][ii + row_0][kk + 1];
                        }else{
                            ar[r_next][ii] = sa[cur][ii + row_1 - 4][kk + 1];
                        }
                    }
                    #pragma unroll
                    for(int jj = 0;jj< WT_TILING;jj++){
                        if(jj<4){
                            br[r_next][jj] = sb[cur][kk + 1][jj + col_0];
                        }else{
                            br[r_next][jj] = sb[cur][kk + 1][jj + col_1 - 4];
                        }
                    }
                }
                #pragma unroll
                for(int ii =0;ii<WT_TILING;ii++){
                    #pragma unroll
                    for(int jj = 0;jj<WT_TILING;jj++){
                        acc[ii][jj] +=ar[r_cur][ii] * br[r_cur][jj];
                    }
                }
            }
            if(has_next){
                __pipeline_wait_prior(0);
                __syncthreads();
            }
        }
    }

    if(n % 4 ==0 && (reinterpret_cast<std::uintptr_t>(c) & 15u) ==0){
        #pragma unroll
        for(int sub_m=0;sub_m<2;sub_m++){
            #pragma unroll
            for(int sub_n=0;sub_n<2;sub_n++){
                int base_r = row_blk + (sub_m == 0 ? row_0 : row_1);
                int base_c = col_blk + (sub_n == 0 ? col_0 : col_1);
                #pragma unroll
                for(int i =0;i<4;i++){
                    if(base_r + i >=m) continue;
                    if(base_c + 3 <n){
                        *reinterpret_cast<float4*>(&c[(base_r + i) * n + base_c]) = make_float4(acc[sub_m *4 + i][sub_n *4], acc[sub_m *4 + i][sub_n *4 + 1], acc[sub_m *4 + i][sub_n *4 +2], acc[sub_m *4 + i][sub_n *4 +3]);
                    }else{
                        #pragma unroll
                        for(int j=0;j<4;j++){
                            if(base_c + j <n) c[(base_r + i) * n + base_c + j] = acc[sub_m *4 + i][sub_n * 4 + j];
                        }
                    }
                }
            }
        }
    }else{
        #pragma unroll
        for(int sub_m=0;sub_m<2;sub_m++){
            #pragma unroll
            for(int sub_n=0;sub_n<2;sub_n++){
                int base_r = row_blk + (sub_m == 0 ? row_0 : row_1);
                int base_c = col_blk + (sub_n == 0 ? col_0 : col_1);
                #pragma unroll
                for(int i=0;i<4;i++){
                    if(base_r + i >=m) continue;
                    #pragma unroll
                    for(int j=0;j<4;j++){
                        if(base_c + j <n) c[(base_r + i) * n + base_c + j] = acc[sub_m *4 + i][sub_n * 4 + j];
                    }
                }
            }
        }
    }
}

template<int ROWS,int COLS>
__device__ __forceinline__ void load_a_to_reg(float (*dst)[8],const float *  __restrict__ src,int row_0,int col_0,int rows,int cols,int tid){
    #pragma unroll
    for(int round = 0;round < 2;round++){
        int idx = tid + round *256;
        int r = idx /(COLS / 4);
        int c = idx %(COLS / 4) * 4;
        int gr = row_0 + r;
        int gc = col_0 + c;
        if(cols % 4 == 0 && (reinterpret_cast<std::uintptr_t>(src) & 15u) ==0){
            if(gr < rows && gc + 3 < cols){
                float4 v = *reinterpret_cast<const float4*>(&src[gr * cols + gc]);
                dst[round * 4] = v.x;
                dst[round * 4 + 1] = v.y;
                dst[round * 4 + 2] = v.z;
                dst[round * 4 + 3] = v.w;
            }else{
                dst[round * 4] = 0;
                dst[round * 4 + 1] = 0;
                dst[round * 4 + 2] = 0;
                dst[round * 4 + 3] = 0;
            }
        }else{
            #pragma unroll
            for(int i =0;i<4;i++){
                if(gr < rows && gc + i < cols){
                    dst[round * 4 + i] = src[gr * cols + gc + i];
                }else{
                    dst[round * 4 + i] = 0;
                }
            }
        }
    }
}
template<int ROWS,int COLS,int SA_STRIDE>
__device__ __forceinline__ void store_a_transpose(float (*dst)[SA_STRIDE],float (*src)[8],int tid,int row_0,int col_0){
    #pragma unroll
    for(int round =0;round < 2;round ++){
        int idx = tid + round * 256;
        int r = idx / (COLS / 4);
        int c = idx % (COLS / 4) * 4;
        #pragma unroll
        for(int j =0;j<4;j++){
            dst[c + j][r] = src[round * 4 + j];
        } 
    }
}

__global__ __launch_bounds__(256,2) void gemm_wt_trans_gpu(const float * __restrict__ a,const float * __restrict__ b,float * __restrict__ c,int m,int n,int k){
    extern __shared__ __align__(16) float smem[];
    auto sa = reinterpret_cast<float (*)[WT_BK][WT_SA_STRIDE]>(smem);
    auto sb = reinterpret_cast<float (*)[WT_BK][WT_BN]>(smem + 2 * WT_BK * WT_SA_STRIDE);
    int row_blk = blockIdx.y * WT_BM;
    int col_blk = blockIdx.x * WT_BN;
    int tid = threadIdx.x;
    int warpid = tid / 32;
    int laneid = tid % 32;
    int warp_row = (warpid / 2) * 32;
    int warp_col = (warpid % 2) * 64;
    int row_0 = warp_row + (laneid / 8) * 4;
    int row_1 = row_0 + 16;
    int col_0 = warp_col + (laneid % 8) * 4;
    int col_1 = col_0 + 32;
    float acc[WT_TILING][WT_TILING] = {};
    int tiles = k / WT_BK + (k % WT_BK != 0);//要拿多少次
    float a_temp[8];

    if(tiles > 0 ){
        load_a_to_reg<WT_BM,WT_BK>(a_temp,a,row_blk,0,m,k,tid);
        store_a_transpose<WT_BM,WT_BK,WT_SA_STRIDE>(sa[0],a_temp,tid,row_blk,0);
        copy_tile_async<WT_BK,WT_BN,256>(sb[0],b,0,col_blk,k,n,tid);
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();

        for(int tile = 0;tile < tiles;tile++){
            int cur = tile & 1, next = cur ^ 1;
            bool has_next = tile + 1 < tiles;
            if(has_next){
                int k0 = (tile + 1) * WT_BK;
                load_a_to_reg<WT_BM,WT_BK>(a_temp,a,row_blk,k0,m,k,tid);
                copy_tile_async<WT_BK,WT_BN,256>(sb[next],b,k0,col_blk,k,n,tid);
                __pipeline_commit();
            }
            //计算
            float ar[2][WT_TILING],br[2][WT_TILING];
            #pragma unroll
            for(int ii = 0;ii<WT_TILING;ii++){
                if(ii<4){
                    ar[0][ii] = sa[cur][0][ii + row_0];
                }else{
                    ar[0][ii] = sa[cur][0][ii + row_1 - 4];
                }
            }
            #pragma unroll
            for(int jj = 0;jj< WT_TILING;jj++){
                if(jj<4){
                    br[0][jj] = sb[cur][0][jj + col_0];
                }else{
                    br[0][jj] = sb[cur][0][jj + col_1 - 4];
                }
            }
            #pragma unroll
            for(int kk=0;kk<WT_BK;kk++){
                int r_cur = kk & 1,r_next = r_cur ^1;
                bool r_has_next = kk + 1 <WT_BK;
                if(r_has_next){
                    #pragma unroll
                    for(int ii = 0;ii<WT_TILING;ii++){
                        if(ii<4){
                            ar[r_next][ii] = sa[cur][kk + 1][ii + row_0];
                        }else{
                            ar[r_next][ii] = sa[cur][kk + 1][ii + row_1 - 4];
                        }
                    }
                    #pragma unroll
                    for(int jj = 0;jj< WT_TILING;jj++){
                        if(jj<4){
                            br[r_next][jj] = sb[cur][kk + 1][jj + col_0];
                        }else{
                            br[r_next][jj] = sb[cur][kk + 1][jj + col_1 - 4];
                        }
                    }
                }
                #pragma unroll
                for(int ii =0;ii<WT_TILING;ii++){
                    #pragma unroll
                    for(int jj = 0;jj<WT_TILING;jj++){
                        acc[ii][jj] +=ar[r_cur][ii] * br[r_cur][jj];
                    }
                }
            }
            if(has_next){
                int k0 = (tile + 1) * WT_BK;
                store_a_transpose<WT_BM,WT_BK,WT_SA_STRIDE>(sa[next],a_temp,tid,row_blk,k0);
                __pipeline_wait_prior(0);
                __syncthreads();
            }
        }
    }

    if(n % 4 ==0 && (reinterpret_cast<std::uintptr_t>(c) & 15u) ==0){
        #pragma unroll
        for(int sub_m=0;sub_m<2;sub_m++){
            #pragma unroll
            for(int sub_n=0;sub_n<2;sub_n++){
                int base_r = row_blk + (sub_m == 0 ? row_0 : row_1);
                int base_c = col_blk + (sub_n == 0 ? col_0 : col_1);
                #pragma unroll
                for(int i =0;i<4;i++){
                    if(base_r + i >=m) continue;
                    if(base_c + 3 <n){
                        *reinterpret_cast<float4*>(&c[(base_r + i) * n + base_c]) = make_float4(acc[sub_m *4 + i][sub_n *4], acc[sub_m *4 + i][sub_n *4 + 1], acc[sub_m *4 + i][sub_n *4 +2], acc[sub_m *4 + i][sub_n *4 +3]);
                    }else{
                        #pragma unroll
                        for(int j=0;j<4;j++){
                            if(base_c + j <n) c[(base_r + i) * n + base_c + j] = acc[sub_m *4 + i][sub_n * 4 + j];
                        }
                    }
                }
            }
        }
    }else{
        #pragma unroll
        for(int sub_m=0;sub_m<2;sub_m++){
            #pragma unroll
            for(int sub_n=0;sub_n<2;sub_n++){
                int base_r = row_blk + (sub_m == 0 ? row_0 : row_1);
                int base_c = col_blk + (sub_n == 0 ? col_0 : col_1);
                #pragma unroll
                for(int i=0;i<4;i++){
                    if(base_r + i >=m) continue;
                    #pragma unroll
                    for(int j=0;j<4;j++){
                        if(base_c + j <n) c[(base_r + i) * n + base_c + j] = acc[sub_m *4 + i][sub_n * 4 + j];
                    }
                }
            }
        }
    }
}

void gemm_naive(int m,int n,int k){
    float *a = nullptr;
    float *b =nullptr;
    float * c = nullptr;
    float * comp =nullptr;
    int mk = m*k;
    int nk =n*k;
    int mn =m*n;
    cudaMallocHost(&a,sizeof(float) * mk);
    cudaMallocHost(&b,sizeof(float) * nk);
    cudaMallocHost(&c,sizeof(float) * mn);
    cudaMallocHost(&comp,sizeof(float) * mn);

    Init(a,mk);
    Init(b,nk);
    Init(c,mn,false);
    Init(comp,mn,false);

    float *dev_a = nullptr;
    float *dev_b = nullptr;
    float *dev_c = nullptr;
    cudaMalloc(&dev_a,sizeof(float) * mk);
    cudaMalloc(&dev_b,sizeof(float) * nk);
    cudaMalloc(&dev_c,sizeof(float) * mn);
    cudaMemcpy(dev_a,a,sizeof(float) * mk,cudaMemcpyHostToDevice);
    cudaMemcpy(dev_b,b,sizeof(float) * nk,cudaMemcpyHostToDevice);
    dim3 grid = dim3((n + TILE_X - 1) / TILE_X,  (m + TILE_Y - 1) / TILE_Y); 
    dim3 block = dim3(TILE_X,TILE_Y);
    gemm_naive_gpu<<<grid,block>>>(dev_a,dev_b,dev_c,m,n,k);
    cudaMemcpy(c,dev_c,sizeof(float) * mn,cudaMemcpyDeviceToHost);
    gemm_cpu(a,b,comp,m,n,k);

    if(equal(c,comp,m * n)){
		std::cout<<"Functional GEMM_NAIVE Testing PASS!!!"<<std::endl;
	}else{
		std::cout<<"Functional GEMM_NAIVE Testing WRONG!!!"<<std::endl;
	}
    auto sgemm_naive = [&] { gemm_naive_gpu<<<grid,block>>>(dev_a,dev_b,dev_c,m,n,k); };
    double bytes = (double)(m*k + k*n + m*n) * 4;
    double flops = 2.0 * m * n * k;

    benchmark("sgemm_naive" ,sgemm_naive,3,10, bytes,flops);
    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);
    cudaFreeHost(a);
    cudaFreeHost(b);
    cudaFreeHost(c);
    cudaFreeHost(comp);
}


void gemm_shared(int m,int n,int k){
    float *a = nullptr;
    float *b =nullptr;
    float * c = nullptr;
    float * comp =nullptr;
    int mk = m*k;
    int nk =n*k;
    int mn =m*n;
    cudaMallocHost(&a,sizeof(float) * mk);
    cudaMallocHost(&b,sizeof(float) * nk);
    cudaMallocHost(&c,sizeof(float) * mn);
    cudaMallocHost(&comp,sizeof(float) * mn);

    Init(a,mk);
    Init(b,nk);
    Init(c,mn,false);
    Init(comp,mn,false);

    float *dev_a = nullptr;
    float *dev_b = nullptr;
    float *dev_c = nullptr;
    cudaMalloc(&dev_a,sizeof(float) * mk);
    cudaMalloc(&dev_b,sizeof(float) * nk);
    cudaMalloc(&dev_c,sizeof(float) * mn);
    cudaMemcpy(dev_a,a,sizeof(float) * mk,cudaMemcpyHostToDevice);
    cudaMemcpy(dev_b,b,sizeof(float) * nk,cudaMemcpyHostToDevice);
    dim3 grid = dim3((n + TILE_X - 1) / TILE_X,  (m + TILE_Y - 1) / TILE_Y); 
    dim3 block = dim3(TILE_X,TILE_Y);
    gemm_shared_gpu<<<grid,block>>>(dev_a,dev_b,dev_c,m,n,k);
    cudaMemcpy(c,dev_c,sizeof(float) * mn,cudaMemcpyDeviceToHost);
    gemm_cpu(a,b,comp,m,n,k);
    if(equal(c,comp,m * n)){
		std::cout<<"Functional GEMM_SHARED Testing PASS!!!"<<std::endl;
	}else{
		std::cout<<"Functional GEMM_SHARED Testing WRONG!!!"<<std::endl;
	}
    auto sgemm_shared = [&] { gemm_shared_gpu<<<grid,block>>>(dev_a,dev_b,dev_c,m,n,k); };
    double bytes = (double)(m*k + k*n + m*n) * 4;
    double flops = 2.0 * m * n * k;

    benchmark("sgemm_shared" ,sgemm_shared,3,10, bytes,flops);
    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);
    cudaFreeHost(a);
    cudaFreeHost(b);
    cudaFreeHost(c);
    cudaFreeHost(comp);
}


void gemm_reg_tiling(int m,int n,int k){
    float *a = nullptr;
    float *b =nullptr;
    float * c = nullptr;
    float * comp =nullptr;
    int mk = m*k;
    int nk =n*k;
    int mn =m*n;
    cudaMallocHost(&a,sizeof(float) * mk);
    cudaMallocHost(&b,sizeof(float) * nk);
    cudaMallocHost(&c,sizeof(float) * mn);
    cudaMallocHost(&comp,sizeof(float) * mn);

    Init(a,mk);
    Init(b,nk);
    Init(c,mn,false);
    Init(comp,mn,false);

    float *dev_a = nullptr;
    float *dev_b = nullptr;
    float *dev_c = nullptr;
    cudaMalloc(&dev_a,sizeof(float) * mk);
    cudaMalloc(&dev_b,sizeof(float) * nk);
    cudaMalloc(&dev_c,sizeof(float) * mn);
    cudaMemcpy(dev_a,a,sizeof(float) * mk,cudaMemcpyHostToDevice);
    cudaMemcpy(dev_b,b,sizeof(float) * nk,cudaMemcpyHostToDevice);
    dim3 grid = dim3((n + TILE_X * REG_TILING - 1) / (TILE_X * REG_TILING),  (m + TILE_Y * REG_TILING - 1) / (TILE_Y * REG_TILING)); 
    dim3 block = dim3(TILE_X,TILE_Y);
    gemm_reg_tiling_gpu<<<grid,block>>>(dev_a,dev_b,dev_c,m,n,k);
    cudaMemcpy(c,dev_c,sizeof(float) * mn,cudaMemcpyDeviceToHost);
    gemm_cpu(a,b,comp,m,n,k);
    if(equal(c,comp,m * n)){
		std::cout<<"Functional GEMM_REG_TILING Testing PASS!!!"<<std::endl;
	}else{
		std::cout<<"Functional GEMM_REG_TILING Testing WRONG!!!"<<std::endl;
	}
    auto sgemm_reg_tiling = [&] { gemm_reg_tiling_gpu<<<grid,block>>>(dev_a,dev_b,dev_c,m,n,k); };
    double bytes = (double)(m*k + k*n + m*n) * 4;
    double flops = 2.0 * m * n * k;

    benchmark("sgemm_reg_tiling" ,sgemm_reg_tiling,3,10, bytes,flops);
    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);
    cudaFreeHost(a);
    cudaFreeHost(b);
    cudaFreeHost(c);
    cudaFreeHost(comp);
}

void gemm_double_buffer(int m,int n,int k){
    float *a = nullptr;
    float *b =nullptr;
    float * c = nullptr;
    float * comp =nullptr;
    int mk = m*k;
    int nk =n*k;
    int mn =m*n;
    cudaMallocHost(&a,sizeof(float) * mk);
    cudaMallocHost(&b,sizeof(float) * nk);
    cudaMallocHost(&c,sizeof(float) * mn);
    cudaMallocHost(&comp,sizeof(float) * mn);

    Init(a,mk);
    Init(b,nk);
    Init(c,mn,false);
    Init(comp,mn,false);

    float *dev_a = nullptr;
    float *dev_b = nullptr;
    float *dev_c = nullptr;
    cudaMalloc(&dev_a,sizeof(float) * mk);
    cudaMalloc(&dev_b,sizeof(float) * nk);
    cudaMalloc(&dev_c,sizeof(float) * mn);
    cudaMemcpy(dev_a,a,sizeof(float) * mk,cudaMemcpyHostToDevice);
    cudaMemcpy(dev_b,b,sizeof(float) * nk,cudaMemcpyHostToDevice);
    dim3 grid = dim3((n + TILE_X * REG_TILING - 1) / (TILE_X * REG_TILING),  (m + TILE_Y * REG_TILING - 1) / (TILE_Y * REG_TILING)); 
    dim3 block = dim3(TILE_X,TILE_Y);
    cudaFuncSetAttribute(gemm_double_buffer_gpu,
                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                     SHARED_BYTES);
    gemm_double_buffer_gpu<<<grid,block,SHARED_BYTES>>>(dev_a,dev_b,dev_c,m,n,k);
    CUDA_CHECK(cudaGetLastError());       // 检查启动错误
    CUDA_CHECK(cudaDeviceSynchronize()); // 调试时定位执行错误
    cudaMemcpy(c,dev_c,sizeof(float) * mn,cudaMemcpyDeviceToHost);
    gemm_cpu(a,b,comp,m,n,k);
    if(equal(c,comp,m * n)){
		std::cout<<"Functional GEMM_DOUBLE_BUFFER Testing PASS!!!"<<std::endl;
	}else{
		std::cout<<"Functional GEMM_DOUBLE_BUFFER Testing WRONG!!!"<<std::endl;
	}
    auto sgemm_double_buffer = [&] { gemm_double_buffer_gpu<<<grid,block,SHARED_BYTES>>>(dev_a,dev_b,dev_c,m,n,k); };
    double bytes = (double)(m*k + k*n + m*n) * 4;
    double flops = 2.0 * m * n * k;

    benchmark("sgemm_double_buffer" ,sgemm_double_buffer,3,10, bytes,flops);
    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);
    cudaFreeHost(a);
    cudaFreeHost(b);
    cudaFreeHost(c);
    cudaFreeHost(comp);
}

void gemm_warp_tiling(int m,int n,int k){
    float *a = nullptr;
    float *b =nullptr;
    float * c = nullptr;
    float * comp =nullptr;
    int mk = m*k;
    int nk =n*k;
    int mn =m*n;
    cudaMallocHost(&a,sizeof(float) * mk);
    cudaMallocHost(&b,sizeof(float) * nk);
    cudaMallocHost(&c,sizeof(float) * mn);
    cudaMallocHost(&comp,sizeof(float) * mn);

    Init(a,mk);
    Init(b,nk);
    Init(c,mn,false);
    Init(comp,mn,false);

    float *dev_a = nullptr;
    float *dev_b = nullptr;
    float *dev_c = nullptr;
    cudaMalloc(&dev_a,sizeof(float) * mk);
    cudaMalloc(&dev_b,sizeof(float) * nk);
    cudaMalloc(&dev_c,sizeof(float) * mn);
    cudaMemcpy(dev_a,a,sizeof(float) * mk,cudaMemcpyHostToDevice);
    cudaMemcpy(dev_b,b,sizeof(float) * nk,cudaMemcpyHostToDevice);
    dim3 grid = dim3((n + WT_BN - 1) / WT_BN,  (m + WT_BM - 1) / WT_BM); 
    dim3 block = dim3(WT_THREADS);
    cudaFuncSetAttribute(gemm_warp_tiling_gpu,
                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                     WT_SMEM);
    gemm_warp_tiling_gpu<<<grid,block,WT_SMEM>>>(dev_a,dev_b,dev_c,m,n,k);
    CUDA_CHECK(cudaGetLastError());       // 检查启动错误
    CUDA_CHECK(cudaDeviceSynchronize()); // 调试时定位执行错误
    cudaMemcpy(c,dev_c,sizeof(float) * mn,cudaMemcpyDeviceToHost);
    gemm_cpu(a,b,comp,m,n,k);
    if(equal(c,comp,m * n)){
		std::cout<<"Functional GEMM_WARP_TILING Testing PASS!!!"<<std::endl;
	}else{
		std::cout<<"Functional GEMM_WARP_TILING Testing WRONG!!!"<<std::endl;
	}
    auto sgemm_warp_tiling = [&] { gemm_warp_tiling_gpu<<<grid,block,WT_SMEM>>>(dev_a,dev_b,dev_c,m,n,k); };
    double bytes = (double)(m*k + k*n + m*n) * 4;
    double flops = 2.0 * m * n * k;

    benchmark("sgemm_warp_tiling" ,sgemm_warp_tiling,3,10, bytes,flops);
    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);
    cudaFreeHost(a);
    cudaFreeHost(b);
    cudaFreeHost(c);
    cudaFreeHost(comp);
}

void gemm_wt_trans(int m,int n,int k){
    float *a = nullptr;
    float *b =nullptr;
    float * c = nullptr;
    float * comp =nullptr;
    int mk = m*k;
    int nk =n*k;
    int mn =m*n;
    cudaMallocHost(&a,sizeof(float) * mk);
    cudaMallocHost(&b,sizeof(float) * nk);
    cudaMallocHost(&c,sizeof(float) * mn);
    cudaMallocHost(&comp,sizeof(float) * mn);

    Init(a,mk);
    Init(b,nk);
    Init(c,mn,false);
    Init(comp,mn,false);

    float *dev_a = nullptr;
    float *dev_b = nullptr;
    float *dev_c = nullptr;
    cudaMalloc(&dev_a,sizeof(float) * mk);
    cudaMalloc(&dev_b,sizeof(float) * nk);
    cudaMalloc(&dev_c,sizeof(float) * mn);
    cudaMemcpy(dev_a,a,sizeof(float) * mk,cudaMemcpyHostToDevice);
    cudaMemcpy(dev_b,b,sizeof(float) * nk,cudaMemcpyHostToDevice);
    dim3 grid = dim3((n + WT_BN - 1) / WT_BN,  (m + WT_BM - 1) / WT_BM); 
    dim3 block = dim3(WT_THREADS);
    cudaFuncSetAttribute(gemm_wt_trans_gpu,
                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                     WT_SA_SMEM);
    gemm_wt_trans_gpu<<<grid,block,WT_SA_SMEM>>>(dev_a,dev_b,dev_c,m,n,k);
    CUDA_CHECK(cudaGetLastError());       // 检查启动错误
    CUDA_CHECK(cudaDeviceSynchronize()); // 调试时定位执行错误
    cudaMemcpy(c,dev_c,sizeof(float) * mn,cudaMemcpyDeviceToHost);
    gemm_cpu(a,b,comp,m,n,k);
    if(equal(c,comp,m * n)){
		std::cout<<"Functional GEMM_WT_TRANS Testing PASS!!!"<<std::endl;
	}else{
		std::cout<<"Functional GEMM_WT_TRANS Testing WRONG!!!"<<std::endl;
	}
    auto sgemm_wt_trans = [&] { gemm_wt_trans_gpu<<<grid,block,WT_SA_SMEM>>>(dev_a,dev_b,dev_c,m,n,k); };
    double bytes = (double)(m*k + k*n + m*n) * 4;
    double flops = 2.0 * m * n * k;

    benchmark("sgemm_wt_trans" ,sgemm_wt_trans,3,10, bytes,flops);
    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);
    cudaFreeHost(a);
    cudaFreeHost(b);
    cudaFreeHost(c);
    cudaFreeHost(comp);
}

int main(){
    int m = 1024;
    int n =2048;
    int k = 1024;
    //gemm_naive(m,n,k);
    //gemm_shared(m,n,k);
    //gemm_reg_tiling(m,n,k);
    //gemm_double_buffer(m,n,k);
    //gemm_warp_tiling(m, n, k);
    gemm_wt_trans(m, n, k);
}