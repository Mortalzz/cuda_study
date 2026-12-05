# SGEMM CUDA 优化复盘笔记（从 19.6 TFLOPS 到 93%+ cuBLAS FP32）

> 对应代码：[sgemm.cu](./sgemm.cu)  
> 对应 NCU 报告：`reports/gemm_report.ncu-repz` → `reports/gemm_report1.ncu-repz` → `reports/gemm_report2.ncu-repz`  
> 硬件平台：**NVIDIA GeForce RTX 5070 Ti（Blackwell / CC 12.0）** · 70 SMs · 50 MB L2 Cache · 100 KiB SMEM/SM · 65,536 Regs/SM · FP32 理论峰值 ~46 TFLOPS（锁频 ~2.58 GHz）

---

## 一、三代 NCU 体检成绩总览

在 `4096 × 4096 × 4096` 下，官方纯 FP32 `cublasSgemm`（`CUBLAS_PEDANTIC_MATH`）实测约 **`33.68 TFLOPS`（4.08 ms）**；最终手写版本 `gemm_wt_trans_gpu` 达到 **`31.3~31.7 TFLOPS`（4.33~4.38 ms，约 93%~94% cuBLAS FP32）**，且 Nsight Compute 所有内存/冲突/对齐警告全部清零。

| 指标 | 初版 `32×32×4`<br>`gemm_report` (`1024×2048×1024`) | 第 4 关 `wt_trans`<br>`gemm_report1` (`4096³`) | **最终版 (5+6A+6B)**<br>**`gemm_report2` (`4096³`)** | 优化收益来源 |
|---|---:|---:|---:|---|
| **FP32 Roofline 峰值占比** | `43%` (`19.6 T`) | `64%` (`30.2 T`) | **`66%` (`31.5 T`)** | +55%~61% 提速 |
| **FMA 管线活跃度** | `46.1%` | `71.2%` | **`73.6%`** (`IPC 3.18/4.0`) | 从 LSU 瓶颈翻身为计算主导 |
| **LSU 管线占比** | `71.6%`（严重卡死） | `42.5%` | **`41.3%`** | Warp Tiling + 8×8 彻底解放 SMEM |
| **Issue Slots Busy** | `60.2%` | `76.2%` | **`77.4%`** | 调度器发射槽利用率大幅提高 |
| **NCU 锁频耗时 (`4096³`)** | — | `4.65 ms` | **`4.49 ms`** | 阶段 5+6 净提速 +3.6% |
| **`MIO Throttle`** | `3.26` | `0.15` | **`0.12`** | 暴降 96%，SMEM 发射队列不再堵车 |
| **`Barrier` 停顿** | `1.21` | `0.20` | **`0.32`** | `BK=16` 实现 2 CTA/SM 互相隐藏同步 |
| **`Short Scoreboard`** | `1.11` | `0.59` | **`0.18`** | 寄存器双缓冲 + `ar[0]/br[0]` 语序前移 |
| **`Long Scoreboard`** | `0.06` | `0.025` | **`0.028`** | 双路异步（A 记分牌 + B `cp.async`）藏满延迟 |
| **全局写放大 (Excess Sectors)** | `786,432` (`24%`) | `0` | **`0`** | Epilogue `float4` 向量化写回 |
| **`STS` Bank Conflict** | — | `17,243,137` (2-way) | **`307,371` (`0.04%`)** | 转置 XOR Swizzle 彻底清零 |
| **`L2 Cache` 命中率** | `81.1%` (全装 L2) | `77.11%` | **`89.72%`** | CTA Swizzling (`GROUP_M=8`) +12.6% |
| **DRAM 显存流量** | `103 GB/s` | `233.04 GB/s (26.0%)` | **`104.32 GB/s (11.65%)`** | CTA Swizzling 砍掉 55% DRAM 流量 |
| **寄存器 / SMEM / Local Spill** | `56 / 65.5 KiB / 0` | `127 / 33.3 KiB / 0` | **`124 / 32.8 KiB / 0`** | 无 padding、无溢出、稳驻 2 CTA/SM |
| **分支指令数** | — | `31.87 M` | **`19.22 M`** | `full_tile` 快路径砍掉 40% 分支 |

---

## 二、完整优化路径（每一步：怎么写 / 为什么 / 解决了什么）

```mermaid
flowchart TD
    S0["起点: 32×32×4 双缓冲 (19.6 TFLOPS / 43% peak)<br/>瓶颈: SMEM:FMA=12:8 硬上限 + 标量写C + 1 CTA/SM"]
    S1["第1关: float4 写回C + __restrict__ / __launch_bounds__<br/>20.5 TFLOPS · 全局写放大 4× → 1×"]
    S2["第2关: 寄存器双缓冲 ar[2]/br[2] + #pragma unroll<br/>验证 1024 线程受限于 64 regs & 12:8 上限"]
    S3["第3关: 256线程 + Warp Tiling (4×2 Warps, 4×8 Lanes, BK=16)<br/>24.5 TFLOPS · 2 CTA/SM · B侧 0 Bank 冲突"]
    S4A["第4关 路线A: A转置写 sa[16][132] + LDG→Compute→STS<br/>30.2 TFLOPS (64% peak) · A/B 双路 0 读冲突 LDS.128"]
    S4B["第4关 路线B (对照实验): A不转置全 cp.async + XOR Swizzle<br/>25.0 TFLOPS · 沿K读囤32个A寄存器+额外地址计算，慢于路线A"]
    S5["第5关: ar[0]/br[0] 语序前移 + full_tile 快路径<br/>31.5 TFLOPS · Short Scoreboard -70%, 分支 -40%"]
    S6A["第6关A: 去padding sa[16][128] + 转置 XOR Swizzle r^(c*2)<br/>STS Bank Conflict 1724万 → 30万 (清零)"]
    S6B["第6关B: CTA / Block Swizzling (GROUP_M=8)<br/>L2 命中率 77.1% → 89.7% · DRAM 流量 -55% · ~94% cuBLAS"]

    S0 --> S1 --> S2 --> S3
    S3 --> S4A --> S5 --> S6A --> S6B
    S3 -.对照体验.-> S4B
```

### 起点诊断：为什么原版 `32×32×4`（`gemm_double_buffer_gpu`）卡死在 43%？
1. **结构性 SMEM 带宽上限（最大元凶）**：
   - 虽然原版几乎 0 Bank Conflict（同 Warp 共享同一 `threadIdx.y`，读 A 全广播），但 `4×4` 计算访存比太低。
   - 按 SASS 每 2 步 `kk`：读 A 需 `4 × LDS.64`（4 wavefronts），读 B 需 `2 × LDS.128`（32 线程 × 16B = 512B → 8 wavefronts），共 **12 个 SMEM 周期**；但 `32` 条 `FFMA` 在单 SM（4 warp-FFMA/cycle）上只需 **8 个 FMA 周期**。
   - **SMEM : FMA = 12 : 8 = 1.5 : 1** → 就算消灭所有停顿，FP32 利用率理论上也绝不可能超过 `8/12 = 66.7%`，直接导致 `MIO Throttle = 3.26`。
2. **单 Block/SM + 尾效应**：`1024` 线程 + `64 KiB` SMEM 把每 SM 驻留卡死在 1 Block，导致 `__syncthreads()` 无法被其他 Block 隐藏（`Barrier = 1.21`）。
3. **写回 C 非合并**：逐元素判断 `if (gr < m && gc < n)` 导致 16 条标量 `STG.E`，步长 4 造成每个 32B sector 仅写 8B（4× 写放大，`786,432` 多余 sector）。

### 反面教材：为什么不能只改宏成 `16×16×8`？
直接把 `TILE_X=16, TILE_Y=16, REG_TILING=8` 而不改结构，性能反而从 `19.6` 跌到 `15.2~16.2 TFLOPS`：
- **Warp 被折成 `2×16`**：A 侧跨 8 行撞成 **2-way 冲突**（16 wavefronts），B 侧步长 8 floats 撞成 **4-way 冲突**（8 wavefronts），每步 24 wavefronts vs 16 FMA 周期，SMEM:FMA 依然是 `1.5:1`；
- **NVCC 放弃展开 `kk`** + 活跃 Warp 减半（每调度器仅 2~4 warps），藏不住每步 ~25 cycle 的 `LDS` 延迟；
- 标量写回步长变 8，退化为 **8× 写放大**（4B/32B = 12.5%）。

### 第 1 关：向量化 Epilogue（`float4` 写回）+ 限定符
- **怎么写**：加上 `__launch_bounds__`、`const float* __restrict__`；写回前统一检查对齐条件，满足时用 `make_float4` 强转 `float4*` 写入，否则退化标量循环。
- **为什么必须同时检查 3 个条件**：`gr < m && gc + 3 < n` 只保证不越界；必须加上 **`n % 4 == 0`** 且 **`(uintptr_t(c) & 15u) == 0`** 才能保证每一行 `(gr * n + gc) * 4` 都是 16 字节对齐，否则 `STG.E.128` 会报 `cudaErrorMisalignedAddress`。
- **解决了什么**：16 条标量 `STG.E` → 4 条 `STG.E.128`，全局写放大归零（`19.6 → 20.5 TFLOPS`）。

### 第 2 关：寄存器双缓冲（`ar[2][RT], br[2][RT]`）+ `#pragma unroll`
- **怎么写**：与 Global → Shared 双缓冲对称，进 `kk` 循环前预读 `kk=0` 到 `slot 0`；展开后的 `kk` 循环内先预取 `kk+1` 到 `r_next`，再用 `r_cur` 算外积。
- **为什么必须 `#pragma unroll`**：GPU 寄存器编号写死在指令字里，**不支持运行期动态下标**。不展开时 `ar[r_cur][ii]` 会被迫溢出到 Local Memory（`LDL/STL`）。
- **解决了什么**：练熟单线程延迟隐藏写法，并用实测证实 `1024` 线程下寄存器顶死 `64` 上限、且 `32×32×4` 已被 SMEM 吞吐封顶，必须换结构。

### 第 3 关：256 线程 + Warp Tiling（`gemm_warp_tiling_gpu`）
- **怎么写**：`BM=128, BN=128, BK=16`，启动一维 `dim3(256)`（8 Warps，SMEM = `32 KiB`，支持 **2 CTA/SM**）；8 个 Warp 排成 `4×2`（每 Warp `32×64`），Warp 内 32 线程排成 `4×8`，每线程算 **`2×2` 个 `4×4` 象限子块**（存在 `acc[8][8]` 里）。
- **为什么拆成 `2×2` 个 `4×4` 而不是连续 `8×8`**：让同一排 8 个 `lane_n` 紧挨着连续读 8 个 `float4` = 32 floats，正好铺满全部 32 个 SMEM Bank（0 冲突！），再统一 `+32` 读右半边；写回 C 时同样 100% 合并成 16 条 `STG.E.128`。
- **解决了什么**：B 侧 4-way 冲突归零、单线程算力密度 ×4、单 SM 驻留 2 CTA，吞吐直接从 `20.1 → 24.5 TFLOPS`（+22%）。

### 第 4 关：消除 A 侧 4-way Bank Conflict（路线 A vs 路线 B 实测对比）
Stage 3 里 `sa[128][16]` 每行 16 floats，`lane_m = 0,1,2,3` 读第 `0,4,8,12` 行，偏移 `0,64,128,192` 全模 32 余 0，造成 A 侧 **4-way 冲突**。两条解法都亲手写了并实测对比：

- **路线 A（胜出，`gemm_wt_trans_gpu` → `30.2 TFLOPS`）**：
  - **怎么写**：把 `sa` 转置存为 `[2][16][128]`（最初带 `+4` padding 为 `[16][132]`）；B 继续 `cp.async`，A 拆成 `load_a_to_reg`（读进单份定长引用 `float (&dst)[8]`）和 `store_a_transpose`（转置写进 `sa[next]`）。
  - **核心流水线排布（记分牌前后夹击）**：
    ```
    ① 计算前：发起 B 的 cp.async + 发起 A 的 LDG.128 到 a_temp[8]（只发请求给寄存器上锁，不消费！）
    ② 中间：全速跑完 Compute cur（1024 条 FFMA 全程不碰 a_temp，记分牌 0 阻塞，后台并行把 A/B 搬到位！）
    ③ 计算后：此时 a_temp 早已解锁到账，0 等待执行 store_a_transpose(sa[next], a_temp) + wait_prior(0) + __syncthreads()
    ```
  - **为什么 `a_temp` 不能写成 `a_temp[2][8]`**：外层 `tile` 是运行期循环，`a_temp[next]` 属于运行期动态下标，会触发 Local Spill；而 `a_temp` 在单轮 `tile` 内用完即弃，单份 `float a_temp[8]` 就够了。
  - **解决了什么**：转置后 A 和 B 一样沿 M 方向读 `LDS.128`（0 冲突），A 寄存器只需 `16` 个（`REG=127, LOCAL=0`），`4096³` 直接飙到 `30.2 TFLOPS`（64% 峰值）。
- **路线 B（对照，`gemm_wt_swizzle_gpu` → `25.0 TFLOPS`）**：
  - **怎么写**：A 不转置、全走 `cp.async`，写入 `sa[r][c ^ (((r>>2)&3)*4)]`，读取时因 `((r>>2)&3) == lane_m`，列号为 `(((k_next >> 2) ^ lane_m) * 4) + (k_next & 3)`（**必须把 `+ (k_next & 3)` 写在异或外**，否则 NVCC 证明不了连续地址，会退化成 128 条标量 `LDS`！）。
  - **为什么慢于路线 A**：沿 K 方向做 `LDS.128` 需要一次囤 4 步 `kk` × 8 行 = 32 个 A 寄存器（寄存器顶死 128），且内层多了 `IADD3` 算 swizzle 地址、每 4 步突发 8 条 `LDS.128`。

### 第 5 关：主循环语序前移 + `full_tile` 零分支快路径
- **怎么写**：
  1. 在 `for (tile)` 开头，**先**把 `sa[cur][0]` 和 `sb[cur][0]` 预取进 `ar[0], br[0]`，**再**执行 `if (has_next)` 里的 `load_a_to_reg` + `copy_tile_async` + `__pipeline_commit()`；
  2. 给 `copy_tile_async` 加 `#pragma unroll`，并与 `load_a_to_reg` 一样把 `aligned16` 和块级 `full_tile = (row_0 + ROWS <= rows) && (col_0 + COLS <= cols)` 外提到循环外面，完整 tile 走无越界分支、3 参数 `__pipeline_memcpy_async(..., 16)` 极速路径。
- **解决了什么**：
  - 用搬运下一块的指令免费掩盖了每个 tile 开头 `kk=0` 的 ~25 cycle `LDS.128` 延迟（NCU `Short Scoreboard` 从 `0.59` 暴降到 **`0.18`**）；
  - 彻底消除运行期循环跳转和 `@!PT LDS RZ` 占位指令（分支数 `31.9M → 19.2M`，`30.2 → 31.5 TFLOPS`）。

### 第 6 关 A：转置版 XOR Swizzle（去 padding、清零 `STS` 冲突）
- **为什么之前 `+4` padding 仍有 2-way `STS` 冲突**：`store_a_transpose` 中 `tid = 0,1,2,3` 分别写 `dst[0][0], dst[4][0], dst[8][0], dst[12][0]`；跨度 `132` 时 `4×132 % 32 = 16`，导致 `0,8` 撞 Bank 0、`4,12` 撞 Bank 16（2-way 冲突，1,724 万次）。
- **怎么写**：去掉 `+4` padding 回到 `sa[2][16][128]`（省 0.5 KiB，重回 `32 KiB`）：
  - **写入**：`int r0 = r ^ (c * 2);` → `dst[c + j][r0] = src[round * 4 + j];`
  - **读取**：`int mask = ((kk + 1) >> 2) * 8;` → 读 `sa[cur][kk + 1][(row_0 ^ mask) + ii]` 和 `sa[cur][kk + 1][(row_1 ^ mask) + (ii - 4)]`（Prologue `kk=0` 时 `mask=0` 无需修改）。
- **解决了什么**：`STS` Bank Conflict 从 **1,724 万次 → 30.7 万次（0.04%）**，波形数砍半，同时 `LDS.128` 保持 64 条 0 冲突，寄存器还从 127 降到 124。

### 第 6 关 B：CTA / Block Swizzling（L2 Cache 亲和度优化）
- **为什么需要它（固定面积求最小周长原理）**：
  - `4096³` 的 Grid 是 `32×32 = 1024` 个 Block，每条 A（`128×4096`）和每条 B（`4096×128`）各占 **`2 MB`**；RTX 5070 Ti 一波同时运行 `70 × 2 = 140` 个 Block。
  - 默认行优先发射时，140 个并发 Block 铺成 `5 × 32` 细长条，同时摸 `5` 条 A（10 MB）+ 全部 `32` 条 B（64 MB）= **`74 MB >> 50 MB L2`**，导致 B 刚读完就被踢出 L2；
  - 用 `GROUP_M = 8` 把 140 个并发 Block 捏成 `8 × 18` 近似方形区域（`16 + 36 = 52 MB`），大幅提升同一列 B 的实时 L2 复用。
- **怎么写**：仅在 kernel 开头加 7 行块坐标重映射，用 `pid_m / pid_n` 替代 `blockIdx.y / blockIdx.x`，主循环一字不改。
- **解决了什么**：L2 命中率 **`77.11% → 89.72%`（+12.6%）**，DRAM 显存流量 **`233 GB/s → 104 GB/s`（-55%）**！

---

## 三、核心映射方式速查手册（防遗忘）

### 1. Grid 级：CTA Swizzling 块坐标重映射
```cpp
int pid              = blockIdx.y * gridDim.x + blockIdx.x;
int num_pid_in_group = GROUP_M * gridDim.x;
int group_id         = pid / num_pid_in_group;
int first_pid_m      = group_id * GROUP_M;
int group_size_m     = min(GROUP_M, static_cast<int>(gridDim.y) - first_pid_m);
int in_group         = pid % num_pid_in_group;
int pid_m            = first_pid_m + (in_group % group_size_m); // 竖着排：模高得行
int pid_n            = in_group / group_size_m;                 // 竖着排：除高得列
int row_blk          = pid_m * WT_BM;
int col_blk          = pid_n * WT_BN;
```
> 记忆口诀：横着排看行宽 `W`（行=`id/W`, 列=`id%W`）；竖着排看列高 `H`（列=`id/H`, 行=`id%H`）。

### 2. Block / Warp 级：同一个 Warp 的“三重身份”
`__syncthreads()` 是分界线——同步前大家按**显存连续方向**当搬运工，同步后瞬间变阵按 **`C` 块几何**当计算工：

| 阶段 | Warp 0 (32 线程) 队形 | 坐标公式 | 访存特征 |
|---|---|---|---|
| **① 搬 A (`128×16`) → 转置写 `sa[16][128]`** | 读 A：`8行 × 4列(float4)`<br>写 `sa`：`4个k行 × 8个m列`（2 轮） | `idx = tid + round * 256`<br>`r = idx / 4`, `c = (idx % 4) * 4`<br>`r0 = r ^ (c * 2)`<br>写 `sa[c + j][r0]` | 4 线程合并读 1 行 A（64B）；<br>`c=0,4,8,12` 经 `^ (0,8,16,24)` 落进 4 个 8-Bank 桶，**STS 0 冲突** |
| **② 搬 B (`16×128`) → 直写 `sb[16][128]`** | `1整行 × 32列(float4)`（2 轮） | `idx = tid + round * 256`<br>`r = idx / 32`, `c = (idx % 32) * 4`<br>`cp.async` 直写 `sb[r][c]` | 32 线程合并读整行 B（512B），0 寄存器中转，0 冲突 |
| **③ 计算外积 & 写回 C (`128×128`)** | 8 Warp 排 **`4×2`**（每 Warp `32×64`）；<br>Warp 内 32 线程排 **`4×8`**；<br>每线程 **`2×2` 个 `4×4` 子块** | `warpid = tid / 32`, `laneid = tid % 32`<br>`warp_row = (warpid / 2) * 32`<br>`warp_col = (warpid % 2) * 64`<br>`row_0 = warp_row + (laneid / 8) * 4`, `row_1 = row_0 + 16`<br>`col_0 = warp_col + (laneid % 8) * 4`, `col_1 = col_0 + 32` | 读 A：`mask = (kk>>2)*8`，`sa[kk][(row^mask)+i]` → 2×`LDS.128` 0 冲突；<br>读 B：`sb[kk][col+j]` → 2×`LDS.128` 0 冲突；<br>写 C：4 块 `4×4` → 16×`STG.E.128` 100% 合并 |

### 3. 通用三步法：手推任意 XOR Swizzle
1. **找组号 `g`**：看同一条指令里哪几组线程撞在了同一批 Bank（如 `c=0,4,8,12` 对应 `g = kk >> 2 ∈ {0..3}`）；
2. **算桶偏移 `mask`**：每组自己已占 `B` 个连续 Bank（如 `r=0..7` 占 `B=8` 个），则 `mask = g * B`（即 `c * 2` 或 `(kk >> 2) * 8`）；
3. **保向量化**：只要 `B` 是 4 的倍数，`mask` 低 2 位恒为 `00`，读取时把连续偏移 `+ i` 写在异或外面 `(base ^ mask) + i`，既保 16B 对齐又能让 NVCC 合并 `LDS.128`。

---

## 四、关键底层原理与工程避坑清单

1. **`LDG` 本身是非阻塞的，区别于 `cp.async` 的是“过不过寄存器”**：
   - `LDG` 发射只占 1 周期，在记分牌给目标寄存器上锁；只有后续指令真正**读**该寄存器时才会触发 `Long Scoreboard` 停顿。把计算夹在 `LDG` 和 `STS` 中间，就能纯软件实现无阻塞双缓冲；
   - `cp.async`（`__pipeline_memcpy_async`）目标**必须是 `__shared__`**（绝不能传寄存器数组指针），优势是 0 中转寄存器、单条指令、可绕过 L1，但不能边搬边转置。
2. **局部数组入参用定长引用 `float (&dst)[8]`，且严禁运行期动态下标**：
   - 裸指针 `float*` 语义上是 Generic Pointer，且不要写成指向数组的指针 `float (*dst)[8]`；定长引用 + `#pragma unroll` 确保 SROA 100% 留驻寄存器。
3. **行主序 vs 列主序（cuBLAS 调法）**：
   - cuBLAS 沿用 Fortran/BLAS 的列主序约定，性能上与行主序完全对称；行主序 `C(m×n) = A(m×k) * B(k×n)` 无需转置数据，直接交换 `A/B` 与 `m/n` 调用 `cublasSgemm(..., CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, dev_b, n, dev_a, k, &beta, dev_c, n)` 即可（并设 `CUBLAS_PEDANTIC_MATH` 锁死纯 FP32 公平对比）。
4. **大矩阵精度校验与稳频测试**：
   - `K=4096` 且输入 `[0, 10]` 时输出约 `10^5`，FP32 仅 1 ULP 就达 `0.0078`，固定绝对误差 `1e-2` 会误报 `WRONG`，应改用相对误差 `atol + rtol * |ref|` 并用 `cublas_fp32` 秒级校验；
   - Windows 消费级显卡受 GPU Boost 睿频与 WDDM 抢占影响，裸跑波动较大，可用管理员命令 `nvidia-smi -lgc 2500,2500` 锁频测试（测完 `nvidia-smi -rgc` 恢复），或对比同进程下 `mine / cublas_fp32` 相对比例。

---

## 五、当前剩余差距与下一步方向

- **为什么离 `cublas_fp32` 还差最后 ~6%？**  
  `gemm_report2` 中所有访存与冲突停顿均已归零，排第一的残留停顿是 **`Dispatch Stall (0.58)`**（寄存器堆 Bank Conflict / 多操作数读取口竞争），加上 `14.7%` 的非 `FFMA` 辅助指令占比。NVIDIA 官方 `cublasSgemm` 靠手写 SASS 汇编手工分配寄存器编号与 `.reuse` 复用位才榨出这最后 ~5%~6%。
- **后续进阶方向**：
  1. **Tensor Core 赛道（最大算力飞跃）**：保留本文全部架构（Warp Tiling + 双缓冲 + XOR Swizzle + CTA Swizzling），把最内层 `FFMA` 换成 `wmma` / `mma.sync`（TF32 / FP16 / BF16），突破 CUDA Core 天花板；
  2. **FP32 微调**：测试 `GROUP_M = 16`、蛇形外积顺序提升寄存器 `.reuse` 命中率、或 3-stage pipeline 适配更大矩阵。
