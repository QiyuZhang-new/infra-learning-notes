# Day 1 · 实验笔记

阅读笔记见 [PMPP 第 2 章 · 异构数据并行计算](../../notes/2026-11-29-异构数据并行计算.md)。

## 手写与调试记录

- 第一版把 `cudaMalloc`、`cudaMemcpy`、`cudaFree` 写进了 `__global__` 内核，并在核内启动另一个内核，编译失败。根因是 host/device 职责混淆。
- 修正为：`__global__ vecaddkernel` 只负责 `c[idx] = a[idx] + b[idx]`；普通主机函数 `vec_add` 负责分配设备内存、H2D 复制、启动内核、D2H 复制和释放。
- `N=1000` 不是 256 的整数倍：4 个块共 1024 个线程，靠 `if (idx < n)` 让最后 24 个线程不工作。
- 环境：RTX 5070 Laptop（sm_120），CUDA 13.1.115。
- 编译与运行：

```bash
nvcc -O2 -arch=sm_120 vector_add.cu -o vector_add
./vector_add
```

实测输出：

```text
n=1024 blockSize=256 passed.
n=1000 blockSize=256 passed.
```

- 后续修正：`vec_add` 增加 `blockSize` 参数；比较改用 `std::fabs`；失败路径补上 `delete[]`。重新编译后两组仍通过。

## 正确性验证

| 向量长度 | Block Size | CPU 对比结果 |
| ---: | ---: | --- |
| 1024 | 256 | 通过（逐元素对比，容差 1e-5） |
| 1000 | 256 | 通过（容差 1e-5）；验证了最后一个线程块的边界检查 |

## 自测与待解问题

- `blockSize` 已从 `run_case` 传入 `vec_add`，实验 02 可以直接复用。
- 正确性比较原用未限定的 `abs`，在 libstdc++ 下实际命中 `::abs(int)`：`abs(-0.5f)` 得到 `0`，会把小于 1 的浮点误差截断，存在假通过风险。已改为 `std::fabs`：

  ```cpp
  auto a = abs(-0.5f);        // int 0
  auto b = std::fabs(-0.5f);  // float 0.5
  ```
- `run_case` 成功和失败路径都已 `delete[]`；后续可改用 `std::vector` 或 RAII 简化资源管理。
- 实验 02 完成 3 次重复（每档取中位数）：512 最快（0.6405 ms，314.3 GB/s），32 最慢（0.6619 ms，304.2 GB/s），差距约 3.3%；64/128/256 在 0.642–0.650 ms。详见 [benchmark.md](benchmark.md)。
- 64/128 在第一次运行中出现约 15% 的异常波动，说明单次测量不可靠；32/256/512 三次波动约 1%。下一步应增加重复次数并记录 GPU 时钟/温度。
- `compute-sanitizer` 在当前 WSL/WDDM 环境报 “Failed to initialize WDDM debugger interface”，未能完成内存检查；这是工具初始化问题，不是检测到 kernel 错误。
- 下一步：PMPP 第 3 章多维网格 + 2D image blur 实验。
