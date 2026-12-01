# Day 1 · CUDA Programming Fundamentals

独立实现 FP32 向量加法，在 GPU 上验证结果并比较不同线程块大小的性能。

## 实验 01 · 正确性

用每块 256 个线程分别测试 `N=1024` 和 `N=1000`，逐元素比较 GPU 与 CPU 的结果。第二组用于验证最后一个线程块的边界检查。

写好 `vector_add.cu` 后，在本目录编译运行。

```bash
mkdir -p build
nvcc -O2 -arch=sm_120 vector_add.cu -o build/vector_add
./build/vector_add
```

## 实验 02 · Benchmark

通过正确性验证后，编写 `vector_add_bench.cu`。参数、计时口径和结果记录在 [benchmark.md](benchmark.md)。

```bash
mkdir -p build
nvcc -O2 -arch=sm_120 vector_add_bench.cu -o build/vector_add_bench
./build/vector_add_bench
```

## 学习资料

- [PMPP 第 5 版第 2 章阅读笔记](../../notes/2026-11-29-异构数据并行计算.md)
- [GPU MODE Lecture 3](https://github.com/gpu-mode/lectures/tree/main/lecture_003)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
