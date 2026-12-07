# ncnn2c — ncnn 的纯 C 语言重写 / A Pure-C Rewrite of ncnn

[![Language](https://img.shields.io/badge/language-C99-blue)]()
[![License](https://img.shields.io/badge/license-BSD--3--Clause-green)]()
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Android%20%7C%20Windows-lightgrey)]()

---

## 中文简介

### 这是什么
多年前做的一个项目，在文件夹里吃灰，给大家一个不同的思路。
当时为了嵌入式产品线，能随NCNN快速的迭代。把算法工程师和嵌入式产品拉到一个时空。
在windows,linux,QSEE,L4等平台验证过。
**ncnn2c** 是腾讯开源推理框架 [ncnn](https://github.com/Tencent/ncnn) 的 **纯 C 语言重写版本**。

ncnn 原本使用 C++ 编写。为了在缺少 C++ 运行时（no libstdc++ / no STL / no exceptions / no RTTI）的嵌入式环境中部署，作者将 ncnn 的核心代码逐层翻译为 C99，并自行重写了它所依赖的 C++ 标准库组件（`vector`、`list`），最终得到一个 **不依赖任何 C++ 运行时** 的自包含推理库。

项目的目标场景是**指纹特征提取**等端侧视觉任务：加载 ncnn 格式的 `.param` + `.bin` 模型，在 x86 SSE/AVX2 或 ARM 上完成推理，输出关键点坐标与特征描述子。

### 为什么用 C 重写

| 目标 | 说明 |
|------|------|
| **零 C++ 运行时依赖** | 不需要 libstdc++，产物为纯 C 静态/动态库，可直接烧录进固件 |
| **无异常 / 无 RTTI** | 内存分配失败走显式返回值检查，不依赖 C++ 异常机制 |
| **可预测的内存行为** | 全部使用定长结构体 + 手动引用计数，无隐藏分配 |
| **跨平台** | Linux / Android / Windows 三平台同一份代码，仅通过宏区分路径与 SIMD 后端 |

### 已实现的能力

- **23 个算子层**完整移植：`BatchNorm` `Bias` `Crop` `Convolution` `Input` `Padding` `ReLU` `Scale` `Sigmoid` `Permute` `InstanceNorm` `Split` `BinaryOp` `Reduction` `Concat` `Slice` `Pooling` `Reshape` `MemoryData` `UnaryOp` `Softmax` `ROIAlign` `Noop`
- **x86 SIMD 加速**：1x1 / 3x3 / 5x5 / 7x7 卷积的 SSE 与 AVX2 实现，Winograd F(2,3) / F(4,3) 变换，im2col + SGEMM 通用路径
- **INT8 量化推理**：权重 int8 载入、量化 / 反量化 / 重定标 op 融合
- **自有 C++ 标准库替代品**：`lib/vector.c` `lib/list.c`（参考 GLib 设计）
- **参考 ncnn 原生模型格式**：可直接加载 ncnn 转换出的 `.param`（文本拓扑）与 `.bin`（权重）
- **稳定 C ABI**：`cnnfinger_*.h` 全部 `extern "C"` 包裹，可直接被 C / C++ / JNI / Python ctypes 调用

### 目录结构

```
ncnn2c/
├── makefile              # 构建脚本（gcc 编译 .c，g++ 仅编译 main.cpp）
├── c语言重写C++          # ★ C++ → C 的改写规范与经验总结（重要设计文档）
├── lib/                  # 自实现的 C++ 标准库替代品
│   ├── vector.c/.h       #   vector：定长元素 + init/free 回调的动态数组
│   └── list.c/.h         #   list：双向链表（GLib 风格）
├── src/                  # 核心框架
│   ├── mat.c/.h          #   Mat：张量（引用计数内存管理）
│   ├── blob.c/.h         #   Blob：图的节点（生产者/消费者）
│   ├── net.c/.h          #   Net / Extractor：模型加载与推理驱动
│   ├── layer.c/.h        #   Layer 基类（函数指针虚表）+ 层注册表
│   ├── layer_type.h      #   层类型枚举
│   ├── layer_registry.h  #   层名 → 工厂函数映射表
│   ├── layer_declaration.h # 层工厂声明（自动生成风格）
│   ├── option.c/.h       #   Option：推理开关（线程数、int8、winograd…）
│   ├── paramdict.c/.h    #   ParamDict：解析 .param 中的键值参数
│   ├── modelbin.c/.h     #   ModelBin：读取 .bin 权重
│   ├── allocator.h       #   Allocator / PoolAllocator（16 字节对齐）
│   ├── platform.h        #   平台开关宏（NCNN_STRING / NCNN_PIXEL …）
│   ├── fp_utils.h        #   bool / MIN / MAX 等小工具
│   ├── mat_pixel.c       #   像素格式转换（YUV420SP → RGB 等）
│   ├── mat_pixel_resize.c#   双线性 / 双三次缩放
│   ├── cnnfinger.c/.h    # ★ 对外业务 API（模型初始化 + 特征提取）
│   └── main.cpp          # 演示程序（C++，仅此一个 .cpp）
├── src/layer/            # 23 个算子实现，每层一个 .c + .h
│   └── x86/              # x86 SIMD 卷积核（头文件内联实现）
│       ├── convolution_sgemm.h      # im2col + SGEMM 通用路径（SSE/AVX2）
│       ├── convolution_1x1.h        # 1x1 卷积
│       ├── convolution_3x3.h        # 3x3 卷积 + Winograd
│       ├── convolution_5x5.h        # 5x5 卷积
│       ├── convolution_7x7.h        # 7x7 卷积
│       └── *_int8.h                 # 对应的 INT8 量化版本
└── models/               # 示例模型
    ├── det/  FingerPrint.param/.bin  # 关键点检测网络（33 层）
    └── roi/  FingerPrint.param/.bin  # RoIAlign 特征提取网络（6 层）
```

### 构建

```bash
# 生成可执行程序 testncnn（默认，DBG_ENABLE=1 调试模式）
make

# 生成共享库 getncnn.so（将 makefile 中 BUILDEXE 置 0）
# edit makefile: BUILDEXE = 0
make

# 发布模式：-O2 + OpenMP 多线程（将 makefile 中 DBG_ENABLE 置 0）
make
```

makefile 关键开关：

| 变量 | 取值 | 作用 |
|------|------|------|
| `BUILDEXE` | `1` / `0` | `1` → 链接为可执行文件 `testncnn`；`0` → 链接为共享库 `getncnn.so` |
| `DBG_ENABLE` | `1` / `0` | `1` → `-O0 -g` 调试；`0` → `-O2 -fopenmp` 发布模式 |
| `CC` / `CPP` | `gcc` / `g++` | C 与 C++ 编译器（仅 `main.cpp` 使用 g++） |

依赖：GNU Make、GCC（支持 OpenMP）、可选 pthread。

### 快速开始

对外接口集中在 [src/cnnfinger.h](src/cnnfinger.h)，全部为稳定 C ABI：

```c
#include "cnnfinger.h"

/* 1. 初始化模型句柄：加载 models/det/FingerPrint.{param,bin}
 *    inputname = "data"，outputname = "crop2" */
cnnfinger_handle det = cnnfinger_init("./models/det", "FingerPrint",
                                       "data", "crop2", 2048);
if (!det) { /* 加载失败 */ }

/* 2. 推理：输入 float 数据（w × h），输出特征缓冲区 */
void *outbuf = NULL;
int   outlen = 0;
cnnfinger_get_raw_feature(det, img_data, 176, 176, &outbuf, &outlen);

/* 3. 使用并释放 */
free(outbuf);
cnnfinger_deinit(det);
```

多输入 / 多输出模型使用 `cnnfinger_init2` 与 `cnnfinger_get_raw_feature2`：

```c
/* 最多 3 个输入、3 个输出；输入类型 1 = 向量，3 = 三维图像 */
cnnfinger_handle roi = cnnfinger_init2("./models/roi", "FingerPrint",
                                        "data", "coord1", NULL,   /* 输入 */
                                        "roialign1", NULL, NULL, /* 输出 */
                                        2048);

inputdata in;
in.count = 2;
in.type[0] = 3;                       /* 图像: 22×22×256 */
in.type[1] = 1;                       /* 向量: 4 个 ROI 坐标 */
init_inputrawdata(&in.data[0], feat_map, 22, 22, 256, sizeof(float));
init_inputrawdata(&in.data[1], input_pts, 1, 1, 4, sizeof(float));

void *out = NULL; int l1 = 0, l2 = 0, l3 = 0;
cnnfinger_get_raw_feature2(roi, &in, &out, &l1, &l2, &l3);
```

### 业务流水线（以指纹为例）

[src/main.cpp](src/main.cpp) 演示了完整的四段式流程：

1. **检测**（`models/det`）：输入 176×176 灰度图 → 22×22×256 特征图 + 256 个关键点坐标
2. **网格对齐**：关键点叠加 22×22 网格偏置 → 归一化坐标
3. **RoI 提取**（`models/roi`）：以每个关键点为中心裁 5×5 区域，经 `ROIAlign` 得 5×5×256
4. **描述子**：1×1×128 卷积 + 逐通道仿射校正 + L2 归一化 → 256×128 特征矩阵

### C++ → C 的改写约定

完整规范见仓库根目录的 [`c语言重写C++`](c语言重写C++)。核心规则：

| C++ 概念 | C 语言等价写法 |
|----------|----------------|
| 方法重载 | 不支持重载 → 函数名加参数类型后缀，如 `Mat_vec_create` / `Mat_image_create` |
| 普通成员函数 | 首个参数传结构体指针，命名 `类名_函数名`，如 `Mat_release(&m)` |
| 构造函数 / 析构函数 | 拆为全局函数：`X_init(x)`、`X_deinit(x)`、`X_default_init()` |
| `virtual` 方法 | 结构体内嵌函数指针，基类先赋默认实现，子类覆盖（见 `layer.h` 的 `Layer` 结构） |
| 继承 | 结构体内嵌基类结构体作为第一个成员，如 `Convolution_x86` 内嵌 `Convolution conv` |
| `std::vector` | 自实现 `lib/vector.c`，元素定长 + `init_func`/`free_func` 回调 |
| `std::list` | 自实现 `lib/list.c`，GLib 风格双向链表 |
| 引用计数 | C++ 中析构函数自动减引用计数；C 中需**手动**调用 `Mat_addref` / `Mat_release` / `Mat_assignment` |

> ⚠️ **内存管理要点**：`Mat` 采用引用计数。C 语言没有作用域析构机制，因此凡是 `Mat_vec_init` / `Mat_image_init` / `Mat_dim_init` / `Mat_packed_*_init` / `Mat_clone` / `Mat_from_float16` 等创建出来的 `Mat`，都**必须显式**调用 `Mat_release` 释放。赋值时需区分左值 / 右值 / 临时变量，详见 `c语言重写C++` 第 7、8 条。

### 已知限制

- **未实现** Vulkan GPU 后端与 ARM NEON 后端（`Option.use_vulkan_compute` 恒为 0）
- `ConvolutionDepthWise` 仅有头文件声明，**未实现且未注册**到层表
- `Option.num_threads` 硬编码为 1（`get_cpu_count()` 未实现）；OpenMP pragma 已保留，需 `DBG_ENABLE=0` 才会编译进 `-fopenmp`
- 打包布局（packing layout）尚未在各层落地
- 调试信息大量 `fprintf(stdout, ...)` 打印，发布前需清理
- `cnnfinger_get_mat_feature()` 为空实现

### 许可

本项目移植自 [ncnn](https://github.com/Tencent/ncnn)，遵循 **BSD 3-Clause** 许可协议。
`lib/vector.c` / `lib/list.c` 参考 [GLib](https://developer.gnome.org/glib/) 设计，同样为 BSD 兼容许可。

---

## English Introduction

### What is this
A project I worked on many years ago, and I found dust in a folder, giving everyone a different perspective.
At that time, in order to have an embedded product line that could iterate quickly with NCNN. Bring algorithm engineers and embedded products together in time and space.
Verified on platforms such as Windows, Linux, QSEE, L4, etc.
**ncnn2c** is a **pure-C rewrite** of [ncnn](https://github.com/Tencent/ncnn), Tencent's open-source mobile inference framework.

ncnn was originally written in C++. To deploy into embedded targets that lack a C++ runtime (no libstdc++, no STL, no exceptions, no RTTI), the author translated ncnn's core layer by layer into C99 and re-implemented the C++ standard-library components it depends on (`vector`, `list`). The result is a **self-contained inference library with zero C++ runtime dependencies**.

The target workload is **fingerprint feature extraction** on edge devices: load ncnn-format `.param` + `.bin` models, run inference on x86 SSE/AVX2 or ARM, and emit keypoint coordinates plus feature descriptors.

### Why rewrite it in C

| Goal | Rationale |
|------|-----------|
| **Zero C++ runtime** | No libstdc++ needed; the artifact is a plain C library that can be flashed into firmware |
| **No exceptions / RTTI** | Allocation failures are handled by explicit return-code checks |
| **Predictable memory** | Fixed-layout structs + manual reference counting; no hidden allocations |
| **Cross-platform** | One codebase for Linux / Android / Windows, switching only on macros and SIMD backends |

### What is implemented

- **23 fully ported operator layers**: `BatchNorm` `Bias` `Crop` `Convolution` `Input` `Padding` `ReLU` `Scale` `Sigmoid` `Permute` `InstanceNorm` `Split` `BinaryOp` `Reduction` `Concat` `Slice` `Pooling` `Reshape` `MemoryData` `UnaryOp` `Softmax` `ROIAlign` `Noop`
- **x86 SIMD acceleration**: SSE and AVX2 kernels for 1x1 / 3x3 / 5x5 / 7x7 convolutions, Winograd F(2,3) and F(4,3) transforms, plus a general im2col + SGEMM path
- **INT8 quantized inference**: int8 weight loading with quantize / dequantize / requantize op fusion
- **Own C++ stdlib replacements**: `lib/vector.c` and `lib/list.c` (modelled on GLib)
- **Native ncnn model format**: loads `.param` (text topology) and `.bin` (weights) produced by ncnn's own converters
- **Stable C ABI**: every header in `cnnfinger_*.h` is wrapped in `extern "C"`, callable from C, C++, JNI, or Python ctypes

### Repository layout

```
ncnn2c/
├── makefile              # Build script (gcc for .c, g++ only for main.cpp)
├── c语言重写C++          # ★ C++ → C rewriting conventions (key design doc)
├── lib/                  # Re-implemented C++ standard library pieces
│   ├── vector.c/.h       #   vector: fixed-size elements + init/free callbacks
│   └── list.c/.h         #   list: GLib-style doubly linked list
├── src/                  # Core framework
│   ├── mat.c/.h          #   Mat: tensor with reference-counted memory
│   ├── blob.c/.h         #   Blob: graph node (producer / consumers)
│   ├── net.c/.h          #   Net / Extractor: model loading and inference driver
│   ├── layer.c/.h        #   Layer base (function-pointer vtable) + registry
│   ├── layer_type.h      #   Layer type enum
│   ├── layer_registry.h  #   Layer name → factory function table
│   ├── layer_declaration.h # Layer factory declarations
│   ├── option.c/.h       #   Option: inference switches (threads, int8, winograd…)
│   ├── paramdict.c/.h    #   ParamDict: parses key-value params from .param
│   ├── modelbin.c/.h     #   ModelBin: reads .bin weights
│   ├── allocator.h       #   Allocator / PoolAllocator (16-byte aligned)
│   ├── platform.h        #   Platform feature macros (NCNN_STRING / NCNN_PIXEL …)
│   ├── fp_utils.h        #   bool / MIN / MAX helpers
│   ├── mat_pixel.c       #   Pixel format conversion (YUV420SP → RGB, …)
│   ├── mat_pixel_resize.c#   Bilinear / bicubic resize
│   ├── cnnfinger.c/.h    # ★ Public business API (model init + feature extraction)
│   └── main.cpp          # Demo program (the only .cpp in the tree)
├── src/layer/            # 23 operator implementations, one .c + .h each
│   └── x86/              # x86 SIMD convolution kernels (inline in headers)
│       ├── convolution_sgemm.h      # im2col + SGEMM general path (SSE/AVX2)
│       ├── convolution_1x1.h        # 1x1 convolution
│       ├── convolution_3x3.h        # 3x3 convolution + Winograd
│       ├── convolution_5x5.h        # 5x5 convolution
│       ├── convolution_7x7.h        # 7x7 convolution
│       └── *_int8.h                 # Matching INT8 quantized variants
└── models/               # Sample models
    ├── det/  FingerPrint.param/.bin  # Keypoint detection network (33 layers)
    └── roi/  FingerPrint.param/.bin  # RoIAlign feature extraction network (6 layers)
```

### Build

```bash
# Build the testncnn executable (default; DBG_ENABLE=1 debug mode)
make

# Build the getncnn.so shared library (set BUILDEXE to 0 in the makefile)
# edit makefile: BUILDEXE = 0
make

# Release mode: -O2 + OpenMP threading (edit makefile: DBG_ENABLE = 0)
make
```

Key makefile switches:

| Variable | Values | Effect |
|----------|--------|--------|
| `BUILDEXE` | `1` / `0` | `1` → link executable `testncnn`; `0` → link shared library `getncnn.so` |
| `DBG_ENABLE` | `1` / `0` | `1` → `-O0 -g` debug; `0` → `-O2 -fopenmp` release |
| `CC` / `CPP` | `gcc` / `g++` | C and C++ compilers (g++ is used only for `main.cpp`) |

Requirements: GNU Make, GCC with OpenMP support, and optionally pthread.

### Quick start

The public API lives in [src/cnnfinger.h](src/cnnfinger.h) and exposes a stable C ABI:

```c
#include "cnnfinger.h"

/* 1. Create a handle: loads models/det/FingerPrint.{param,bin}
 *    inputname = "data", outputname = "crop2" */
cnnfinger_handle det = cnnfinger_init("./models/det", "FingerPrint",
                                       "data", "crop2", 2048);
if (!det) { /* load failed */ }

/* 2. Run inference: float input (w × h) → feature buffer */
void *outbuf = NULL;
int   outlen = 0;
cnnfinger_get_raw_feature(det, img_data, 176, 176, &outbuf, &outlen);

/* 3. Consume and release */
free(outbuf);
cnnfinger_deinit(det);
```

For multi-input / multi-output models use `cnnfinger_init2` and `cnnfinger_get_raw_feature2`:

```c
/* Up to 3 inputs and 3 outputs; input type 1 = vector, 3 = 3-D image */
cnnfinger_handle roi = cnnfinger_init2("./models/roi", "FingerPrint",
                                        "data", "coord1", NULL,   /* inputs  */
                                        "roialign1", NULL, NULL, /* outputs */
                                        2048);

inputdata in;
in.count = 2;
in.type[0] = 3;                       /* image: 22×22×256 */
in.type[1] = 1;                       /* vector: 4 ROI coordinates */
init_inputrawdata(&in.data[0], feat_map, 22, 22, 256, sizeof(float));
init_inputrawdata(&in.data[1], input_pts, 1, 1, 4, sizeof(float));

void *out = NULL; int l1 = 0, l2 = 0, l3 = 0;
cnnfinger_get_raw_feature2(roi, &in, &out, &l1, &l2, &l3);
```

### Reference pipeline (fingerprint)

[src/main.cpp](src/main.cpp) demonstrates the complete four-stage flow:

1. **Detect** (`models/det`): 176×176 grayscale → 22×22×256 feature map + 256 keypoint coordinates
2. **Grid alignment**: keypoints offset by the 22×22 mesh → normalized coordinates
3. **RoI extraction** (`models/roi`): crop a 5×5 region per keypoint → `ROIAlign` → 5×5×256
4. **Descriptor**: 1×1×128 convolution + per-channel affine correction + L2 normalization → 256×128 matrix

### C++ → C rewriting conventions

The full specification is in [`c语言重写C++`](c语言重写C++) at the repository root. The essential rules:

| C++ concept | C equivalent used here |
|-------------|------------------------|
| Method overloading | Not supported → suffix the function name with the parameter type, e.g. `Mat_vec_create` / `Mat_image_create` |
| Regular member function | Pass the struct pointer as the first argument; name it `Class_function`, e.g. `Mat_release(&m)` |
| Constructor / destructor | Split into global functions: `X_init(x)`, `X_deinit(x)`, `X_default_init()` |
| `virtual` methods | Function pointers embedded in the struct; the base class installs defaults, subclasses override them (see the `Layer` struct in `layer.h`) |
| Inheritance | Embed the base struct as the first member, e.g. `Convolution_x86` contains `Convolution conv` |
| `std::vector` | Own `lib/vector.c`: fixed-size elements plus `init_func` / `free_func` callbacks |
| `std::list` | Own `lib/list.c`: GLib-style doubly linked list |
| Reference counting | C++ decrements the count in the destructor; in C you must call `Mat_addref` / `Mat_release` / `Mat_assignment` **manually** |

> ⚠️ **Memory management**: `Mat` uses reference counting. Since C has no scope-based destructors, every `Mat` produced by `Mat_vec_init` / `Mat_image_init` / `Mat_dim_init` / `Mat_packed_*_init` / `Mat_clone` / `Mat_from_float16` **must** be released explicitly with `Mat_release`. Assignment must distinguish lvalues, rvalues, and temporaries — see rules 7 and 8 of `c语言重写C++`.

### Known limitations

- Vulkan GPU and ARM NEON backends are **not implemented** (`Option.use_vulkan_compute` is always 0)
- `ConvolutionDepthWise` is header-only, **not implemented**, and not registered in the layer table
- `Option.num_threads` is hardcoded to 1 (`get_cpu_count()` is a stub); OpenMP pragmas are preserved but only compiled in when `DBG_ENABLE=0` adds `-fopenmp`
- Packing layout is not wired up inside the individual layers
- Lots of `fprintf(stdout, ...)` debug logging that should be stripped before release
- `cnnfinger_get_mat_feature()` is an empty stub

### License

This project is derived from [ncnn](https://github.com/Tencent/ncnn) and is released under the **BSD 3-Clause** license.
`lib/vector.c` and `lib/list.c` follow the [GLib](https://developer.gnome.org/glib/) design and carry compatible licensing terms.

---

## Links / 相关链接

- ncnn (upstream): https://github.com/Tencent/ncnn
- ncnn model converter: https://github.com/Tencent/ncnn/tree/master/tools
- ncnn param & bin format documentation: https://github.com/Tencent/ncnn/wiki/Develop-How-to-use-ncnn
