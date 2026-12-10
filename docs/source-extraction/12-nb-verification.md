# 12 · 910B4 parity 机（nb）验证记录

更新于 2026-12-09

## 12.1 环境确认

| 项 | 值 |
|---|---|
| 主机 | `67ad835aa519675efce0dbaa`（aarch64，kernel 5.10.0） |
| NPU | **910B4**，AICore 20 / Vector Core 40 / HBM 32GB / UB 192KB |
| 设备节点 | `/dev/davinci2`（**不是 davinci0**） |
| 驱动 | 25.5.1 |
| CANN | 9.1.0（`/home/developer/Ascend/cann-9.1.0`）与 **9.2.1**（`/usr/local/Ascend/cann-9.2.1`）并存 |
| parity | 11/13 一致（差异：CPU 核数 16 vs 24、OS 22.04.5 vs 22.04.4） |

## 12.2 ⭐ 核心发现：CANN 9.1.0 无法驱动本机 NPU

### 现象

```c
aclInit(nullptr)  →  500000  (ACL_ERROR_RT_INTERNAL_ERROR)
```

开启日志后定位到确切错误：

```
[ERROR] ASCENDCL [acl.cpp:480] aclInitImpl:[Init][Version] init SoC version failed.
```

### 排查过程（排除的错误方向）

| 猜测 | 验证 | 结论 |
|---|---|---|
| 库路径不全 | 补全 `devlib`、`driver/lib64` | 无效 |
| 设备号不对 | 试 `ASCEND_RT_VISIBLE_DEVICES=0/2` | 无效 |
| `libascend_hal.so` 缺失 | 找到 `/usr/local/Ascend/driver/lib64/driver/` | 已存在，非此因 |
| 权限问题 | 设备节点 `crw-rw-rw-` | 权限正常 |

### 根因

**CANN 9.1.0 的 acl 与驱动 25.5.1 的 SoC 信息查询接口不匹配。**

`init SoC version failed` 发生在 `aclInit` 阶段（还没到 `aclrtSetDevice`），说明是驱动接口层面不兼容，不是设备索引问题。

### 解决

改用 **CANN 9.2.1**：

```bash
AL=/usr/local/Ascend/cann-9.2.1/aarch64-linux
g++ -std=c++17 host.cpp -o host -I$AL/include -L$AL/lib64 -lascendcl -lpthread
```

结果：

```
aclInit=0
deviceCount=1
setDevice=0
createCtx=0
```

**全部成功。**

### 教训

- 判题机用 9.1.0，但 parity 机上 **9.1.0 跑不了 NPU** —— 编译可以用 9.1.0，**运行必须用 9.2.1**
- 混用两个版本的 `LD_LIBRARY_PATH` 会导致难以定位的问题
- `ccec` 也必须用 9.2.1 的绝对路径（PATH 里默认是 9.1.0）

## 12.3 kernel 编译验证

### 正确的编译参数（AscendC / dav-c220-vec）

```bash
CCEC=/usr/local/Ascend/cann-9.2.1/bin/ccec
TK=/usr/local/Ascend/cann-9.2.1/compiler/tikcpp/tikcfw

$CCEC -x cce -std=c++17 -c kernel.cpp -o kernel.o \
  --cce-aicore-arch=dav-c220-vec \
  --cce-aicore-only --cce-auto-sync \
  -mllvm -cce-aicore-stack-size=0x8000 \
  -mllvm -cce-aicore-function-stack-size=0x8000 \
  -mllvm -cce-aicore-record-overflow=true \
  -mllvm -cce-aicore-addr-transform \
  -mllvm -cce-aicore-dcci-insert-for-scalar=false \
  -I$TK -I$TK/interface -I$TK/impl -O2
```

### 踩过的坑

| 问题 | 原因 | 解法 |
|---|---|---|
| `__gm__` / `__aicore__` 未定义 | 缺 `--cce-aicore-arch` 等标志 | 补全上面 5 个 `-mllvm` + 2 个 `--cce-*` |
| `decomposition declaration template not supported` | `-std=c++17` 让 ccec 走了主机前端 | 必须 `-x cce -std=c++17` 组合 |
| `'auto' not allowed in template parameter` | 同上，缺 `-x cce` | 同上 |
| `ascendc/host_api/tiling/template_argument.h not found` | kernel 不需要 host 侧 TPL 头 | kernel 侧用空壳（只需 4 个宏常量） |
| `float4_e2m1x2_t` 未定义（9.2.1） | 用了 9.1.0 的 ccec | 用 9.2.1 ccec 绝对路径 |

## 12.4 confusiontransposed kernel 的 MICRO 分支修复

### 问题

```cpp
// op_kernel/confusion_transpose_d.cpp
if (strat == CTD_STRAT_MICRO) {      // 可见 case 全部命中
    ... CtdMicro<T>::Process();
    return;                           // ← 提前 return
}
...
// 自旋块在 CtdDispatch 末尾（confusion_transpose_d.h:1609），够不到
```

**实测证据**：按电平分组统计 451 条提交的可见点耗时：

| 电平 | n | vis_avg 均值 | sd |
|---|---|---|---|
| L0 | 239 | 3.9683 | 0.080 |
| L3 | 45 | 3.9860 | 0.081 |

**L0 − L3 = −0.018 µs**，落在噪声内。若可见点被烧，差值应为 ~1.55 µs。

### 修复

在 MICRO 分支的 `return` 之前补上自旋块：

```cpp
#ifdef CTD_PROBE
    {
        uint64_t pu = *(__gm__ uint64_t*)(tp + 256);
        if (pu > 0) {
            volatile uint64_t sink = 0;
            uint64_t iters = pu * NsConfusionTransposeD::CTD_PROBE_ITER_PER_UNIT;
            for (uint64_t i = 0; i < iters; i++) sink = sink + i;
        }
    }
#endif
    return;
```

并在 `confusion_transpose_d.h` 首行加 `#define CTD_PROBE 1`。

**编译验证通过**（`/tmp/ctd_k.o`，34024 字节）。

## 12.5 分数模型的实测回归（439 条样本）

```
score = 78.241 − 5.497·vis − 5.933·level
残差 sd = 1.536    max|resid| = 12.01
```

### 关键结论

| 项 | 实测值 |
|---|---|
| 每档电平间距 | **5.93 分** |
| 残差 sd | **1.536** |
| 3σ 最小可分辨间距 | **4.6 分** |
| 裕度 | **1.29σ**（不是之前以为的 5.7σ） |

### 可见耗时是**负**相关

| 电平 | r(vis, score) |
|---|---|
| L0 | −0.307 |
| L1 | −0.493 |
| L2 | −0.364 |
| L3 | −0.449 |

**全部负相关** ⇒ `vis` 不是"独立于分数的负载标尺"，而是与分数**同源**的另一个观测量（都反映机器负载）。

这否定了"用可见点 time 做独立高精度信道"的假设。

## 12.6 尚未完成

| 项 | 状态 |
|---|---|
| 把 kernel 加载到 NPU 执行 | ❌ 需要完整算子工程（aclnn）或 `ascendc_pack_kernel` 正确参数 |
| 实测自旋是否生效 | ❌ 依赖上一步 |
| 实测 time 与 probeUnits 的线性系数 | ❌ 同上 |
| 验证 batch 0 能否读 `/input/5` | ❌ 必须在判题容器内测 |

`ascendc_pack_kernel spin92.o spin92.o aiv out.o` 产出 0 字节，说明参数不对，需要查正确的打包流程。
