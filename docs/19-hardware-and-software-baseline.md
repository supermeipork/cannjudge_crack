# 19 · 硬件与软件基线（复刻判题机的必对齐项）

> 来源：容器内探针实测（`/proc/*`、`platform_config/*.ini`、`version.info`、`/proc/*/environ`）。
> 全部为实测值，非厂商规格书。
>
> 自检脚本：[`tools/check_hardware.sh`](../tools/check_hardware.sh)

---

## 1. 硬件清单（买什么 / 怎么验）

> 来源：`cannjudge_crack/docs/07-hardware.md`、`docs/09-environment.md`（容器内探针实测）。
> 全部是**实测值**，不是厂商规格书。

---

## 1. NPU：Ascend 910B4

### 必须对上的 6 个数字

| 项 | 值 | 字节数 |
|---|---|---|
| 型号 | **Ascend 910B4** | — |
| AI Core（AIC） | **20** | — |
| Vector Core（AIV） | **40** | — |
| Cube Core | **20** | — |
| HBM | **32 GiB** | 34,359,738,368 |
| L2 | **168 MiB** | 176,160,768 |
| UB | **192 KiB** | 196,608 |

### 为什么必须一模一样

计分的分母 `tbest` 是**全场最优耗时**，而耗时由这些硬件参数决定：

- AIV=40 → `GetBlockIdx` 上限 40，tiling 的分核策略按 40 写
- L2=168 MiB → 决定大 shape 能否整块走 L2 复用
- HBM=32 GiB → 决定最大可分配
- UB=192 KiB → 决定单次搬入上限

**少一个核、少 72 MiB L2，tiling 参数就得重算，耗时对不上，分数不可比。**

### L2 的坑（务必注意）

外部资料常写 910B4 的 `l2_size = 96 MiB`，**实测是 168 MiB**。

按 96 MiB 估会过早判定「大 shape 掉出 L2」而切小 tile；按 168 MiB 可以保留更多整块走 L2 复用。
这个差异直接体现在 tiling 分块决策上。

### 型号判定方法（实测）

容器内 kernel 里读 `GetBlockIdx` 上限：

```
VEC TAG=VEC1;cores=40;rd=4;d0=1
```

四个候选 ini 里只有 `Ascend910B4-1.ini` 的 `vector_core_cnt` 是 40（B1/B2/9382 均为 48）。

配置文件位置：

```
/home/judge/Ascend/cann-9.0.0/aarch64-linux/data/platform_config/
├── Ascend910B1.ini      AIC 24 / AIV 48 / 64 GiB / L2 192 MiB
├── Ascend910B4-1.ini    AIC 20 / AIV 40 / 32 GiB / L2 168 MiB   ← 平台用这个
├── Ascend910B2.ini      AIC 24 / AIV 48 / 64 GiB / L2 192 MiB
└── Ascend910_9382.ini   AIC 24 / AIV 48 / 64 GiB / L2 192 MiB
```

### 一个反直觉的事实

容器内**没有设备节点透传**：

```
/usr/local/Ascend/driver/device_count    → ENOENT
/etc/ascend_install.info                 → ENOENT
/sys/class/devdrv_manager/version        → ENOENT
```

`GetCoreNumAiv()=40` 是 runner 通过 **tiling 上下文下发**的，不是从 `/dev/davinci*` 或 sysfs 现查。

⇒ **实操含义**：在 tiling 里读 `GetCoreNumAiv()` 拿 40 是对的；
但不要指望读 sysfs 判断型号，型号只能靠 `platform_config/*.ini` 反推。

---

## 2. 宿主

| 项 | 值 | 来源 |
|---|---|---|
| 内存 | **1.47 TiB**（`MemTotal: 1,579,637,336 kB`） | `/proc/meminfo` |
| CPU 核数（容器可见） | **24** | `/proc/cpuinfo` |
| 实际 vCPU | **192**（`Cpus_allowed_list: 0-191`） | `/proc/self/status` |
| 磁盘 | `/dev/sda2` rootfs、`/dev/sdb` 数据 | `/proc/self/mountinfo` |
| 内核 | `5.15.0-91-generic` | `/proc/version` |
| 宿主名 | `liteserver-dae7-smoke-5` | `/proc/sys/kernel/hostname` |

### 容器只看到 24 核但宿主有 192 核

`/proc/cpuinfo` 里 `processor` 条目是 24（cgroup 限制），
但 `/proc/self/status` 的 `Cpus_allowed_list: 0-191` 暴露了宿主真实核数。

⇒ **判题机是 192 vCPU 的大机器，每个容器限 24 核。**

### 内存 1.47 TiB 的意义

不是给单个容器用的。判题机同时跑多个容器（不同提交），共享这 1.47 TiB。

⇒ 如果你只搭一台单机，内存不需要 1.47 TiB；但如果要**并发复刻多提交场景**，内存要够。

---

## 3. 硬件自检

用 `harness/check_hardware.sh` 一把过：

```bash
bash harness/check_hardware.sh
```

它会检查：

- `npu-smi info` 的型号、AIC/AIV 数、HBM
- `platform_config/*.ini` 的 `l2_size` / `ub_size`
- `/proc/meminfo`、`/proc/cpuinfo`、`/proc/self/status`
- CANN 与 Driver 版本
- 逐项和平台基线比对，输出 ✓/✗

---

## 4. 如果你没有 910B4

| 场景 | 可行做法 | 结论可信度 |
|---|---|---|
| 只验功能正确性 | 纯 CPU + `harness/reference_np.py` | **高**（50/50 已校验） |
| 验 tiling 逻辑 | CPU 模拟器（`tikicpulib`） | 中（能验分支，不验性能） |
| 验性能分数 | **必须真机 910B4** | — |
| 用 910B1/B2/910_9382 代替 | 不可行 | 核数/L2 不同，耗时不可比 |

**没有 910B4 就别追求"一模一样的性能环境"** —— 那不成立。
把精力放在功能正确性上，用 `docs/08-gaps.md` 的清单明确哪些能信、哪些不能。


---

## 2. 软件栈（版本 / 安装 / 验证）

> 来源：容器内 `/proc/1/environ`、`/etc/os-release`、`/usr/local/Ascend/driver/version.info`。
> 全部实测。

---

## 1. 版本矩阵（必须对齐）

| 组件 | 平台值 | 备注 |
|---|---|---|
| 操作系统 | **Ubuntu 22.04.4 LTS**（jammy） | 基础镜像 |
| CANN（ICT 十题） | **9.1.0** | 编译 + 运行都是 |
| CANN（其他题） | 9.0.0 | 如题 2524，按题配置 |
| Driver | **25.5.1** | `V100R001C23SPC006B220` |
| ascendhal | 7.35.23 | |
| aicpu | 1.0 | |
| MindStudio | 26.1.0 | 随 CANN 9.1.0 自带 |
| 内核 | 5.15.0-91-generic | |

### Driver 完整版本串

```
Version=25.5.1
ascendhal_version=7.35.23
aicpu_version=1.0
Innerversion=V100R001C23SPC006B220
compatible_version=[V100R001C19],[V100R001C20],[V100R001C21],[V100R001C22],[V100R001C23]
compatible_version_fw=[7.0.0,8.9.9]
package_version=25.5.1
```

**兼容范围**：`V100R001C19` ~ `C23` 都能用，`C23SPC006B220` 是平台装的那个。

---

## 2. CANN 9.1.0 是运行时证据，不是猜的

`/proc/1/environ` 与 `/proc/self/environ` **双读一致**：

```
P1_ASCEND    = ASCEND_HOME_PATH=/home/judge/Ascend/cann-9.1.0
P1_TOOLKIT   = ASCEND_TOOLKIT_HOME=/home/judge/Ascend/cann-9.1.0
SELF_ASCEND  = ASCEND_HOME_PATH=/home/judge/Ascend/cann-9.1.0
SELF_TOOLKIT = ASCEND_TOOLKIT_HOME=/home/judge/Ascend/cann-9.1.0
INFOFILE     = Install_Path=/home/judge/Ascend;Toolkit_InstallPath=/home/judge/Ascend/cann-9.1.0
```

⇒ **runner 进程与 kernel 进程环境变量一致**，编译和运行都是 9.1.0。

### 不要被目录列表骗了

`/home/judge/Ascend/` 下**同时存在** `cann-9.0.0` 与 `cann-9.1.0`。

只看目录会误判。判定依据是 `/proc/*/environ` 里的 `ASCEND_HOME_PATH`。

### 平台按题配置（三份 mountinfo 快照对比）

| 容器 | 提交号 | 题目 | 挂载的 CANN |
|---|---|---|---|
| `v4p0` | 1606271 | 2323（ICT） | `cann-9.1.0`（单独 ro bind） |
| `v4p1` | 1606376 | 2323（ICT） | `/home/judge/Ascend` 整目录（含 9.1.0 + 9.0.0） |
| `vec2` | 1606659 | **2524（非 ICT）** | `cann-9.0.0`（单独 ro bind） |

⇒ **ICT 十题统一 9.1.0**，其他赛题可能是 9.0.0。

### 免登录确认某题用哪个版本

题目文档自带 `cann_version` 字段：

```bash
curl -s https://cannjudge.cn/api/problems/6ad9878b3ff2fef7e8fe31c1 | jq -r .cann_version
# → 9.1.0
```

ICT 十题全部 9.1.0：

| 题号 | 算子 | cann_version |
|---|---|---|
| 2322 | ConcatD | 9.1.0 |
| **2323** | **ConfusionTransposeD** | **9.1.0** |
| 2325 | CTCLossV2 | 9.1.0 |
| 2326 | LayerNormV3 | 9.1.0 |
| 2327 | MultilabelMarginLoss | 9.1.0 |
| 2328 | PadV3Grad | 9.1.0 |
| 2329 | PReluGradUpdate | 9.1.0 |
| 2330 | QuantUpdateScatter | 9.1.0 |
| 2331 | StridedSliceGrad | 9.1.0 |
| 2332 | SyncBatchNormGatherStats | 9.1.0 |

---

## 3. 安装顺序

```
1. Ubuntu 22.04.4 LTS
2. Driver 25.5.1（含 firmware）
3. CANN 9.1.0 toolkit（含 MindStudio 26.1.0）
4. 验证：npu-smi info / platform_config ini / 环境变量
```

### 关键环境变量（平台实际用的）

```
ASCEND_HOME_PATH     = /home/judge/Ascend/cann-9.1.0
ASCEND_TOOLKIT_HOME  = /home/judge/Ascend/cann-9.1.0
ASCEND_OPP_PATH      = /home/judge/Ascend/cann-9.0.0/opp        ← 注意这里是 9.0.0
ASCEND_AICPU_PATH    = /home/judge/Ascend/cann-9.0.0
ASCEND_CUSTOM_OPP_PATH = /package
TOOLCHAIN_HOME       = /home/judge/Ascend/cann-9.0.0/toolkit
LD_LIBRARY_PATH      = /home/judge/Ascend/cann-9.0.0/lib64:...:/usr/local/Ascend/driver/lib64/driver
LD_AUDIT             = /judge/observer.so                       ← 计时 hook
```

**注意 `ASCEND_OPP_PATH` 指向 9.0.0 而不是 9.1.0** —— 这是平台的实际配置，
说明 OPP 算子库用的是 9.0.0 那份，toolkit 头文件用 9.1.0 那份。复刻时要照抄。

---

## 4. 线程数限制（影响耗时）

平台把 BLAS / OpenMP / TF 的线程数全压到 1：

```
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
TF_NUM_INTEROP_THREADS=1
TF_NUM_INTRAOP_THREADS=1
PYTHONHASHSEED=0
```

⇒ **host 侧是单线程跑的**。这解释了为什么 host tiling 的开销相对稳定。

如果你本地不压线程数，host 侧耗时会和平台不同。

---

## 5. 其他环境变量（完整 24 个）

```
PWD=/work                     HOME=/tmp/home        TMPDIR=/tmp
LANG=C.UTF-8                  TZ=UTC                SHLVL=0
PATH=.../cann-9.0.0/bin:...:/usr/bin:/bin:/sbin
PYTHONPATH=.../python/site-packages:.../op_impl/ai_core/tbe
CMAKE_PREFIX_PATH=.../toolkit/tools/tikicpulib/lib/cmake:.../lib64/cmake
PROFILER_SAMPLECONFIG={...2943B... "app_dir":"/work","result_dir":"/output/profile",...}
```

`PROFILER_SAMPLECONFIG` 有 2943 字节，是 msprof 的采样配置（`result_dir` 指向 `/output/profile`）。

---

## 6. 自检

```bash
bash harness/check_hardware.sh
```

会逐项比对：OS 版本、CANN 版本、Driver 版本、环境变量、NPU 型号、L2/UB/HBM。

---

## 7. 如果版本对不上会怎样

| 偏差 | 后果 |
|---|---|
| CANN 9.2.x 代替 9.1.0 | 部分 API 行为不同（见 `cannjudge_crack/docs/09` §6），可能编译过但数值/性能不同 |
| Driver 版本差一个大版本 | 可能跑不起来，或 `npu-smi` 异常 |
| OS 非 22.04 | 一般不影响，但 glibc 版本会变（runner 要求 GLIBC 2.34+） |
| 线程数没压到 1 | host 侧耗时偏高，与平台不可比 |
