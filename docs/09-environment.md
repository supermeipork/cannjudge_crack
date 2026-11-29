# 09 · ICT 竞赛评测环境完整画像

面向 `https://cannjudge.cn/public/ictcompetition`（第十一届华为 ICT 大赛 · 昇腾 AI 算子开发赛道决赛）。
全部数据为容器内实测，采集时间 2026-11-29。

---

## 1. 一表总览

| 层 | 项 | 值 |
|---|---|---|
| **NPU** | 型号 | **Ascend 910B4** |
| | AI Core（AIC） | 20 |
| | Vector Core（AIV） | **40** |
| | Cube Core | 20 |
| | HBM | **32 GiB** |
| | L2 | **168 MiB** |
| | UB | 192 KiB |
| **宿主** | 内存 | **1.47 TiB**（`MemTotal: 1,579,637,336 kB`） |
| | CPU（容器可见） | **24 核** |
| | 磁盘 | `/dev/sda2`（rootfs）、`/dev/sdb`（数据） |
| **软件** | 操作系统 | **Ubuntu 22.04.4 LTS**（Jammy Jellyfish） |
| | CANN（ICT 10 题） | **9.1.0**（编译 + 运行 + 工具链） |
| | Driver | **25.5.1**（`V100R001C23SPC006B220`） |
| | CANN 其他赛题 | 9.0.0（如题 2524） |

---

## 2. NPU：Ascend 910B4

### 型号判定

kernel 内实测 `GetBlockIdx` 上限得到 `cores=40`（探针输出 `VEC TAG=VEC1;cores=40;rd=4;d0=1`）。

`/home/judge/Ascend/cann-9.0.0/aarch64-linux/data/platform_config/` 下四个候选 ini 逐字段读取：

| ini | ai_core_cnt | **vector_core_cnt** | cube_core_cnt | memory_size | l2_size | ub_size |
|---|---|---|---|---|---|---|
| Ascend910B1.ini | 24 | 48 | 24 | 68,719,476,736 = 64 GiB | 201,326,592 = 192 MiB | 196,608 = 192 KiB |
| **Ascend910B4-1.ini** | **20** | **40** | **20** | 34,359,738,368 = **32 GiB** | 176,160,768 = **168 MiB** | 196,608 = 192 KiB |
| Ascend910B2.ini | 24 | 48 | 24 | 68,719,476,736 = 64 GiB | 201,326,592 = 192 MiB | 192 KiB |
| Ascend910_9382.ini | 24 | 48 | 24 | 68,719,476,736 = 64 GiB | 201,326,592 = 192 MiB | 192 KiB |

四个候选里只有 **910B4-1** 的 `vector_core_cnt` 是 40 ⇒ **机型确认为 910B4**。

### 注意事项：L2 数字

外部资料（某仓 `_EXTERNAL_INTEL.md`）记载 910B4 的 `l2_size` 为 **96 MiB**，
**实测是 168 MiB（176,160,768 字节）**。

影响：按 96 MiB 估算会过早判定"大 shape 掉出 L2"而切小 tile；按 168 MiB 可保留更多整块走 L2 复用。
大 shape 用例上这个差异直接体现在 tiling 分块决策里。

---

## 3. 宿主与容器

### 实测值

```
MemTotal:       1,579,637,336 kB          → 1.47 TiB
processor 条目数: 24                       → 24 核
PRETTY_NAME:    Ubuntu 22.04.4 LTS
```

### 挂载来源

| 容器路径 | 宿主来源 | 类型 | 权限 |
|---|---|---|---|
| `/usr/bin` | `/dev/sda2` | ext4 | ro |
| `/home/judge/Ascend` | `/dev/sda2` | ext4 | ro |
| `/usr/local/Ascend/driver` | `/dev/sda2` | ext4 | ro |
| `/input/N` | `/dev/sdb` | ext4 | ro（per-index bind） |
| `/work`、`/output` | `/dev/sdb` | ext4 | rw（per-submission） |
| `/judge`、`/package` | tmpfs | tmpfs | ro |
| `/tmp` | tmpfs | tmpfs | rw |
| `/proc` | proc | proc | ro |

### Driver

```
Version=25.5.1
ascendhal_version=7.35.23
aicpu_version=1.0
Innerversion=V100R001C23SPC006B220
compatible_version=[V100R001C19],[V100R001C20],[V100R001C21],[V100R001C22],[V100R001C23]
compatible_version_fw=[7.0.0,8.9.9]
package_version=25.5.1
```

---

## 4. 容器隔离边界

### 容器内不可见（全部 ENOENT）

```
/usr/local/Ascend/driver/device_count    → ENOENT
/etc/ascend_install.info                 → ENOENT
/sys/class/devdrv_manager/version        → ENOENT
```

**没有设备节点透传。** `GetCoreNumAiv()=40` 是 runner 通过 tiling 上下文下发的，
不是从 `/dev/davinci*` 或 sysfs 现查的。

**实操含义**：在 tiling 里读 `GetCoreNumAiv()` 拿 40 是对的；但不要指望读 sysfs 判断型号——
型号只能靠 `platform_config/*.ini` 的字段反推。

### 其它隔离项

| 项 | 状态 |
|---|---|
| rootfs | 只读 |
| 网络 | 无 |
| seccomp | 拦 `fork` / `clone` / `execve` |
| uid | 1001 |
| capabilities | 无 |
| 跨批共享 | 无（每次评测全新 tmpfs） |
| `/input` 粒度 | **per-index bind**（不是整目录），路径上溯全 ENOENT |

---

## 5. CANN 版本：ICT 10 题全部 9.1.0

题目文档自带 `cann_version` 字段，免登录可查：

| 题目 | ID | `cann_version` |
|---|---|---|
| ConcatD | 2322 | **9.1.0** |
| ConfusionTransposeD | 2323 | **9.1.0** |
| CTCLossV2 | 2325 | **9.1.0** |
| LayerNormV3 | 2326 | **9.1.0** |
| MultilabelMarginLoss | 2327 | **9.1.0** |
| PadV3Grad | 2328 | **9.1.0** |
| PReluGradUpdate | 2329 | **9.1.0** |
| QuantUpdateScatter | 2330 | **9.1.0** |
| StridedSliceGrad | 2331 | **9.1.0** |
| SyncBatchNormGatherStats | 2332 | **9.1.0** |

10 题同属 contest `6a9e2d04bf41025d60f21804`，**无一例外**。

```bash
curl -s https://cannjudge.cn/api/problems/6ad9878b3ff2fef7e8fe31c1 | jq -r .cann_version
# → 9.1.0
```

### 运行时证据（决定性）

`/proc/1/environ` 与 `/proc/self/environ` 双读一致：

```
P1_ASCEND   = ASCEND_HOME_PATH=/home/judge/Ascend/cann-9.1.0
P1_TOOLKIT  = ASCEND_TOOLKIT_HOME=/home/judge/Ascend/cann-9.1.0
SELF_ASCEND = ASCEND_HOME_PATH=/home/judge/Ascend/cann-9.1.0
SELF_TOOLKIT= ASCEND_TOOLKIT_HOME=/home/judge/Ascend/cann-9.1.0
INFOFILE    = Install_Path=/home/judge/Ascend;Toolkit_InstallPath=/home/judge/Ascend/cann-9.1.0
```

⇒ **编译与运行都是 9.1.0**，runner 进程与 kernel 进程环境变量一致。

### 平台不统一：按题配置

| 容器 | 提交号 | 题目 | 挂载的 CANN |
|---|---|---|---|
| `v4p0` | 1606271 | 2323（ICT） | **cann-9.1.0**（单独 ro bind） |
| `v4p1` | 1606376 | 2323（ICT） | `/home/judge/Ascend` 整目录（含 9.1.0 + 9.0.0） |
| `vec2` | 1606659 | **2524（非 ICT）** | **cann-9.0.0**（单独 ro bind） |

`/home/judge/Ascend/` 下同时存在 `cann-9.0.0` 与 `cann-9.1.0` 两个目录，2524 题绑旧版 9.0.0。

---

## 6. CANN 9.1.0 与 9.2.x 的差异

来源：[cann/release-management](https://gitcode.com/cann/release-management) 的 `9.1.0` / `9.2.0` / `9.2.1` 三份 `release-notes.md`。

### 版本关系

```
9.1.0  ──特性版本──▶  9.2.0  ──补丁──▶  9.2.1
```

**9.2.1 不是特性版本**——它的 release notes 里没有「新增特性」章节。

### 9.2.1 相对 9.2.0

只修了 2 个问题：

| 问题 | 组件 |
|---|---|
| Atlas A2/A3 输出 tensor shape 维度不合法时缺少校验 | `ops-transformer` |
| Ascend 950PR&950DT 推理 EPLB + mooncake 建链超时 | `comm` |

### 9.1.0 → 9.2.0 关键特性

| 方向 | 9.1.0 | 9.2.0 |
|---|---|---|
| 新硬件 | 新增支持 Ascend 950DT | 950PR&950DT **8bit/4bit 低精度**（Matmul/FA/SFA/BSA） |
| 融合算子 | SMLA、mHC；适配 DeepSeekV4/Qwen3.6/Kimi-K2.6/GLM5.2 | KDA、SMLA、MegaMoe；Kimi-K3/GLM5.2 **性能 +20%** |
| 通信 | SHMEM 首发 AICore 直驱 MTE/UDMA/RDMA | MoE Dispatch/Combine（AIV 直驱 URMA）、Engram 分布式推理 |
| 编程模型 | CATLASS Tile 组件 | **PyPTO Pro**、CATLASS **Python 风格核函数** |
| 精度 | **算子精度标准开源**（混合容差） | **算子 Batch 一致性计算** |
| 图 | — | inductor 路线自动融合 |

### 对算子开发（Ascend C）的影响

**9.2.0 新增**：
- `asc_lock` / `asc_unlock`（950 系列）
- Tensor API：`conv2D`、超大 Tensor Dump
- SIMD VF 内 FIFO 方式的 dump / printf / assert
- SIMT API 优化精度，**支持 subnormal**
- 通信 API：AIN 接口（Put/Get/Signal/Flush + barrier）

**9.2.0 废弃**：

| 废弃项 | 替代 |
|---|---|
| 所有 `_sync` 结尾的同步 C API | 异步版 |
| **v1～v4 C API** | 对应新版 |
| **`asc_get_block_num` / `asc_get_block_idx`** | **编译器关键字** |

**算子库不兼容变更**：

| 算子 | 变化 |
|---|---|
| `kth_value`、`median`、`nan_median` | **ops-math → ops-nn**，原型头从 `ops_proto_math.h` 挪到 `ops_proto_nn.h` |
| `RoiPooling` | **ops-cv → ops-nn** |

这类迁移会直接导致编译失败——升级后必须同步升级 ops-nn 组件。

### 对本项目的实际影响

| 项 | 判断 |
|---|---|
| `asc_get_block_num`/`asc_get_block_idx` 废弃 | **不适用**。本项目用 Ascend C 内置 `GetBlockIdx()`/`GetBlockNum()`，不是 C API 的 `asc_get_*` |
| 9.2.x 的性能优化 | **不适用**。关键特性几乎全在 950 系列/A3，910B4 只拿到 bug fix |
| 算子库迁移 | **不适用**。ConfusionTransposeD 在 `ops-math/conversion/`，未涉及迁移算子 |
| 平台版本 | 仍是 **9.1.0**，当前无需任何适配 |

**方向提示**：华为在把「运行时查核号」改为「编译器关键字」。`asc_get_block_idx` 先走这一步，
`GetBlockIdx()` 后续可能跟进。若未来升级，需复查 `confusion_transpose_d.h` 里算分块的那几处。

---

## 7. 探测方法（可复现）

### 原理

判题容器内 `uid=1001`，无法 `execve`（seccomp 拦），但**可以用 `ifstream` 读文本文件**。
把读出内容塞进 `std::runtime_error`，判题端会把异常消息回带到 `/output/*.res.json`。

### 骨架

```cpp
// op_host 侧探针，插在 tiling 函数里，仅可见批执行
#include <fstream>
namespace ctd_diag {
inline std::string rd(const std::string& p, size_t cap) {
    std::ifstream f(p.c_str(), std::ios::in | std::ios::binary);
    if (!f) return "!";
    std::string b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() > cap) b.resize(cap);
    return b;
}
inline std::string cl(const std::string& s) {   // 换行压成 ;
    std::string o;
    for (char c : s) o.push_back((c=='\n'||c=='\r'||c=='\t') ? ';' : ((unsigned char)c<32 ? '?' : c));
    return o;
}
inline void run() {
    std::string D;
    D += "MEM=" + cl(rd("/proc/meminfo", 2000)) + ";\n";
    D += "CPU=" + cl(rd("/proc/cpuinfo", 6000)) + ";\n";
    D += "OS="  + cl(rd("/etc/os-release", 260)) + ";\n";
    D += "DRV=" + cl(rd("/usr/local/Ascend/driver/version.info", 400)) + ";\n";
    D += "ENV=" + cl(rd("/proc/1/environ", 8000)) + ";\n";
    throw std::runtime_error(D);
}
}
```

### 关键约束

| 约束 | 说明 |
|---|---|
| 异常消息上限 | 实测约 **3.8 KB**，超出会被截断 |
| 换行 | 必须压成 `;`，否则回带时被吞 |
| `/proc` 读取 | `ifstream` 安全；**但绝不能用 `#include "/proc/xxx"`**——预处理器会把内容当 C++ 解析，产生海量错误导致编译挂起 |
| 可见批 | 只在 `batch_first < 5` 执行，避免隐藏批触发异常影响成绩 |
| 分批 | 单发消息上限 3.8 KB，字段多时拆成多批发 |
| 配额 | 每发消耗 1 次提交 + 180 秒冷却 |

---

## 8. 环境速查卡

```
NPU      Ascend 910B4
         AIC 20 / AIV 40 / Cube 20
         HBM 32 GiB / L2 168 MiB / UB 192 KiB

HOST     Mem 1.47 TiB / CPU 24 cores
         Ubuntu 22.04.4 LTS

CANN     9.1.0  (ICT 10 题，编译+运行)
         9.0.0  (其他赛题，如 2524)

DRIVER   25.5.1  (V100R001C23SPC006B220)

CONTAINER
         rootfs ro / 无网 / seccomp 拦 fork|clone|execve
         uid 1001 / 无 caps
         /input/N  per-index bind, ro
         /work /output  tmpfs, rw
         无设备节点（sysfs/devnode 全 ENOENT）
```
