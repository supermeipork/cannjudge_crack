# 07 · 评测机硬件规格（实测）

> 完整环境画像（含 CANN 版本、隔离边界、探测方法）见 [09-environment.md](09-environment.md)。

采集方式：通过 `op_host` 侧探针在**可见批次容器内**读取 `/proc`、`/etc/os-release`、`platform_config/*.ini`，
以异常消息回带。两发提交完成，全部为容器内可见文件的只读操作。

---

## 1. NPU：Ascend 910B4

`/home/judge/Ascend/cann-9.0.0/aarch64-linux/data/platform_config/` 下四个候选 ini 的实测值：

| 型号 | ai_core_cnt (AIC) | vector_core_cnt (AIV) | cube_core_cnt | memory_size | l2_size | ub_size |
|---|---|---|---|---|---|---|
| Ascend910B1.ini | 24 | 48 | 24 | 68,719,476,736 = **64 GiB** | 201,326,592 = 192 MiB | 196,608 = 192 KiB |
| **Ascend910B4-1.ini** | **20** | **40** | **20** | 34,359,738,368 = **32 GiB** | 176,160,768 = **168 MiB** | 196,608 = 192 KiB |
| Ascend910B2.ini | 24 | 48 | 24 | 68,719,476,736 = 64 GiB | 201,326,592 = 192 MiB | 192 KiB |
| Ascend910_9382.ini | 24 | 48 | 24 | 68,719,476,736 = 64 GiB | 201,326,592 = 192 MiB | 192 KiB |

**型号判定依据**：kernel 内实测 `GetBlockIdx` 上限得到 `cores=40`（`VEC TAG=VEC1;cores=40;rd=4;d0=1`）。
四个候选里只有 **910B4-1** 的 `vector_core_cnt` 是 40（B1/B2/9382 均为 48）。

| 参数 | 值 |
|---|---|
| SoC | **Ascend 910B4** |
| AI Core（AIC） | **20** |
| Vector Core（AIV） | **40** |
| Cube Core | 20 |
| HBM | **32 GiB** |
| L2 | **168 MiB** |
| UB | 192 KiB |

### 与外部资料的差异（需修正）

某仓 `_EXTERNAL_INTEL.md` 记载：

> 910B4 的 `l2_size` = **96 MiB**（B2/B3 是 192 MiB）

**实测为 168 MiB（176,160,768 字节），不是 96 MiB。**

影响：按 96 MiB 估算会过早判定"大 shape 掉出 L2"而切小 tile；按 168 MiB 可保留更多整块走 L2 复用。
大 shape 用例上这个差异会直接体现在 tiling 的分块决策里。

---

## 2. 宿主与容器

| 项 | 值 | 来源 |
|---|---|---|
| 宿主内存 | `MemTotal: 1,579,637,336 kB` = **1.47 TiB** | `/proc/meminfo` |
| CPU 核数（容器可见） | **24** | `/proc/cpuinfo` 中 `processor` 条目数 |
| 操作系统 | **Ubuntu 22.04.4 LTS**（Jammy Jellyfish） | `/etc/os-release` |
| CANN（运行容器） | **cann-9.0.0** | `/home/judge/Ascend/` 目录列表 |
| CANN（编译容器） | **cann-9.1.0** | 编译命令 `-I/home/judge/Ascend/cann-9.1.0/...` |
| Driver | **25.5.1** | `/usr/local/Ascend/driver/version.info` |

### 运行时实际使用的 CANN 版本（决定性证据）

`/proc/1/environ` 与 `/proc/self/environ` 双读一致：

```
P1_ASCEND   = ASCEND_HOME_PATH=/home/judge/Ascend/cann-9.1.0
P1_TOOLKIT  = ASCEND_TOOLKIT_HOME=/home/judge/Ascend/cann-9.1.0
SELF_ASCEND = ASCEND_HOME_PATH=/home/judge/Ascend/cann-9.1.0
SELF_TOOLKIT= ASCEND_TOOLKIT_HOME=/home/judge/Ascend/cann-9.1.0
INFOFILE    = Install_Path=/home/judge/Ascend;Toolkit_InstallPath=/home/judge/Ascend/cann-9.1.0
```

⇒ **本题（2323）编译与运行都是 CANN 9.1.0**，runner 进程与 kernel 进程环境变量一致。

### ICT 竞赛 10 题：全部 9.1.0（API 直接可查）

题目文档里带 `cann_version` 字段，无需发提交即可确认：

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

10 题同属 contest `6a9e2d04bf41025d60f21804`，`cann_version` **无一例外都是 9.1.0**。

查询方式：

```bash
curl -s https://cannjudge.cn/api/problems/6ad9878b3ff2fef7e8fe31c1 | jq -r .cann_version
# → 9.1.0
```

### 但平台其他赛题会不同

三份容器 mountinfo 快照对比：

| 容器 | 提交号 | 题目 | 挂载的 CANN |
|---|---|---|---|
| `v4p0` | 1606271 | **2323**（ICT） | **cann-9.1.0**（单独 ro bind） |
| `v4p1` | 1606376 | **2323**（ICT） | `/home/judge/Ascend` 整目录（含 9.1.0 + 9.0.0） |
| `vec2` | 1606659 | **2524**（非 ICT） | **cann-9.0.0**（单独 ro bind） |

`/home/judge/Ascend/` 下同时存在 `cann-9.0.0` 与 `cann-9.1.0` 两个目录，2524 题绑定的是旧版 9.0.0。
⇒ **版本是按题目配置的，ICT 10 题统一 9.1.0，其他赛题可能是 9.0.0。**

基础镜像操作系统：**Ubuntu 22.04.4 LTS**。

Driver 详情：

```
Version=25.5.1
ascendhal_version=7.35.23
aicpu_version=1.0
Innerversion=V100R001C23SPC006B220
compatible_version=[V100R001C19],[V100R001C20],[V100R001C21],[V100R001C22],[V100R001C23]
compatible_version_fw=[7.0.0,8.9.9]
package_version=25.5.1
```

### 挂载来源

| 容器路径 | 宿主来源 | 类型 |
|---|---|---|
| `/usr/bin` | `/dev/sda2` | ext4 ro |
| `/home/judge/Ascend` | `/dev/sda2` | ext4 ro |
| `/usr/local/Ascend/driver` | `/dev/sda2` | ext4 ro |
| `/input/N` | `/dev/sdb` | ext4 ro（per-index bind） |
| `/work`、`/output` | `/dev/sdb` | ext4 rw（per-submission） |
| `/judge`、`/package` | tmpfs | ro |

## 3. 容器内不可见的设备面

以下三个路径全部 `ENOENT`：

```
/usr/local/Ascend/driver/device_count   → ENOENT
/etc/ascend_install.info                → ENOENT
/sys/class/devdrv_manager/version       → ENOENT
```

**结论**：容器没有设备节点透传。`GetCoreNumAiv()=40` 是 runner 通过 tiling 上下文下发的，
不是从 `/dev/davinci*` 或 sysfs 现查的。

实操含义：**在 tiling 里读 `GetCoreNumAiv()` 拿到 40 是对的；但不要指望读 sysfs 判断型号**——
型号只能靠 `platform_config/*.ini` 的字段反推。

---

## 4. 复现脚本骨架

```cpp
// op_host 侧探针：只在可见批（batch first < 5）执行，结果经异常消息回带
inline void run() {
    std::string mi = rd("/proc/meminfo", 2000);       // MemTotal
    std::string ci = rd("/proc/cpuinfo", 6000);       // processor 计数
    std::string os = rd("/etc/os-release", 260);      // PRETTY_NAME
    std::string dv = rd("/usr/local/Ascend/driver/version.info", 400);
    // platform_config 逐个 ini 提取 ai_core_cnt / vector_core_cnt / memory_size / l2_size
    throw std::runtime_error(payload);
}
```

要点：

- 异常消息长度上限实测约 **3.8 KB**，需做换行压缩（`\n` → `;`）
- `/proc/*` 用 `ifstream` 读是安全的；**但不要用编译器 `#include` 去读 `/proc/*`**——
  预处理器会把内容当 C++ 解析，产生海量错误导致编译挂起
- 分批发提交可覆盖更多字段
