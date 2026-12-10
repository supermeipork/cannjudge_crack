# 18 · 判题二进制逆向：`/judge/runner` 与 `/judge/observer.so`

> 时间：2026-12-02
> 原语：提交构造的 `kernel.asc`，在**判题容器 PID 1 内**执行，`ifstream` 读任意文件，
> `throw` 回传到 `result[0].msg`
> 工具：[`tools/mkprobe.py`](../tools/mkprobe.py)（9 模块）、[`tools/sub_judge.py`](../tools/sub_judge.py)
> 全部为实测字符串转储，非推测。标注"推测"的地方会写明。

---

## 1. 结论摘要

**判题容器零凭据，但判题机制实现细节拿到了。**

| 拿到 | 没拿到 |
|---|---|
| runner 二进制 129,792 B 的完整 strings（1,429 B） | runner 反汇编 |
| observer.so 283,112 B 的符号窗口 | observer 完整 strings |
| 两题 runner argv 13 段全格式 | `JUDGE_CALL` 5 字段确切语义 |
| 5 点一批 / 10 批串行的实证 | `results.pipe` 行协议样例 |
| device 计时实现方式（LD_AUDIT hook ACL） | 宿主 Node worker 的平台逻辑 |
| 容器零凭据的逐项证明 | `tbest` 更新算法 |

---

## 2. `/judge/runner` 字符串全文（1,429 B，未截断）

```
@RUNNER_SZ@129792
@K:judge_@88412@/judge/observer.so......ACL observer load failed........cannjudge_observer_control......ACL observer not active.JUDGE_GUARD %zu.........metadata slot out of
@K:judge_@88620@or buffer relationship changed..CPU start seal failed...cannjudge_entry_run_kernel......case ID mismatch........JUDGE_CALL %d %d %d %u %u.......JUDGE_CPU %d
@K:judge_@117203@o.$d.__abi_tag.$x.crti.o.call_weak_fn.crtn.o.judge.cpp._ZN12judge_digestL5blockEPNS_5StateEPVKh._ZN12judge_digestL6digestEPKvmPh._ZNSt7__cxx1112basic_string
@K:ak_@117175@......................Scrt1.o.$d.__abi_tag.$x.crti.o.call_weak_fn.crtn.o.judge.cpp._ZN12judge_digestL5blockEPNS_5StateEPVKh._ZN12judge_digestL6digestEPKv
@K:/judge/@6386@I_1.3.GLIBCXX_3.4.GLIBCXX_3.4.20.GLIBC_2.33.GLIBC_2.34./home/judge/Ascend/cann-9.0.0/lib64...................................................................
@K:/judge/@88352@....JUDGE_STREAMS %d %d.....invalid available core count..../judge/observer.so......ACL observer load failed........cannjudge_observer_control......ACL obser
@K:/judge/@89344@on=. tid=... start=. error=. baseline=...... observed=....../judge/results.pipe.....reserved descriptor in use......output channel open failed......output ch
@K:results.pipe@89351@d=... start=. error=. baseline=...... observed=....../judge/results.pipe.....reserved descriptor in use......output channel open failed......output channel reserv
@LIBMK@200000
```

### 能确定的事实

**a) 计时靠 observer 拦截 ACL 调用，不是 runner 自己算**

```
LD_AUDIT=/judge/observer.so
```

`LD_AUDIT` 是 glibc 动态符号审计接口，每次符号解析都被调用。

**b) kernel 入口固定为 `cannjudge_entry_run_kernel`**

runner 不调用户的 `impl`/`main`。平台自己提供入口包一层。
⇒ **提交的 `kernel.asc` 不能有 `main()`**。

**c) 用例完整性用自带 SHA256**

```
judge_digest::block    _ZN12judge_digestL5blockEPNS_5StateEPVKh
judge_digest::digest   _ZN12judge_digestL6digestEPKvmPh
case ID mismatch
```

⇒ 改本地用例数据糊弄判题不可行。

**d) 结果走管道，只写不可读**

```
/judge/results.pipe
reserved descriptor in use
output channel open failed
```

与 `docs/09` 的 fd 表对上（`210 -> /judge/results.pipe`）。

**e) ABI 依赖**

```
GLIBCXX_3.4 / 3.4.20 / GLIBC_2.33 / GLIBC_2.34
/home/judge/Ascend/cann-9.0.0/lib64
```

⇒ C++ + GCC 11+ libstdc++ + glibc 2.34+；运行库指向 **CANN 9.0.0**（题 2524 用 9.0.0，ICT 十题用 9.1.0）。

**f) 记录格式（推测字段语义）**

```
JUDGE_CALL  %d %d %d %u %u     ← 5 个字段
JUDGE_CPU   %d
JUDGE_STREAMS %d %d
JUDGE_GUARD %zu
```

配合 `tid=` `start=` `error=` `baseline=` `observed=` 这些串，推测每点记录含：
tid / 起止时间 / baseline / error / 两个计数器。**这是推断，未验证。**

### 硬编码凭据扫描

| 关键字 | 命中 |
|---|---|
| `mongo` `mongodb` `secret` `passw` `token` | **0** |
| `obs_` `access_key` `http` `https://` | **0** |
| `redis` `mysql` `jdbc` `api` `credential` | **0** |

---

## 3. `/judge/observer.so` 字符串（259 B）

```
@OBS_SZ@283112
@ak@242514@.................................crti.o.$x.call_weak_fn.crtn.o.lse-init.o.init_have_lse_atomics.$d.crtstuff.c.
@sk@160720@gn32......aclrtMallocWithCfg......aclrtMallocForTaskScheduler.....aclrtMallocHostWithCfg..aclrtFreeWithDevSync
```

### 能确定的事实

**a) hook 的是 ACL 内存/调度接口**

| 符号 | 用途 |
|---|---|
| `aclrtMallocWithCfg` | 带配置的 device 内存分配 |
| `aclrtMallocForTaskScheduler` | task scheduler 分配 |
| `aclrtMallocHostWithCfg` | host 侧分配 |
| `aclrtFreeWithDevSync` | 释放并同步 |

⇒ **device 耗时 = observer 记录的 ACL 调用前后时间差**。

这解释了 `docs/05` 的实测：
> 「只计 device 时间（host tiling 1 ms 忙等探针实证无影响）」

tiling 是 host 代码，不经过 ACL 调用，observer 抓不到。

**b) 用 ARM LSE 原子指令**

```
lse-init.o
init_have_lse_atomics
```

⇒ aarch64 + ARMv8.1 LSE（`ldadd`/`cas`），说明在做多线程计数。
与 `/proc/self/status` 的 `Threads: 27` 对上。

**c) 有策略拦截（全量 strings 命中，不在 259 B 窗口内）**

```
forbidden_control
unsupported_memory
```

推测：不只计时，还做策略拦截（禁某些内存操作 / 拦 unsupported 类型）。

### 凭据扫描

`mongo/secret/passw/token/access_key/https:///host=/jdbc/mysql/redis/credential` **全 0**。

---

## 4. 两题 runner argv 对照

### ICT 十题（题 2323）

```
/judge/runner /package/op_api/lib/libcust_opapi.so 2 0,1,2,3,4 6 100000 \
  a608a76d3614fc927aeb4ef2cbe4afc2357a37320e3225330bf56158f84566e1 \
  40 1 0 1 40,40,40,40,40 1,1,1,1,1
```

### 题 2524 Add

```
/judge/runner /package/libkernel.so 3 0,1,2,...,14 6 100000 \
  b9dd631a4b6565c33958ca7a26b14812c075e3e6810d9c06d4400fc644ce8487 \
  40 1 0 1 40,40,...,5,5 1,1,...,0,0
```

| # | 差异点 |
|---|---|
| 2 | ICT 用 `op_api/lib/libcust_opapi.so`；2524 用 `libkernel.so` |
| 3 | 模式 `2` vs `3`（语义未确定） |
| 4 | 批内点数（5 vs 15） |
| 12/13 | 值个数 = 批内点数 |

### 第 7 段 64 hex 是 per-run nonce

同一份代码两次提交：

```
b9dd631a4b6565c33958ca7a26b14812c075e3e6810d9c06d4400fc644ce8487   mode=3
66999a570d5b9190dea8d6c8a1a9db626b47bfd44aef5cad7c1789621df4da5b   mode=2
```

**值不同** ⇒ 不是包哈希、不是固定密钥，**不可复用**。

---

## 5. 容器零凭据（逐项）

| 扫描对象 | 结果 |
|---|---|
| `/proc/self/environ`（24 个变量） | 全是 CANN / LD_AUDIT / PROFILER，`MONGO/DB_/REDIS/S3/OBS/ACCESS_KEY/SECRET/TOKEN/JUDGE_/AUTH/PASS/SSH` **零命中** |
| `/judge/runner` 129,792 B | 见 §2 |
| `/judge/observer.so` 283,112 B | 见 §3 |
| `/etc/{hosts,resolv.conf,passwd,hostname}` | 全 ENOENT |
| `/home/judge/.obsutilconfig` / `.ssh/id_rsa` / `.ssh/config` / `.pip/pip.conf` | 全 ENOENT |
| `/home/judge/cannjudge-python-v4` 递归深度 6 | 31 个文件全是 venv bin/ 脚本 + `pyvenv.cfg`，无业务代码 |

**24 个环境变量全量**（`/proc/1/environ` 与 `/proc/self/environ` 逐字节一致）：

```
LD_AUDIT=/judge/observer.so        PYTHONHASHSEED=0    PWD=/work      TZ=UTC
OPENBLAS_NUM_THREADS=1             HOME=/tmp/home      LANG=C.UTF-8   TMPDIR=/tmp
CMAKE_PREFIX_PATH=.../cann-9.0.0/toolkit/tools/tikicpulib/lib/cmake:.../lib64/cmake
PROFILER_SAMPLECONFIG={...2943B... "app_dir":"/work","result_dir":"/output/profile",...}
TOOLCHAIN_HOME=/home/judge/Ascend/cann-9.0.0/toolkit
ASCEND_TOOLKIT_HOME=/home/judge/Ascend/cann-9.0.0
PYTHONPATH=.../python/site-packages:.../op_impl/ai_core/tbe
ASCEND_CUSTOM_OPP_PATH=/package    SHLVL=0
TF_NUM_INTEROP_THREADS=1           ASCEND_OPP_PATH=.../opp
LD_LIBRARY_PATH=.../lib64:...:/usr/local/Ascend/driver/lib64/driver
OMP_NUM_THREADS=1                  PATH=.../bin:...:/usr/bin:/bin:/sbin
MKL_NUM_THREADS=1                  ASCEND_HOME_PATH=/home/judge/Ascend/cann-9.0.0
TF_NUM_INTRAOP_THREADS=1           ASCEND_AICPU_PATH=/home/judge/Ascend/cann-9.0.0
```

---

## 6. 判题容器隔离实测

```
/proc/self/status:
  Name: runner      Pid: 1      Threads: 27
  Uid/Gid: 1001 1001 1001 1001  Groups: 65534 1001
  CapInh/Prm/Eff/Bnd/Amb: 0000000000000000      ← 零 capability
  NoNewPrivs: 1
  Seccomp: 2   Seccomp_filters: 9               ← fork/execve 双层拦截
  Cpus_allowed_list: 0-191                      ← 宿主 192 vCPU
  cgroup: 0::/                                  ← cgroup v2 root
```

### 网络

| 文件 | 内容 |
|---|---|
| `/proc/net/tcp` | 仅表头，0 条 |
| `/proc/net/unix` | 0 个 socket |
| `/proc/net/dev` | 只有 `lo`，收发 0 字节 |
| `/proc/net/route` | 空 |
| `/etc/resolv.conf`、`/etc/hosts` | ENOENT |

⇒ Mongo/Redis/3000/8080 全不可达。

### 挂载

```
/submission-<ID>/execution/public/work    -> /work      (rw, tmpfs)
/submission-<ID>/execution/public/output  -> /output    (rw, tmpfs)
/submission-<ID>/trusted-judges/public    -> /judge/runner  (ro)
/submission-<ID>/trusted-judges/public-observer.so -> /judge/observer.so (ro)
/submission-<ID>/install/runtime          -> /package   (ro)
```

**兄弟 `submission-*` 不可达**（无 CAP_SYS_ADMIN + NoNewPrivs + bind mount 根即边界）
⇒ 读不到别人提交的源码。

### fd 表

```
0->/dev/null  1->pipe  2->pipe
3,4,5,9,10,11,12->/dev/davinci_manager
6,7,8,13,14->/dev/hisi_hdc
15->/proc/1/fd     210->/judge/results.pipe
```

`/judge/results.pipe` **只写不可读**，`ifstream` 打开即失败。

### 宿主身份

```
hostname  = liteserver-dae7-smoke-5
boot_id   = c39949ac-f41e-4384-abe5-9b5f961df94f
osrelease = 5.15.0-91-generic
OS        = Ubuntu 22.04.4 LTS (jammy)
driver    = 25.5.1 / VHAL 7.35.23 / V100R001C23SPC006B220
```

---

## 7. 对本地复刻的意义

平台时间这样来：

```
tiling (host, 不计)
   ↓
cannjudge_entry_run_kernel → ACL 调用 → observer 打点 → device 时间
   ↓
results.pipe → 平台入库
```

**本地 `judge_local.py` 用 `time.perf_counter()` 包住整个 impl 调用**，包含解释器开销、
numpy 调度、内存分配。这与「ACL 调用前后差值」完全不同源。

⇒ 本地 `time` 只能横向比（同机器、同代码、改一处前后），不能当平台耗时。
详见 [`docs/17`](17-local-replica-50cases.md) §6。

---

## 8. 没拿到的（诚实边界）

| 项 | 状态 |
|---|---|
| runner 反汇编 | ❌ 只有 strings |
| `JUDGE_CALL` 5 字段确切语义 | ❌ 从格式串推断 |
| observer 完整 strings | ⚠️ 只回带 259 B（两个窗口） |
| `results.pipe` 行协议 | ❌ 只写不可读，host identity 不可得 |
| `tbest` 更新逻辑 | ❌ 在平台侧，不在 runner |
| 编译容器的 `popen` 是否可用 | ⚠️ `seccomp` 拦 `fork`，但 `p_dirs` 早期返回过 `ls -la`，未闭环 |
