# DFS bucket 副本恢复优化方案（并发协议与生命周期闭环版）

## 1. 背景与目标

当前 DFS bucket 副本恢复发生在 `MasterService` 初始化路径中。`ImmutableBucketAllocator::Init()` 扫描并校验 bucket 文件后，`RestoreRecoveredDfsReplicas()` 按 metadata shard 串行重建对象 metadata。恢复完成前 Master 不能快速进入 serving 状态，且大规模恢复会占用 shard 写锁。

实测 8,226.8 万 key：allocator 初始化、bucket 文件扫描和 allocator 元数据恢复约 561.470 秒；Master metadata 注册约 187.344 秒；整个 DFS 初始化约 755.475 秒。allocator 阶段约占 74.3%，metadata 注册阶段约占 24.8%。因此 allocator 阶段不能同步等待，必须异步化。

目标：

1. allocator 文件恢复使用 8 个 bucket worker；Master metadata 注册使用 32 个 shard worker。
2. allocator 准备阶段异步执行，Master 启动不等待 bucket 扫描和 allocator 元数据恢复完成。
3. metadata 注册异步执行，Master 启动不等待 metadata 恢复完成。
4. 恢复期间 Master 侧关闭 DFS 读写路径和驱逐/backfill；client DFS access policy 作为辅助，Master 侧闸门是最终安全边界。
5. 正常完成后整体打开 DFS 可见性。
6. 失败或超时必须打开 DFS 闸门，不允许永久关闭 DFS；只暴露已提交且状态一致的 replica，未提交 key 快速失败或回退内存副本。
7. DFS 数据路径无需恢复时跳过整个恢复流程，且不关闭 DFS：不创建 recovery context，不启动 allocator/metadata worker 和 watchdog，不下发 `SetDfsAccessPolicy(false, false)`，Master 直接以 DFS 已开启状态进入 serving。
8. 30 分钟 watchdog 覆盖 allocator 准备和 metadata 注册；30 分钟表示恢复逻辑超时，不保证所有不可中断 I/O 线程在 30 分钟内退出。
9. 保证已有内存副本继续提供服务；恢复逻辑不得阻塞纯 Ping、client TTL 更新和健康检查主路径。
10. 避免恢复任务长时间持有 metadata shard 写锁。
11. 同 key 冲突和幂等处理在阶段一实现。
12. 本方案暂不新增指标统计；仅保留必要的错误日志和恢复进度日志。

**“恢复允许部分完成”的分阶段语义：**

- **allocator 阶段：严格失败。** 非预期 allocator 失败不发布任何本轮 allocator 结果，`allocator_ready` 保持 false，不启动 metadata 阶段，DFS 请求返回不可用。
- **metadata 阶段：允许部分 COMMITTED。** 部分 shard/batch 已提交且状态一致的 replica 可保留。
- **整流程失败/超时：允许已 COMMITTED 的 metadata 部分可见。** 未提交 key 快速失败或回退内存副本。

目标 6 中“恢复允许部分完成或失败”仅适用于 metadata 阶段和整流程失败后的部分可见性，不适用于 allocator 阶段。

**“无需恢复”快速路径语义：**

- **判定时机。** 前置探测必须在关闭 DFS 闸门、创建 recovery context、启动恢复 worker/watchdog 和传播 client policy 之前完成。
- **判定依据。** 一次目录列举得到的 `.meta`/`.data` 配对表：DFS 根目录或 bucket 目录不存在、目录为空、没有任何 `.meta` 文件（只有 orphan `.data` 也算无需恢复），都判定为 `NO_RECOVERY_REQUIRED`。
- **判定结果。** 直接跳过 allocator 准备和 metadata 注册，保持 DFS 已开启，`dfs_visibility = FULL_VISIBLE`，`allocator_ready` 和 `allocator_handle_published` 保持正常服务状态，不下发 `SetDfsAccessPolicy(false, false)`，不进入 `PREPARING/RUNNING/TIMEOUT/FAILED`。
- **与失败严格区分。** 权限错误、I/O 错误、目录读取失败等扫描异常不是“无数据”，必须按 6.3 的非预期失败处理，不得利用本快速路径打开或关闭 DFS；`.meta` 存在但全部校验失败时，按 3.2 删除该 bucket 后若本轮候选为 0，仍然属于“已执行恢复但无候选”，直接发布 `FULL_VISIBLE`，不启动 metadata 阶段。
- **root replacement。** 新根目录无可恢复数据时同样保持 DFS 开启，不因 replacement 进入关闭 DFS 的恢复态；只有在确认新根存在可恢复数据时，才按 4.4 切换闸门。

---

## 2. 关键默认值

| 项目 | 默认值 | 说明 |
|---|---:|---|
| allocator bucket worker | 8 | 并行读取/解析不同 bucket；不并发写 allocator 核心索引 |
| allocator 合并 | 单线程 | 按 bucket_id 升序合并；重复 key 和 allocator 索引由单一提交路径更新 |
| allocator 非预期失败策略 | 严格失败 | 不发布任何本轮 allocator 结果；见 6.4 |
| 无需恢复探测 | 启动路径同步目录列举 | 仅 stat/配对，不读 bucket 内容；无 `.meta` 即跳过恢复且保持 DFS 开启 |
| metadata worker | 32 | 独立线程池；不同 shard 并行，同一 shard 任意时刻最多一个活动批次 |
| 同一 shard 并发 | 1 | 通过 scheduled + active_owner 保证 |
| metadata batch size | 初始 512 | 可调 256~2048；目标单批锁持有 10~20 ms |
| watchdog | 30 分钟 | 从恢复流程启动开始计时 |
| recovery_drain_timeout | 30 秒，可配置 | watchdog 超时后等待非线性化 worker 退出的上限 |
| master_shutdown_drain_timeout | 可配置 | shutdown 等待 active/draining context 的上限，超过后转移给进程级 owner |
| deferred stale 软/硬上限 | 可配置，按 extent 数和字节数双维度 | 硬上限只暂停新 B 类提交 |
| 同 key 情况 B | 保留内存副本，跳过 key | 恢复 extent 进入 DeferredStaleManager，不立即 Free |
| 同 key 情况 C | 防御性跳过 | 正常流程不应出现 |
| 同 key 情况 D | 无 | 不设计 |

---

## 3. 当前实现与恢复约束

### 3.1 当前启动链路（含本方案新增的前置探测分支）

```text
MasterService 构造
  -> InitDfsAllocatorFromEnvironment
    -> 前置探测：DFS 数据路径是否存在可恢复数据
       -> 无需恢复（路径/目录为空、无 .meta、仅 orphan .data）
            -> NO_RECOVERY_REQUIRED，跳过后续恢复，enable_dfs_ = true
       -> 存在可恢复数据
            -> ImmutableBucketAllocator::Init
              -> RecoverFromDisk
            -> RestoreRecoveredDfsReplicas
       -> 扫描异常 -> 失败/重试路径，不按无需恢复处理
  -> enable_dfs_ = true
  -> 启动 RPC 服务
```

关键位置：

- `ImmutableBucketAllocator::RecoverFromDisk()`：`mooncake-store/src/storage/distributed/immutable_bucket_allocator.cpp`
- `MasterService::RestoreRecoveredDfsReplicas()`：`mooncake-store/src/master_service.cpp`
- `MasterService::DfsEvictionThreadFunc()`：`mooncake-store/src/master_service.cpp`

当前 `bucket_allocator_` 是 borrowed pointer，且 `Init()`、`RestoreRecoveredDfsReplicas()` 都是同步调用。本方案要求先补齐 ownership 和 shutdown 设计，再实施异步化。

### 3.2 bucket 恢复规则

- 只有 `COMMITTED` entry 可以恢复为可读 DFS 副本。
- metadata version、checksum、bucket ID、alignment、capacity、append offset 和 data 文件边界必须校验通过。
- metadata 无法证明正确时，删除整个 bucket 的 `.meta` 和 `.data`；删除顺序为先 `.meta` 后 `.data`。
- 只有 `.data` 没有 `.meta` 的文件视为 orphan，不恢复其中内容。
- 重复 key 按 `(generation, bucket_id, entry_offset)` 的最大值选择。
- 恢复后的 bucket 全部视为 sealed，不能继续写入。
- 旧 bucket ID 和 generation 不能复用。

allocator 8 并发只并行不同 bucket 的读取和解析；allocator 核心索引更新、重复 key 选择和恢复候选提交仍由单线程合并完成。

### 3.3 allocator 阶段优化顺序

本方案暂不新增指标统计。allocator 优化以现有日志、基线耗时和恢复结果一致性对比为准。

1. 保留现有日志并补充必要的阶段耗时日志：目录扫描、bucket 读取/解析、checksum/结构校验、候选生成。日志按 bucket 或时间窗口采样。
2. 不改变语义的局部优化：目录只扫描一次，构建 `.meta`/`.data` 配对表；文件读取解析校验不持 allocator 全局 mutex；对 `buckets_`、`key_index_`、恢复候选容器提前 `reserve`；及时释放单 bucket 临时 buffer；避免重复 `stat`、打开和路径构造。
3. 受控 bucket 级并行：目录扫描线程生成 bucket work item，8 个 worker 读取/解析不同 bucket，单线程合并。

验收条件：同一份 DFS 数据恢复出的 bucket、entry 状态、重复 key 选择、generation、恢复候选数量和 checksum 结果与基线完全一致。

---

## 4. 生命周期、状态拆分与锁顺序

### 4.1 Ownership

```text
DfsRecoveryContext：
  持有本轮 allocator owner 的共享所有权；
  持有本轮恢复的 candidate 集合及提交状态；
  持有 allocator worker、metadata worker 的调度状态；
  持有 recovery generation、deadline、cancellation flag；
  通过受控接口引用 DeferredStaleManager，不直接持有 deferred list。

MasterService：
  持有恢复控制器；
  持有可安全访问的 allocator handle；
  不把裸 MasterService 指针传给 worker。

Worker：
  通过 DfsRecoveryContext 获取 allocator 和 candidate；
  不直接持有裸 MasterService 指针。

watchdog：
  持有 context 的 weak_ptr 或受控引用；
  通过 recovery_publish_mutex 做状态切换和取消；
  不直接访问已销毁 allocator。

DeferredStaleManager：
  由 allocator owner 持有；
  跨 recovery context 生命周期存在；
  新 context 通过受控接口注册/引用，不直接共享 list 对象。
```

推荐 allocator owner 使用 `shared_ptr` 或等价受控句柄；`fs_adapter_` 由 allocator 持有。若暂时不能改 shared ownership，则必须保证 MasterService 的 allocator 生命周期覆盖所有 context，且 shutdown 时等待 worker drain 后才能销毁或替换 allocator。

### 4.2 allocator lifecycle 与 DFS visibility 拆分

**allocator lifecycle：**

```text
OWNER_CREATED
  -> PREPARED
  -> READY
  -> RETIRED
  -> DESTROYED
```

- `OWNER_CREATED`：context 持有 allocator owner，扫描/解析/合并未完成，DFS 数据路径不可访问。
- `PREPARED`：文件扫描、解析、单线程合并完成，candidate 仍在 allocator 侧，DFS 不可访问。
- `READY`：在 recovery_publish_mutex 内完成 candidate 转移，`allocator_ready = true`，metadata 阶段可用；DFS 是否可见由 visibility 决定。
- `RETIRED`：root replacement 或 shutdown 后不再发布新结果，等待 worker drain。
- `DESTROYED`：worker drain 后销毁。

**DFS visibility：**

```text
HIDDEN
  -> PARTIAL_VISIBLE
  -> FULL_VISIBLE
```

- `HIDDEN`：DFS 请求被闸门关闭或 allocator 未 ready。
- `PARTIAL_VISIBLE`：失败/超时后打开闸门，仅 COMMITTED 且状态一致的 replica 可见。
- `FULL_VISIBLE`：正常完成，整体打开 DFS 可见性。
- 无需恢复（`NO_RECOVERY_REQUIRED`）：从未进入 `HIDDEN`，直接保持 `FULL_VISIBLE`。

**allocator handle 是否已发布给 DFS 数据路径**单独用 `allocator_handle_published` 原子表示，仅在 recovery_publish_mutex 内设置。它不等于 `allocator_ready && master_dfs_accessible`；只有正常完成或失败打开闸门且 allocator_ready 时，才在 publish lock 内设置。代码中 DFS 数据路径只能通过 published handle 访问 allocator；`READY` 只表示 metadata 阶段可以使用，不表示 DFS 可访问。

published handle 使用不可变的 `PublishedAllocatorHandle { handle, allocator_epoch, recovery_generation }` 快照，通过 `atomic_load/atomic_store` shared ownership 或等价 RCU 方式发布。DFS 请求先读取同一份 handle 快照，再校验 epoch；shared ownership 必须覆盖整个请求生命周期，不能只读取布尔标志后再访问可能已被替换的 allocator。

### 4.3 锁顺序与 publish lock 边界

使用 `recovery_publish_mutex` 保护：状态发布、candidate 所有权转移、allocator_handle_published、DFS visibility 切换、cancellation。

固定锁顺序：

```text
recovery_publish_mutex 与 metadata shard lock 不得嵌套获取。
```

worker 提交顺序：

```text
1. 不持有 metadata shard 锁时读取 atomic recovery state 快照；
2. 获取 metadata shard 锁；
3. 在 shard 锁内再次读取 atomic state / generation / allocator epoch；
4. 完成提交或取消；
5. 释放 metadata shard 锁；
6. 不获取 recovery_publish_mutex。
```

禁止：

```text
recovery_publish_mutex -> metadata shard lock
metadata shard lock -> recovery_publish_mutex
```

publish lock 内不获取 metadata shard 锁；metadata shard 锁内不获取 publish lock。

### 4.4 Shutdown 与 root replacement 最终策略

**root replacement 顺序：**

```text
1. acquire recovery_publish_mutex，阻止旧 context 新提交；
2. 标记旧 context CANCELLED；
3. 等待旧 metadata worker drain，或将其转入 DRAINING；
4. 按旧 allocator epoch 清理旧恢复 metadata；
5. 发布新 allocator handle；
6. 新 recovery 使用新 recovery generation 和 allocator epoch。
```

如果无法等待旧 worker，必须先禁止旧 worker 开始新的线性化提交，并等待已经线性化的 batch 完成；之后才能清理旧 epoch metadata。残留 worker 在 shard 锁内除了检查 candidate 的 recovery generation/allocator epoch，还必须检查“当前 published allocator epoch”是否仍等于 candidate allocator epoch；不匹配则置 CANCELLED，不插入 map。仅检查 candidate 自带旧 epoch 不够，也不能替代等待已线性化写入完成。

新根目录无需恢复时例外：前置探测判定 `NO_RECOVERY_REQUIRED` 后不进入取消/drain 恢复流程，保持 DFS 开启，不向 client 传播禁用 policy。

**shutdown 最终策略：**

```text
1. 停止新 DFS 请求和恢复任务提交；
2. publish lock 内标记 context CANCELLED；
3. 等待 active/draining context，上限 master_shutdown_drain_timeout；
4. 超过上限后，将 context 转移给进程级 retired context registry 持有；
5. MasterService 可继续销毁，retired context 不得访问已销毁 MasterService；
6. 进程退出时由操作系统回收不可中断 I/O。
```

即采用“有限等待 + 超时转移给进程级 owner”策略，避免 shutdown 无限等待。

---

## 5. 总体架构、状态机与发布协议

### 5.1 总体流程

```text
MasterService 构造
  -> 初始化恢复状态和 DFS 闸门
  -> 前置探测 DFS 数据路径是否可恢复
     -> 无需恢复：state = NO_RECOVERY_REQUIRED，保持 DFS 开启，
        dfs_visibility = FULL_VISIBLE，继续启动 RPC，跳过以下恢复步骤
     -> 扫描异常：进入失败/重试路径，不按无需恢复处理
  -> recovery_in_progress = true，Master 拒绝新的 DFS 读写和驱逐/backfill
  -> 向已建立 session 的 client 传播 DFS policy
  -> client 调用 SetDfsAccessPolicy(false, false)
  -> 创建 DfsRecoveryContext，allocator 进入 OWNER_CREATED
  -> 启动 allocator 后台准备（8 bucket worker）
  -> 启动 watchdog（30 分钟）
  -> 继续启动 RPC

allocator 后台准备
  -> 复用前置目录列举的配对表（不重复扫描目录）
  -> 8 worker 并行读取/解析
  -> 单线程按 bucket_id 升序合并
  -> allocator 进入 PREPARED
  -> 尝试在 recovery_publish_mutex 内进入 READY

metadata 注册阶段
  -> 按 shard 分组，per-shard cursor + scheduled + active_owner
  -> 全局 ready-shard queue
  -> 32 metadata worker 消费
  -> 每批加锁、检查、提交、解锁、让出

正常完成
  -> 等待 worker 退出
  -> finalize
  -> publish lock 内 state = COMPLETED，visibility = FULL_VISIBLE，
     allocator_handle_published = true

失败或超时
  -> publish lock 内 state = TIMEOUT/FAILED，cancelled = true
  -> 停止新提交，等待已线性化批次完成
  -> 打开 DFS 闸门，visibility = PARTIAL_VISIBLE（allocator_ready 时）
```

### 5.2 状态定义

顶层恢复状态：

```text
DISABLED              // DFS 未启用
NO_RECOVERY_REQUIRED  // 前置探测确认无需恢复；不经 PREPARING，直接保持 DFS 可见

PREPARING
  -> RUNNING
  -> COMPLETED
  -> FAILED
  -> TIMEOUT
  -> DRAINING
  -> CANCELLED
```

`NO_RECOVERY_REQUIRED` 是“未执行恢复”的终态：`allocator_ready` 和 `allocator_handle_published` 维持正常服务状态，`dfs_visibility = FULL_VISIBLE`，`recovery_in_progress = false`，不创建 recovery context，也不启动 watchdog。它与 `COMPLETED` 的区别仅在于没有执行 bucket 内容扫描、合并和 metadata 注册。

如果存在 `.meta` 但校验后本轮候选为 0，则走 `PREPARING -> COMPLETED`，同样直接发布 `FULL_VISIBLE` 且不启动 metadata 阶段；不进入 `TIMEOUT/FAILED`。

状态与内存模型：

```text
std::atomic：
  state
  allocator_ready
  allocator_handle_published
  dfs_visibility
  recovery_in_progress
  master_dfs_accessible

recovery_publish_mutex 保护：
  上述状态的合法组合、状态转换、candidate 所有权转移、发布句柄替换和取消操作。
```

worker 和 DFS 请求路径可以无锁读取 atomic 状态；涉及多个状态的判断必须通过统一快照函数，不能自行组合独立字段。所有状态转换仍必须在 `recovery_publish_mutex` 内完成。删除原 `metadata_recovery_state`；metadata 阶段是否运行由 `state == RUNNING && allocator_ready` 推导。

### 5.3 recovery_publish_mutex 发布协议

**allocator READY 发布：**

```text
acquire recovery_publish_mutex
  -> 检查 recovery_generation 匹配
  -> 检查 state == PREPARING
  -> 检查 now <= deadline
  -> 检查 !cancelled
  -> 检查 allocator 未发生非预期失败
  -> 将 candidates 从 allocator 侧转移到 context
  -> allocator_ready = true
  -> state = RUNNING
  -> 通知 metadata scheduler
release recovery_publish_mutex
```

**watchdog TIMEOUT：**

```text
acquire recovery_publish_mutex
  -> 若 state in {PREPARING, RUNNING}:
       state = TIMEOUT
       cancelled = true
  -> 若 state 已是 TIMEOUT/FAILED/CANCELLED/DRAINING: no-op
release recovery_publish_mutex
```

**正常完成：**

```text
acquire recovery_publish_mutex
  -> 若 state == RUNNING 且所有 worker 已退出且 finalize 完成:
       state = COMPLETED
       dfs_visibility = FULL_VISIBLE
       master_dfs_accessible = true
       allocator_handle_published = true
       recovery_in_progress = false
release recovery_publish_mutex
发布 client policy：SetDfsAccessPolicy(true, true)

client policy 传播在释放 `recovery_publish_mutex` 后执行，不得在 publish lock 内执行网络 RPC 或等待 client ACK。
```

**失败/超时打开闸门：**

```text
等待 inflight_linearized == 0
若等待超时：
  保持 state = DRAINING、dfs_visibility = HIDDEN；
  不发布新的 DFS handle；
  由进程级 retired context registry 或 shutdown 策略继续收敛；
  结束本次打开闸门流程。
若等待成功：
  acquire recovery_publish_mutex
    -> 若 allocator_ready:
         dfs_visibility = PARTIAL_VISIBLE
         master_dfs_accessible = true
         allocator_handle_published = true
       else:
         dfs_visibility = HIDDEN
         master_dfs_accessible = true
         allocator_handle_published = false
    -> recovery_in_progress = false
  release recovery_publish_mutex
  -> 若 allocator_ready:
       发布 client policy：SetDfsAccessPolicy(true, false)
     else:
       发布 client policy：SetDfsAccessPolicy(false, false)
```

`COMPLETED`、`FAILED`、`TIMEOUT`、watchdog 启动失败和 shutdown 的最终发布协议都必须清除 `recovery_in_progress`。`SetDfsAccessPolicy` 是 client 侧辅助策略，必须在 Master 状态发布之后、释放 publish lock 后执行；不得在 publish lock 内执行网络 RPC 或等待 client ACK。Master DFS 闸门仍是最终安全边界。publish lock 只保护恢复控制状态和所有权转移，不参与单 key 提交。

---

## 6. allocator 异步准备与 8 并发

### 6.1 异步启动

```text
PrepareDfsRecovery() -> 前置探测无需恢复时直接返回 NO_RECOVERY_REQUIRED，不创建 context
                    -> 否则创建 context 并接管 allocator owner，进入 OWNER_CREATED
StartDfsRecoveryAsync(context)
  -> 设置 PREPARING
  -> 启动 allocator 后台线程
  -> 启动 watchdog
  -> 返回 Master 启动路径
```

前置探测在 `PrepareDfsRecovery()` 内、创建 context 之前完成。返回 `NO_RECOVERY_REQUIRED` 时，Master 启动路径不等待任何恢复任务，不关闭 DFS 闸门，不传播禁用 policy。

Master 启动路径只等待：前置目录列举和 `NO_RECOVERY_REQUIRED` 判定；恢复状态和 DFS 闸门已设置；allocator owner 生命周期保护已建立；allocator 后台任务已成功启动；watchdog 已成功启动（失败则立即 FAILED 并打开闸门）；metadata 调度器已初始化。Master 不等待 bucket 内容扫描、allocator 元数据恢复和 metadata 注册完成。

### 6.2 allocator 8 worker 执行模型

```text
目录列举（启动路径同步，仅 stat/配对）
  -> 只列举目录一次，生成 .meta/.data 配对表
  -> 无任何 .meta：NO_RECOVERY_REQUIRED，结束
  -> 有 .meta：配对表传入 recovery context
  -> 生成 bucket work item
  -> 有界队列（上限建议 2 * worker_count）
  -> 8 个 allocator worker 读取/解析不同 bucket
  -> worker 生成局部结果并标记 invalid/orphan
  -> 单线程合并
       -> 按 bucket_id 升序处理 worker 结果
       -> 更新 buckets_、key_index_、generation 索引、live bytes、bucket 状态
       -> 按 (generation, bucket_id, entry_offset) 最大值选择重复 key
       -> 生成 recovered replicas
       -> 执行或安排 .meta 错误 bucket 删除、orphan .data 清理
  -> allocator 进入 PREPARED
  -> 尝试在 recovery_publish_mutex 内进入 READY
```

前置探测复用这次目录列举的结果：启动路径同步完成一次目录列举并生成 `.meta`/`.data` 配对表（只 stat/配对，不读取 bucket 内容、不校验 checksum），若无任何 `.meta` 文件则直接返回 `NO_RECOVERY_REQUIRED`，不再启动 worker 和 watchdog，也不关闭 DFS 闸门。该同步步骤只增加一次目录列举开销，bucket 内容读取与校验仍在后台异步执行；配对表随 context 传入，后台阶段不再重复扫描目录。

确定性合并规则：

- worker 结果必须按 `bucket_id` 升序进入单线程合并。
- 重复 key winner 沿用 `(generation, bucket_id, entry_offset)` 最大值规则。
- worker 完成顺序不得影响最终 allocator 状态。
- `next_bucket_id_`、`next_generation_`、live bytes、bucket 状态和 candidate 顺序由合并阶段统一确定。
- `.meta` 错误 bucket 的删除由合并阶段或独立串行清理执行；删除顺序先 `.meta` 后 `.data`；worker 只报告。
- orphan `.data` 删除可并行但必须幂等且不修改 allocator 核心索引。
- 不允许 worker 并发修改 `buckets_`、`key_index_`、generation 索引和全局计数。

**峰值内存控制：**

- allocator worker 输入队列上限 `2 * worker_count`。
- 单 worker 持有 buffer 上限可配置，超过则暂停从队列取新 bucket。
- worker 局部结果在合并后立即释放。
- 估算 8 并发峰值内存 = `8 * 单 bucket 峰值 + 合并期全局索引 + candidate 容器`；超过预算则降低并发或改为流式合并。

### 6.3 正常校验失败 vs 非预期失败

```text
正常校验失败：
  metadata 无法证明正确，按既定规则删除整个 bucket 的 .meta/.data；
  先删 .meta 再删 .data；
  不算 allocator 部分失败，不阻塞 allocator_ready 发布；
  删除本身发生 I/O 错误时，升级为非预期失败。

非预期 allocator 失败：
  I/O 错误、protobuf 解析异常、worker 崩溃、bucket 未被处理、
  单线程合并异常、allocator 索引更新异常、删除失败。
```

### 6.4 严格失败与内部状态清理

首次实现采用严格失败：

```text
在 recovery_publish_mutex 内：
  allocator_ready 保持 false；
  不转移 candidates 到 context；
  不启动 metadata 阶段；
  state = FAILED，cancelled = true；
  allocator 进入 RETIRED；
  DFS 请求返回不可用，内存副本、heartbeat、健康检查正常；
  记录失败 bucket 和原因。
```

清理协议：

```text
在 recovery_publish_mutex 内：
  allocator_ready = false；
  allocator_handle_published = false；
  dfs_visibility = HIDDEN；
  已发布的 PublishedAllocatorHandle 原子替换为空；
停止所有 allocator worker；
不允许 backfill/DFS 使用旧 allocator；
已合并的内存索引不再对外发布，不进入 metadata map；
磁盘上已执行的 .meta/.data 删除结果保留，不恢复；
DeferredStaleManager 只有在已有 deferred extent 且确实需要跨轮次保留时，
才按 extent 级转移给新的 allocator owner；否则随旧 allocator 销毁；
仅保留 owner 直到 worker drain；
drain 后销毁整个 allocator；
后续重试创建新 recovery generation、新 allocator、新 context。
```

### 6.5 allocator retry 与 recovery generation

```text
每次 allocator retry 创建新的 recovery generation；
旧 generation 在 publish lock 内进入 CANCELLED；
旧 worker 禁止提交；
旧 allocator 只有在旧 worker drain 后才能释放；
新 allocator 不能复用旧 context、候选或 deferred list 对象。
```

同一时刻最多一个 active recovery context；draining context 可有多个但受上限。DeferredStaleManager 通过受控接口跨轮次引用。

---

## 7. Metadata 32 并发、调度与线性化

### 7.1 scheduled + active_owner + 队列项失效协议

每个 shard 维护：

```text
cursor
bool scheduled          // 受 ready_queue_mutex 保护
activity_token active_owner  // 受 ready_queue_mutex 保护；null 表示无活动 worker
uint64 schedule_sequence
```

全局 ready queue 项包含：

```text
(shard_id, recovery_generation, schedule_sequence)
```

**首次入队：**

```text
在 ready_queue_mutex 内：
  若 scheduled == false && active_owner == null:
    scheduled = true;
    ++schedule_sequence;
    push (shard_id, generation, schedule_sequence);
```

**出队与 claim：**

```text
worker 在 ready_queue_mutex 内出队；
检查：
  recovery_generation 仍是当前轮次；
  shard 未取消；
  schedule_sequence 仍是当前有效 sequence；
  active_owner == null。
全部满足才：
  active_owner = 当前 worker token；
  scheduled 保持 true；
  解锁后执行该 shard 的下一批。
任一不满足：丢弃该队列项，不执行。
```

**batch 完成与 activity 转移：**

```text
worker 先释放 metadata shard 锁；
然后在不持有 shard 锁的情况下进入 ready_queue_mutex：
  若该 shard 还有下一批且未取消：
    active_owner = null；
    ++schedule_sequence；
    scheduled = true；
    push 新队列项；
    // 原 worker 之后不得再访问该 shard
  若没有下一批或已取消：
    active_owner = null；
    scheduled = false；
    // 不再入队
  解锁，原 worker 退出。
```

关键：重新入队发生在原 worker 释放 shard 锁并清空 `active_owner` 之后，由队列锁完成 owner 转移；仅保持 `scheduled=true` 不足以证明无并发，必须依赖 `active_owner` 和 `schedule_sequence`。

**取消与旧队列项：**

```text
取消时在 ready_queue_mutex 内标记 shard cancelled；
不立即清空队列；
worker 出队时检查 generation、cancelled、schedule_sequence、active_owner；
旧队列项因 sequence 失效或 cancelled 被丢弃；
最后一批被丢弃或完成后将 scheduled=false、active_owner=null。
```

### 7.2 worker 异常与持锁清理

```text
worker 任务使用 RAII 锁（MetadataShardAccessorRW），异常路径保证解锁。
context 维护 inflight_shards 集合。
可捕获异常退出时：
  RAII 解锁；
  context 在 ready_queue_mutex 内清除该 shard active_owner/scheduled 或标记 FAILED；
  已入队未执行的 shard 按取消处理。
不可捕获崩溃（segfault 等）：
  视为 Master 进程级失败，不在本方案恢复范围内；
  Master 重启后由新 recovery generation 重新恢复。

测试中的“worker 崩溃”仅指进程级重启恢复；单进程继续运行只验证可捕获异常和 RAII 清理。
```

### 7.3 小批次短锁与 TIMEOUT 线性化点

每批独立获取和释放 `MetadataShardAccessorRW`。初始 `batch_size = 512`，目标单批锁持有 10~20 ms。降速信号源限定为 worker 本地计时和现有 heartbeat/健康检查/RPC 长尾日志；不新增指标。

**提交线性化点：**

```text
worker 在 metadata shard 锁内读取 state == RUNNING，
并开始 map 插入，即视为该 batch 在 TIMEOUT 之前线性化。
watchdog 只阻止之后开始提交的 batch。
```

TIMEOUT 后：

```text
尚未在 shard 锁内读取到 RUNNING 的批次：
  shard 锁内检查 state != RUNNING，直接置 CANCELLED，不插入 map。
已线性化的批次：
  在开始 map 插入前创建 LinearizedBatchGuard，计数 +1；
  允许完成插入，candidate 置 COMMITTED；
  释放 shard 锁后 guard 析构，计数 -1。
```

`LinearizedBatchGuard` 必须覆盖所有可能修改 metadata map 的路径；worker 异常、取消和正常完成都由 RAII 保证计数归还。

打开 DFS 闸门前：

```text
等待 inflight_linearized 归零，或通过获取所有相关 shard 锁确认无线性化写入；
等待上限受 recovery_drain_timeout 约束，不无限延长。
由于线性化临界区目标 10~20 ms，预期快速完成。
若超过 drain timeout 仍未归零：
  不打开 PARTIAL/FULL 闸门，不发布新的 DFS handle；
  保持 context = DRAINING，由进程级 retired context registry 持有；
  由进程级故障处理或 Master shutdown 策略继续收敛。
```

### 7.4 锁内操作与资源隔离

metadata shard 写锁内只允许：查找 key；判断 metadata 类型；检查 candidate 状态和 generation；检查当前 published allocator epoch；创建/更新内存 metadata；更新 shard 计数；更新 candidate 审计状态。

锁内禁止：DFS 文件读写；`Free()`；等待 future/条件变量/线程池；网络 RPC；snapshot/allocator 长操作；大对象日志；操作 DeferredStaleManager 队列；获取 recovery_publish_mutex。

资源隔离：allocator worker 8、metadata worker 32、RPC server 线程池相互独立；恢复 worker 不占用 heartbeat、health check、纯 Ping 的 handler 线程；纯 Ping 不获取 metadata shard 锁。

---

## 8. DFS 闸门唯一判定与 access epoch

### 8.1 启动路径

```text
前置探测 DFS 数据路径
  -> NO_RECOVERY_REQUIRED：保持 DFS 已开启，不创建 context，继续启动 RPC
  -> 存在可恢复数据：关闭闸门并继续
PrepareDfsRecovery()
StartDfsRecoveryAsync(context)
StartDfsRecoveryWatchdog()
继续启动 RPC
```

Master 启动后允许：内存副本查询/写入、client 心跳、健康检查、client monitor、失联检测、非 DFS metadata RPC、Mount/Unmount。恢复启动时，已建立 session 的 client 调用 `SetDfsAccessPolicy(false, false)`；新建或重连 session 在收到恢复状态前也默认关闭 DFS 读写。恢复期间 Master 侧禁止或降级 DFS replica 读取/创建/backfill、bucket eviction、依赖 DFS 完成状态的请求。`NO_RECOVERY_REQUIRED` 路径不执行上述降级，也不传播禁用 policy。

### 8.2 DFS 请求唯一判定

所有 DFS RPC 必须使用统一函数，不允许各路径自行组合状态：

```text
dfs_read_allowed =
    master_dfs_accessible
    && allocator_ready
    && allocator_handle_published
    && dfs_visibility in {PARTIAL_VISIBLE, FULL_VISIBLE}
    && state in {NO_RECOVERY_REQUIRED, COMPLETED, TIMEOUT, FAILED, DRAINING}
    && session/request policy 允许

dfs_write_allowed =
    state in {NO_RECOVERY_REQUIRED, COMPLETED}
    && master_dfs_accessible
    && allocator_ready
    && allocator_handle_published
    && session/request policy 允许
```

`allow_dfs_read` / `allow_dfs_write` 不再作为独立判定源；如保留，仅作为状态记录或由上述函数派生。`recovery_in_progress` 优先于任何 session policy 检查。

### 8.3 access epoch 首版优先级

首版实现必须二选一，不能同时作为默认实现：

```text
如果现有 RPC 能可靠关联 session：
  使用 session 级 access epoch：
    session 保存 current/ack epoch；
    heartbeat response 发布 current epoch；
    client 下一次 heartbeat 或 RPC 更新 ack；
    Master 对 session.ack != current 的 DFS RPC 拒绝或回退；
  不要求每个 DFS RPC 新增字段。

如果现有 RPC 不能可靠关联 session：
  完全关闭 Master 侧 epoch 拒绝逻辑；
  只保留 Master DFS 闸门和 client 本地 SetDfsAccessPolicy；
  不尝试从请求推断 epoch，不修改所有 DFS RPC。
```

RPC handler 入口和访问 metadata 前重新检查 `dfs_read_allowed` / `dfs_write_allowed`；不依赖请求进入时状态。client 重连建立新 session 时返回 current epoch，ack 初始未确认；在 session 收到恢复结果前保持 `SetDfsAccessPolicy(false, false)`。恢复结果发布后：`FULL_VISIBLE` 调用 `SetDfsAccessPolicy(true, true)`；`PARTIAL_VISIBLE` 调用 `SetDfsAccessPolicy(true, false)`；`HIDDEN` 保持 `SetDfsAccessPolicy(false, false)`。

### 8.4 Mount/Unmount 与 DFS Put

```text
恢复期间 Mount 允许：返回 session 带当前 epoch；不触发 DFS 数据路径，session 仍可用于内存副本路径。
Unmount 是控制面操作，正常处理，不等待恢复，也不触发 DFS allocator 清理。
Mount/Unmount 不调用 `dfs_read_allowed` / `dfs_write_allowed`；只有实际 DFS Get/Put 进入统一 DFS 判定。
DFS Get：allocator_ready=false 返回 UNAVAILABLE；PARTIAL_VISIBLE 时 COMMITTED 可读，未提交快速失败/回退内存。
DFS Put：恢复期间不降级为仅写内存副本；返回 UNAVAILABLE/RETRY_LATER。
```

---

## 9. Candidate 提交、COMMITTED 生命周期

### 9.1 Candidate 状态

```text
PENDING
INSTALLING
COMMITTED
SKIPPED_CONFLICT
DEFERRED_B
CANCELLED
FAILED
```

### 9.2 提交边界与可见性

可见性唯一依据是 metadata map 中的提交标记：`recovery_source`、`recovery_generation`、`entry_generation`、allocator epoch。candidate 状态是同 shard 锁内的审计更新，不单独决定可见性。

在同一个 metadata shard 写锁临界区内：

```text
1. 检查 state == RUNNING；
2. 检查 recovery_generation 匹配；
3. 检查 candidate allocator_epoch == 当前 published allocator epoch；
4. 重新查找 key；
5. 按冲突规则决定 INSTALL / SKIP / FAIL / DEFER_B；
6. INSTALL：插入 map 并写提交标记，candidate 置 COMMITTED；
   SKIP：candidate 置 SKIPPED_CONFLICT；
   DEFER_B：candidate 置 DEFERRED_B，不操作 manager 队列；
   FAIL：candidate 置 FAILED；
7. 释放 shard 锁。
```

TIMEOUT 后 INSTALLING：按 7.3 线性化规则处理；已线性化批次可完成，未线性化批次置 CANCELLED。

### 9.3 COMMITTED 后续生命周期

**Put/Upsert 覆盖：** 成功后新 metadata 使用新版本，不带 `recovery_source`；旧恢复 metadata 被版本覆盖；Put 失败则旧 COMMITTED 保持原状。

**root replacement：** 先按 4.4 取消并 drain 旧 context，再按旧 allocator epoch 批量失效旧恢复 metadata；发布新 allocator handle 前完成清理。若无法 drain，每个提交必须检查当前 published allocator epoch，不匹配则 CANCELLED。

**下一轮 recovery：** 依据 `(tenant,key)`、replica descriptor、allocator epoch、提交标记识别上一轮已提交项；同 epoch 且恢复来源则视为已提交跳过；不同 epoch 由 root replacement 处理；已被正常 Put 覆盖则按普通冲突规则处理。识别以 metadata map 为准，不依赖 candidate 状态持久化。

---

## 10. 同 Key 冲突与 DeferredStaleManager

### 10.1 冲突规则

candidate 携带 `recovery_generation`、`allocator_epoch`、`entry_generation`、`bucket_id`、`entry_offset`。worker 在 shard 锁内重新查找 key。

- 情况 A：key 不存在 → INSTALL，COMMITTED。
- 情况 B：已有有效内存副本 → 保留内存副本，candidate 置 SKIPPED_CONFLICT 或 DEFERRED_B；恢复 extent 进入 DeferredStaleManager，不立即 Free。
- 情况 C：已有新 DFS 副本或 replication → 防御性跳过，SKIPPED_CONFLICT。
- 情况 D：无。

### 10.2 DeferredStaleManager extent 级确认与线程模型

**extent 唯一标识：**

```text
deferred_extent_id = {
  allocator_epoch,
  bucket_id,
  entry_offset,
  entry_generation
}
```

**确认接口：**

```text
register_deferred(deferred_extent_id, key, memory_replica_version, recovery_generation)
confirm_persisted(key, memory_replica_version, deferred_extent_id)
invalidate_memory_replica(key, memory_replica_version)
```

只有 `confirm_persisted` 指定的 extent id 进入可 Free 队列；不能按 key 统一释放。同一 key 多个 extent、不同 epoch、不同内存版本分别管理。

**线程模型：**

```text
Manager 由 allocator owner 持有，内部 mutex 保护 deferred 集合和可 Free 队列。
Manager 状态：ACCEPTING -> QUIESCING -> TRANSFERRED/STOPPED。
register_deferred、stop_accepting、transfer_extents 共用 manager mutex 和 owner generation 检查；
只有 ACCEPTING 且 generation 仍有效时才能注册，转移完成后旧 manager 不再接受新 extent。
metadata shard 锁内只标记 candidate 状态，不操作 manager 队列；
锁外由 worker 调用 register_deferred，注册失败必须保留 extent 记录并进入 retry/FAILED 处理，不能静默丢失。
confirm_persisted 由 Put/backfill 完成且新 DFS 持久化确认的路径调用；
invalidate_memory_replica 由内存副本失效/淘汰路径调用，将 extent 重新纳入候选/backfill。
可 Free 队列由 allocator 现有回收线程或单独 finalize 线程消费；Free 不在 shard 锁内执行。
Manager 停止：allocator RETIRED 后进入 QUIESCING，停止新 register；先 drain 可 Free 队列，再转移未确认 extent 或随 allocator DESTROYED 释放。
root replacement：旧 manager 先 QUIESCING；已确认可 Free 的 extent 可继续回收，未确认 extent 按 extent id 原子转移到新 manager 或保留在旧 allocator 直到 drain。
```

**软/硬上限：** 按 extent 数和字节数双维度可配置。软上限降速、触发 backfill 确认和告警日志；硬上限只暂停新 B 类提交，B 类 candidate 置 DEFERRED_B，A 类继续；容量下降后重新入队；不得 Free 未确认唯一持久副本。

deferred 标记不持久化；下次恢复重新扫描时同一 extent 若再遇内存冲突，重新注册并按 extent id 去重。

### 10.3 幂等

相同 recovery generation 重复提交不产生重复 replica；已有内存副本跳过；已 COMMITTED 不回滚；worker 崩溃只影响未提交批次；失败/超时未提交不伪装成功；下一轮按 9.3 幂等识别。

---

## 11. Generation 区分

| 名称 | 用途 | 维护 | 校验 |
|---|---|---|---|
| entry generation | bucket 内 entry 版本，重复 key 选择 | allocator 合并 | 按 `(generation,bucket_id,entry_offset)` 最大值 |
| allocator epoch | DFS root/allocator 代际，descriptor 和 root replacement | root replacement | 提交时校验 candidate epoch == 当前 published allocator epoch |
| recovery generation | 本次异步恢复任务代际 | 每次新恢复任务 | 提交前校验当前 recovery generation |

---

## 12. 失败、超时与 DFS 打开矩阵

### 12.1 总原则

失败或超时必须打开 DFS 闸门，不允许永久关闭 DFS。打开后按状态降级：

- 无需恢复（前置探测确认路径无数据）：不进入失败路径，不关闭 DFS，不执行降级。
- `allocator_ready=false`：DFS 请求快速不可用；内存副本正常。
- `allocator_ready=true` 且 metadata 部分完成：COMMITTED 且一致 replica 可见；未提交快速失败/回退。
- 正常完成：FULL_VISIBLE。

### 12.2 失败矩阵

| 状态 | DFS 闸门 | allocator | 已恢复 metadata | DFS 请求 |
|---|---|---|---|---|
| 无需恢复（路径/目录为空、无 `.meta`、仅 orphan `.data`） | 保持打开 | 可用（未执行恢复） | 无 | 正常 |
| 前置扫描异常（权限/I/O） | 按失败策略 | 不可用 | 不可见 | 快速失败/内存回退 |
| allocator 准备中 | 关闭 | 不可用 | 不可见 | 快速失败 |
| allocator 非预期失败 | 打开 | 不可用 | 不可见 | 快速失败/内存回退 |
| allocator 超时 | 打开 | 不可用 | 不可见 | 快速失败/内存回退 |
| metadata 部分完成/超时 | 打开 | 可用 | COMMITTED 可见 | COMMITTED 可用，其他失败/回退 |
| 正常完成 | 打开 | 可用且 handle published | 全部 COMMITTED | 正常 |
| watchdog 启动失败 | 立即打开 | 按 allocator_ready | 按已提交 | 按 allocator 降级 |
| shutdown | 关闭 | 正在销毁/retired | 不可见 | 拒绝 |

client policy：

| Master 结果 | client policy |
|---|---|
| 无需恢复 | 不传播，保持现有 policy |
| 恢复中或 HIDDEN | `SetDfsAccessPolicy(false, false)` |
| FULL_VISIBLE | `SetDfsAccessPolicy(true, true)` |
| PARTIAL_VISIBLE | `SetDfsAccessPolicy(true, false)` |
| shutdown/allocator 不可用 | `SetDfsAccessPolicy(false, false)` |

### 12.3 Watchdog 与 draining

1. publish lock 内 CAS `PREPARING/RUNNING -> TIMEOUT`，设置 cancelled；已 TIMEOUT/FAILED/CANCELLED 则 no-op。
2. TIMEOUT 后 allocator worker 不得发布 READY、不得启动 metadata；未线性化批次在 shard 锁内检查 state 后 CANCELLED。
3. 等待已线性化批次完成（见 7.3）；打开闸门前确认无线性化 map 写入。
4. 非线性化 worker 等待上限 `recovery_drain_timeout`；正常归零后 context 可转 DRAINING 并继续持有 allocator owner。
5. 只有 `inflight_linearized == 0` 时才打开 DFS 闸门；allocator_ready 时 PARTIAL_VISIBLE，否则 HIDDEN。等待超时则保持 DRAINING/HIDDEN，不进入正常降级路径。
6. 闸门成功打开后发布 access epoch、恢复 client policy；未完成项交 backfill/重写/重试。
7. shutdown 按 4.4 有限等待，超时转移进程级 owner。

watchdog 自身启动失败：立即 FAILED，打开 DFS 闸门，按 allocator_ready 降级。

`NO_RECOVERY_REQUIRED` 路径不启动 watchdog，本节不适用。

---

## 13. 接口与模块调整

```cpp
std::shared_ptr<DfsRecoveryContext> PrepareDfsRecovery(); // 无可恢复数据时返回空，状态置 NO_RECOVERY_REQUIRED
void StartDfsRecoveryAsync(std::shared_ptr<DfsRecoveryContext> context);
void StartMetadataRecoveryAsync(std::shared_ptr<DfsRecoveryContext> context);
void RecoverDfsShardBatch(RecoveryTask task);
void FinalizeDfsRecovery(DfsRecoveryResult result);
void AbortDfsRecovery(DfsRecoveryStopReason reason);
```

`DfsRecoveryContext` 包含：recovery_generation、allocator_epoch、start_time、deadline、state、allocator_ready、pending/inflight_tasks、inflight_shards、candidates 审计状态、result counters、cancellation、draining 状态、allocator owner、DeferredStaleManager 受控引用。

`MasterService`：恢复控制状态、`recovery_publish_mutex`、DFS 闸门唯一判定、allocator 8 worker、metadata 32 worker、watchdog、session access epoch、shutdown/root replacement 流程、retired context registry。

`ImmutableBucketAllocator`：异步准备、candidate 安全转移、8 worker 只并行读取/解析、单线程按 bucket_id 合并、严格失败、删除顺序 `.meta` 后 `.data`、持有 DeferredStaleManager、stale finalize 不在 shard 锁内 Free。

---

## 14. 日志与可观测性

不新增 metrics。仅保留错误日志和恢复进度日志：状态切换、allocator READY、metadata 完成/失败/超时、watchdog、draining/retired context、失败原因、未处理 bucket/key、candidate 状态汇总、deferred 数量/字节数和软硬上限。日志按 generation/shard/bucket/batch/request_id 关联，按 key 数量或时间窗口限流。

无需恢复快速路径记录一条 INFO 日志，包含判定原因（路径不存在、目录为空、无 `.meta`、仅 orphan `.data`）、根路径和目录列举耗时；扫描异常按错误日志记录实际 errno/错误码，不得输出为“无需恢复”。

---

## 15. 验证方案

### 15.1 单元测试

- allocator 8 worker 合并确定性；非预期失败严格失败且不发布。
- publish lock 竞争：READY 与 TIMEOUT 互斥；TIMEOUT 后不得发布 READY。
- lifecycle/visibility 分离：READY 不等于 DFS 可见；HIDDEN/PARTIAL/FULL 正确。
- scheduled + active_owner：同 shard 无并发；旧 sequence 队列项被丢弃；取消后残留项不执行；worker 异常不永久卡 scheduled。
- TIMEOUT 线性化：已线性化批次完成，未线性化批次 CANCELLED；打开闸门前无线性化写入。
- COMMITTED 以 map 标记为唯一可见性；candidate 审计状态正确。
- Put 覆盖清除 recovery_source；root replacement 按 epoch 清理；下一轮幂等识别。
- DeferredStaleManager extent 级确认：同 key 多 extent 只释放确认的 extent；线程模型和停止协议。
- DFS 闸门唯一判定：不同 RPC 路径观察一致。
- access epoch 首版：能关联 session 时 ack 生效；不能关联时完全降级。
- shutdown 超时转移 retired context；root replacement 与旧 worker 竞态。
- 纯 Ping 不等待 shard 锁；Mount/DFS Put 语义正确。
- 无需恢复快速路径：空目录/无 `.meta`/仅 orphan `.data` 时跳过恢复且保持 DFS 开启，不创建 context、不启动 worker/watchdog、不传播禁用 policy；扫描异常不得被判定为无需恢复。

### 15.2 压力测试

1 万/100 万/8,000 万 key；持续 heartbeat、health check、Mount/Unmount、内存 Put/Get、DFS Get/Put、纯 Ping。通过条件：纯 Ping/健康检查不阻塞；同 shard 对象 RPC 不长锁超时；DFS 快速失败/回退；失败/超时后闸门打开且降级正确；allocator 未 ready 时 DFS 不可用；deferred 不泄漏且 B 类硬上限不阻塞 A 类；8 并发峰值内存不超预算。

---

## 16. 实施顺序

**阶段一：状态/锁协议、ownership、闸门、冲突与幂等**

- recovery_publish_mutex、READY/TIMEOUT/COMPLETED/FAILED 协议。
- lifecycle/visibility 拆分、DFS 闸门唯一判定。
- scheduled + active_owner + queue item 失效协议。
- candidate 状态、COMMITTED 原子性、TIMEOUT 线性化。
- 同 key A/B/C、DeferredStaleManager 最小 extent 级版本。
- 三种 generation、严格失败、shutdown/root replacement 最小流程。
- 无需恢复前置探测与快速路径：目录列举生成配对表、`NO_RECOVERY_REQUIRED` 判定、跳过恢复且不关闭 DFS。
- 至少 2 个 metadata worker 验证并发。

**阶段二：allocator 低风险优化**（日志、目录一次扫描、reserve、buffer 复用、一致性测试；不新增指标）

**阶段三：allocator 8 并发与 metadata 32 并发**（bucket 确定性合并、scheduled 协议、batch 512、降速基于本地计时/现有日志、finalize、manager 清理、draining 回收）

**阶段四：client policy 与 access epoch**（session ack 或完全降级二选一；Mount/Put 语义；旧 epoch 拒绝/回退）

**阶段五：压力验证与默认开启**（8,000 万 key；严格失败、PREPARING/RUNNING 超时、publish 竞争、scheduled 异常、worker 崩溃、shutdown、retry、root replacement、下一轮幂等；默认 allocator 8、metadata 32）

---

## 17. 结论

采用“allocator 后台异步准备 + 8 bucket worker 并行读取解析 + 单线程按 bucket_id 确定性合并 + recovery_publish_mutex 统一发布 + metadata 32 shard worker 小批次短锁 + scheduled/active_owner 调度 + Master/Client 双层 DFS 闸门 + 30 分钟 watchdog + 失败/超时必打开 DFS 闸门 + COMMITTED 以 map 提交标记为唯一可见性 + DeferredStaleManager extent 级管理”的组合方案。

关键原则：

1. allocator 阶段严格失败；metadata 阶段允许部分 COMMITTED；整流程失败/超时允许已 COMMITTED 部分可见，三者分开表述。
2. `allocator_ready`、candidate 转移、state 切换、metadata 调度唤醒在同一 `recovery_publish_mutex` 内完成；watchdog 超时也使用该锁，互斥幂等。
3. allocator lifecycle 与 DFS visibility 拆分；`allocator_handle_published` 单独表示 handle 是否发布给 DFS 数据路径，避免 READY 被误当可见。
4. scheduled 必须配合 active_owner 和 schedule_sequence；重新入队由队列锁完成 owner 转移；旧队列项按 generation/sequence/cancelled 失效。
5. DFS 请求使用唯一 `dfs_read_allowed` / `dfs_write_allowed` 判定，不允许各 RPC 自行组合状态。
6. COMMITTED 以 metadata map 提交标记为唯一可见性依据；candidate 状态同锁内审计更新。
7. TIMEOUT 线性化点定义为 shard 锁内读取 RUNNING 并开始插入；打开闸门前确认无线性化写入。
8. root replacement 先取消并 drain 旧 context，或每个提交检查当前 published allocator epoch；清理旧 epoch metadata 后再发布新 handle。
9. DeferredStaleManager 按 extent id 确认，不按 key 统一释放；明确线程模型、停止协议和软硬上限。
10. 固定锁顺序：publish lock 与 metadata shard lock 不嵌套。
11. access epoch 首版二选一：能关联 session 用 session ack；不能则完全降级为 Master 闸门 + client 本地策略。
12. shutdown 采用有限等待 + 超时转移进程级 owner，避免无限等待。
13. 不新增指标统计；降速信号来自 worker 本地计时和现有日志。
14. DFS 数据路径无需恢复时走 `NO_RECOVERY_REQUIRED` 快速路径：跳过恢复、保持 DFS 开启、不传播禁用 policy；扫描异常不得误判为无需恢复。