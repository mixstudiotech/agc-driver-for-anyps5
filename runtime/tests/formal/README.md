# 驱动简化审查与模型级形式验证

2026-12-06 PRT 修复：重新核对了 `residency/mod.rs` 中未改变的 Queue 输入域并更新
文件绑定。原 27 项模型仍为 20 UNSAT / 7 预期 SAT；它们不证明新增的稀疏导入重试逻辑。
该路径另由 `runtime/tests/amm/sparse_retry.rs` 的真实 WDDM 映射和 GPU 读回测试覆盖。
本次重跑输出位于 `.build/guest-import-20261206/formal/`。

## 2026-12-06：计算跳转寄存器借用扩展

新增两个 UNSAT 命题，分别检查源/目标重叠时仍捕获原始 64 位目标，以及调用返回值与
其余 guest SGPR 在恢复入口后的等价性。新增两个预期 SAT 反例检查错误地恢复旧返回值、
跳过恢复入口两种方案。当前合计 **20 UNSAT / 7 预期 SAT**，27 份 SMT2 已用独立
fresh Solver 重放。最终源码重跑输出位于 `.build/swappc-20261206/formal-final/`。

新增模型人工对应普通 SGPR 对的保存/复制/恢复操作；不证明特殊源、指令编码、CFG、
分派表、硬件 hazard 或弱内存。独立 ISA 状态模型、真实 shader 回放和 mix GPU 测试
分别覆盖这些边界。下面保留原简化审查的 18/5 结果与历史记录。

窗口 shader 进度计数不属于下述 SMT 证明范围。加入计数后重新审查了
`program.rs`：inline 权限保护条件未改变，新原子计数只在原有缓存插入后更新，
不参与控制流；因此更新当前源码绑定并重跑原有 18 UNSAT / 5 SAT 检查。
计数的缓存命中、变体、失败和持有编译锁时读取行为由独立单元测试覆盖。

审查日期：2026-12-06。生产源码基线：`0086389b2ae6890a33691ded0230ba71561dd21a`。
初始审查只增加证明材料。其后按用户授权实施了四项 runtime 简化，并在 mix 进行 Yotei 对照；性能结论单独记录，不能由这些等价性命题推导。

## 证明范围

采用本机 Z3 5.0.0，对整数、位向量、序列和数组建立 SMT 模型。实现后的检查得到 **18 项 UNSAT，5 项预期的 SAT 反例**；每项先检查前置条件可满足，遇到 UNKNOWN 或非预期结果即失败。全部 23 份导出 SMT2 还经过独立审查和 fresh Solver 重放，结果一致。当前文件和固定基线提交 `002c861` 的源码分别绑定，避免把删除旧 match 后的证明继续当成旧源码检查。

UNSAT 的含义是在所列前置条件和模型语义下不存在反例。批次和回执队列使用任意长度序列与归纳步骤，不是固定数量提交的展开；队列类型覆盖 Graphics、Compute 和全部 256 个 ComputeQueue(u8) 值；比较运算使用完整 64 位无符号值。

**这是人工关联源码的模型级形式验证，不是 Rust 实现的端到端机器证明。** 除队列转换直接解析源码 match 分支外，其余模型与源码的对应关系经过人工审查。固定 SHA-256 绑定防止源码变化后继续沿用旧结论，但哈希本身不能证明模型正确。没有验证 Rust 编译器、标准库、分配失败、借用/别名、FFI、弱内存、GPU 缓存一致性、硬件 fence 的真实推进或调度活性；没有产生供独立证明检查器验证的证书。

## 审查的四处简化

下列位置指初始基线；实现后行号会变化。前三项和回执的完成处理已经实施；两段前缀退休循环保持原样，本轮没有为它们增加泛型容器。

### 1. Batch 只保留 buffers，派生数量和首尾地址

- 位置：`runtime/src/gpu/agc/queue/host.rs:53`，构造路径 `submitted:134`，观察点 `stalled:149`、`report:171`。
- 当前同时保存 `stubs`、`first`、`last`、`buffers`。前三项都可从同一份非空 buffers 得到，且只用于诊断。私有 Batch 只有一个构造点，之后不修改 buffers；退休只删除整个 Batch。
- 最小改法：删除前三个存储字段，诊断从 `buffers.len()/first()/last()` 读取。保留 serial、since、noticed 和非空前置条件，不增加新的运行期缓存。
- 证明：提交时 `0 < k <= len(waiting)`，`B = waiting[0..k]`，因此 `len(B)=k`、首尾地址分别等于旧字段。空状态、追加有效批次、前缀退休保持该不变量，旧/新诊断观察值相同。
- 对应查询：`batch_constructor`、`batch_empty_invariant`、`batch_append_preserves_invariant`、`batch_retirement_preserves_invariant`、`batch_observers`。
- 落地后验证：现有 host_queue 用例、诊断字符串，以及提交失败不产生空 Batch 的路径。模型假设 VecDeque/drain 遵循标准库语义；没有机器验证这些 Rust 库实现。

### 2. 删除四份重复队列转换，使用已有 From

- 公共实现：`runtime/src/backend/mod.rs:29`。
- 重复位置：`runtime/src/gpu/agc/device.rs:72`、`runtime/src/scheduler/gpu.rs:40`、`runtime/src/residency/wddm.rs:111`、`runtime/src/residency/linux.rs:78`。
- 最小改法：调用 `QueueKind::from(queue)` 或 `queue.into()`，不新增抽象层。
- 证明：脚本解析这五处实际 match 分支，证明四个副本对完整 residency::Queue 输入域都与公共实现相同。四项查询全部 UNSAT。
- 边界：不涉及 warm.assign 的 guest→hardware 分配；Driver/Keeper 不是输入枚举的成员，不能借此统一成 guest 队列。
- 落地后验证：Windows wddm 与 Linux libdrm-amdgpu 编译、现有队列测试。

### 3. 收拢 Driver 回执的完成与前缀退休逻辑

- 位置：`runtime/src/gpu/agc/device.rs:889` 的两段退休循环，以及 `:1424`、`:1442` 的立即回复/入队分支。
- 本轮抽出 `finish_driver(Result<Option<serial>>, reply)`。无 serial 或 fence 已完成就回复，否则保持原项入队；转换失败时先回复同 kind/message，再返回原错误，保持旧路径行为。
- 第二阶段可复用一个前缀退休操作，分别处理 rinses 和 driver_replies。**保留两个队列及 APR 先于 display 的回复顺序**，也保留 close/fail 的不同结果和取消顺序；不要直接换成一个全局 FIFO。仍按原顺序逐项 pop 后 send，不先 collect 再集中发送。
- 证明：可选 serial 的立即回复/入队选择等价；任意 serial 序列上的“首个未完成项”分界唯一；取出前缀并保留后缀不会改变 token 顺序。证明不需要 serial 单调假设。
- 对应查询：`finish_driver_immediate_or_queued`、`finish_driver_conversion_outcomes`、`retire_prefix_cut_is_unique`、`retire_partition_retains_order`。conversion_outcomes 覆盖发送 Ok、入队、发送 Err 并返回 Err 三类路由；Error 内容和返回对象的对应关系仍由人工源码审查确认。
- 反例：队列 `[2,1]`、completed=1 时，原循环一项不取；改成全队列 filter 会错误取出第二项。查询 `reject_filtering_past_incomplete_front` 得到 SAT。
- 边界：证明完成值已经读取后的纯决策与序列分割，没有证明 channel.send 的阻塞、断开、析构或 OS fence 行为。落地后仍需覆盖转换失败、关闭、接收端断开和并发完成。

### 4. 删除 pump 成功分支中第二次清 hold

- 位置：`runtime/src/gpu/agc/device.rs:630`；首次清除在 `runtime/src/gpu/agc/device/execution.rs:180`。
- flush 返回 Ok(true) 前已经清除同一 queue 的 hold，从此到 pump 的成功分支没有重新插入。可删除调用方的重复 remove。
- 证明：对任意初始 Map 和 key，`remove(key); remove(key)` 与一次 remove 的最终 Map 相同。`duplicate_hold_remove` 为 UNSAT。
- 必须保留 flush 内的那次清除：成功提交也可能返回 Ok(false)，这时 pump 不执行 Ok(true) 分支。`reject_removing_inner_hold_clear` 给出 held=true、due=false 的 SAT 反例。
- flush 在首次清除后仍可能由 retain_logical 返回错误；错误路径不会执行 pump 的第二次 remove，删除第二次操作也不改变该路径。不能把清除延后到 pump。

## 不应机械合并或删除的检查

1. **两处 WAIT 比较的默认策略不同。** `queue/reach.rs:90` 的 MemoryWait::met 对未知 function 返回 false，`device.rs:1605` 的诊断 eval 返回 true。0..6 上等价，function=7 有 SAT 反例。若共享比较实现，诊断调用点必须显式保留未知 function 的原策略。
2. **display slot 判定的零基址策略不同。** `agc/cmd/consts.rs:172` 拒绝 display_slots=0，`gpu/agc/device.rs:1584` 的诊断闭包没有该条件。base=0、address=24 时不同；只有在非零基址前提成立时才等价。本轮没有证明所有调用点都满足该前提。
3. **inline 常量捕获后的权限复查不能删除。** `gpu/agc/program.rs:510` 前后两次权限判断覆盖不同时间点。存在“不能证明无写入，捕获前受保护、捕获后不受保护”的状态：旧路径拒绝，删除复查会接受。查询给出 SAT 反例。布尔式可因式分解不等于可以重新排序有副作用/时序意义的内存查询。
4. display reader RAII、mailbox acknowledgement、shutdown 取消和 leading display-wait admission 各有独立生命周期职责。本轮没有建立它们的并发精化证明，不建议为缩短代码而合并。

## 对照实现

- OpenAGC `src/driver_prospero.c:1183` 在构造提交描述符后填写 num_cbs；数量与提交载体应有单一来源。
- Mesa `src/amd/vulkan/radv_queue.c:2095` 集中处理 queue→ring 映射。
- PAL `inc/core/palQueue.h:213` 的 C ABI 数组有显式 count，这是接口布局要求，不能据此要求 Rust Vec 再缓存 count。`src/core/presentScheduler.h:40` 集中携带 present 任务状态和完成条件。

以上只是结构对照，不构成跨驱动或并发等价证明。

## 重放

从 driver 仓库根目录运行：

```powershell
python -m pip install -r runtime/tests/formal/requirements.txt
python runtime/tests/formal/verify_simplifications.py --output .build/profile/20261206-yotei/formal
```

已安装匹配版本时无需安装。最新输出位于 `.build/profile/20261206-yotei/formal/`，包括 `result.json`、每项独立的 `.smt2` 和 SAT 项的 `.model.txt`；旧 `.build/formal-review-20261206/` 是初审 17/5 结果。源码绑定变化会使脚本先失败，需要重新审查模型关系，不能直接更新哈希绕过检查。

`.smt2` 文件也可交给支持相应 SMT-LIB 理论的 Z3 单独求解。修改驱动后需要重新建立源码对应关系；本轮结果不能直接作为未来改动的等价性证明。

建议实施顺序：队列转换、重复 hold 清除、Batch 派生字段，最后分阶段收拢回执处理。每阶段都保留独立改动与对应运行验证。

## 2026-12-06：独立的映射失效模型

`verify_mapping_invalidation.py` 和 `mapping-source-bindings.json` 只关联本次镜像失效路径，不修改或扩展上文 `verify_simplifications.py` 的 27 项结论。模型与 Rust 源码的对应由人工审查和结构检查建立；文件哈希只是固定被审查的文本，不能把 SMT 结果称作 Rust、WDDM 或 GPU 的端到端证明。

```powershell
python runtime/tests/formal/verify_mapping_invalidation.py --output .build/gtav-render-20261206/formal-mapping
```

每项先检查前提为 SAT，再检查安全命题的否定为 UNSAT，或错误变体的反例为 SAT；导出 `.smt2` 后用全新的 solver 读取并重放。Z3 5.0.0 初次运行得到 **5 项 UNSAT、8 项预期 SAT**，全部 fresh replay 一致；源文件在运行前后均校验哈希。绑定中的 `review_status` 单独记录人工审查状态，不因 solver 返回 UNSAT 自动变为已验证实现。

- **覆盖与实际范围：** 16-bit 集合表示 16 个精确字节位置，分别建模原始失效字节、copy group、逻辑/物理实际 run 和 guest 仍可能读取的字节。group 和两个候选 run 都限制为页对齐连续区间，候选 run 必须与 group 相交；失效字节集合可以不连续。只有 group 被精确失效集合覆盖、两个实际 run 均包含在 group 内时，恢复实际 run 不会改变仍可能读取的未失效字节。删除实际 run containment 的变体有 SAT 反例；把单个失效字节向外圆整成整页的变体也有 SAT 反例。后一个示例用 4-byte 抽象页，**硬件镜像页仍是 4096 bytes**；这只是有界反例，不是对所有硬件页和地址的自动穷举。
- **Driver 使用：** 独立建模直接 allocation uses 与两个可升级 Weak TargetSet 的 Driver uses，以及完整 64-bit serial/completed 比较。已知 fence 读数可靠是前提，未知读数按忙处理。任一路尚可能访问时都不能接受失效；分别删除 shared guard 或 direct guard 均有 SAT 反例。没有证明任意长度 Weak 列表的 Rust 迭代、fence 的硬件语义或计数器绕回。
- **旧 allocation 生存：** 用非负直接 GPU/TargetSet 引用计数和 paging 保活引用建模移除 registry owner 后的生存条件。只有 GPU 引用和 paging 保活都退出后才能释放；漏 paging 保活、漏 GPU 引用保活各有 SAT 反例。Rc/Weak 正确执行标准引用语义、GPU submission 确实持有这些引用是人工关联前提，不由 Z3 证明。
- **预检查与 Busy：** 三个抽象 group 的完整预检查发生在 registry 和 report marks 修改之前，Busy 保持两个 16-slot 状态集合不变。旧的先清 marks 再检查、以及检查一组就先修改一组的变体均产生 SAT 反例。第 5 项 UNSAT 检查以每项 `valid_i => applying_i` 为前提，只证明这些蕴含的有限 AND 闭包；它没有推导 fence 单调性、设备单写者、没有插入新 Driver use 或 GPU 调度的任何时序性质，不能据此声称预检查的 Rust 实现永不重新变成 Busy。

实际 WDDM 映射、paging 提交和完成、弱内存、GPU 调度、哈希表竞争、OOM/设备丢失及部分失败回滚不在这些模型中，仍由源码审查和真实 native GPU 回归覆盖。修改绑定源文件后必须重新检查模型对应关系；禁止只更新哈希来绕过校验。

独立 gpt-6.1-sol extra-high 审查确认这 13 个查询的 fresh replay 一致、前提和所选分支可达，未发现上述限定模型范围内的阻断；这不是场景进入、队列进展或全程序正确性的证明。`result.json` 另记录模型、绑定及各导出查询的 SHA-256，便于核对本次实际运行的证明清单。


## Bounded ImportPages layout model

`verify_import_planner_layout.py` is a manually source-related model for the
AoS-to-SoA planner representation change. The frozen baseline and candidate in
`import-planner-source-bindings.json` were manually reviewed before the run.
The script fails closed before starting a solver unless both exact hashes and
reviewed layout fragments are supplied and the manual correspondence review is
marked complete. Changing hashes alone does not establish source correspondence.

The observer relation is assumed at every active index: old[i] equals the pair
(ids[i], policies[i]), and old length equals both new vector lengths. Both fields
are private in the implementation; checking constructor/mutation ownership is a
source-review responsibility. The bounded domain is 0-8 pages, four PA identities
0-3, all four named ImportCache policies, and backing IDs 1-3 for present physical
keys. The model retains (PA, policy) as the physical key. Offsets use unsigned
64-bit bit-vectors, are page-aligned, and cannot overflow during an 8-page run;
PAGE_BYTES is fixed to 16384. This is not a proof for arbitrary list lengths,
PA/backing domains, invalid slice inputs, or overflowing offsets.

The 21 equivalence queries cover ids slices, uses_gl2, the held backing
set and missing distinct-pair byte count, New and Reuse for each possible first
index 0-7, and constructor policy assignment. The constructor lemma covers up to
three clipped byte intervals, uses complete-page containment independently of
the old ceil/floor expression, and preserves input-order last-wins semantics.
Observer lemmas assume the pointwise representation relation; the constructor
lemma supports its policy component but does not prove that Rust establishes or
preserves the complete relation. HashSet/HashMap equality and lookup are modeled
as mathematical sets/maps, not their internal hash/bucket algorithms.

Six expected-SAT mutants demonstrate failures from ignoring policy in missing
page deduplication, admitting a repeated PA in a New run, using the first page's
policy for subsequent Reuse lookups, ignoring contiguous offsets, taking the
first overlapping policy, or expanding a nonempty partial-page policy outward.
The mutant premises select small witnesses; they do not replace the bounded
universal equivalence queries. SAT witnesses are written to *.model.json.

After binding and review, run from the driver root:

```powershell
python runtime/tests/formal/verify_import_planner_layout.py --out .build/import-cache-20261206/formal
```

Every check first requires SAT premises. Both the premise and violation queries
are exported as standalone SMT2 and replayed in separate fresh Z3 Solver objects;
unknown, timeout, or a wrong expected status fails the run. This is same-engine
replay, not independent prover validation. result.json records query/premise,
model, binding and source hashes and the actual domain. Source/model/binding
bytes are checked again at the end. No result count should be reported as passed
until that artifact exists for the frozen implementations.

The 2026-12-06 `formal-02/result.json` run under
`.build/import-cache-20261206/` completed 21 UNSAT equivalence checks and six
expected SAT mutants with Z3 5.0.0. All 27 premises were SAT, both in their
original solvers and fresh replays; all 54 exported premise/query SMT2 files
replayed consistently and their recorded hashes were checked. The model hash is
`52c25cefa5c45afc7869d9d5f6086467bbd07e137a30fb10377873a862f536c4`;
the binding hash is
`3736845e4d6cfe783924904c22812dce30da06d20fab5a2d422e58028d50a838`.
The candidate remains `fd757b36c695b8be95ec28c4b2d1308d85ebe80a47d819f8548ddd68b36a25a5`.

The earlier `formal-01` run is explicitly incomplete: its fourth check returned
unknown in both the query and fresh solver with the 30000-ms setting, after three
UNSAT checks. Its original model/binding and failure.json are retained; this was
neither a successful proof nor a SAT correctness counterexample. The normal new
missing-set model was then changed from index-first-occurrence counting to
membership comprehension over the same 16 (PA, policy) keys. The old model still
uses sequential Store updates. This avoids a cardinality-bijection search and
more directly matches both Rust implementations' HashSet.insert(pair). The
domain, premises, held/run models and six mutants were unchanged, and the source
and binding were not rebound. The mathematical map domain does not additionally
assume that one backing ID has only one policy; the equivalence result includes
all maps within the stated bounds, rather than claiming lifecycle reachability.

These models do not prove Rust/compiler or allocator behavior, OOM/panic
correspondence, Vec allocation reuse, FFI/OS import semantics, weak memory,
concurrent mapping changes, GPU/fence correctness, CPU cache misses, or game
performance. The CPU benchmark and semantic/native tests remain separate
validation. This script never opens a GPU device or runs a game.

## Bounded partial PRT mirror model

`verify_partial_prt.py` and `partial-prt-source-bindings.json` are a new,
manually source-related model for partial mirror invalidation. They do not
rebind or extend the older 13 mapping-invalidation checks above. Those older
artifacts describe their frozen historical implementation and are intentionally
stale for the new partial implementation. The early partial-model artifacts in
`formal-partial-abstract-01` through `-05` have no production-source association.

The current formal binding pins 15 reviewed source files and records the correspondence
and its assumptions. Normal execution checks every source hash and the reviewed
structural fragments before solving and again at completion. Hashes detect
text changes; they do not establish that Rust refines the model. `--abstract-only`
deliberately skips source validation and cannot establish source correspondence.

```powershell
python runtime/tests/formal/verify_partial_prt.py --out .build/gtav-render-20261206/formal-partial-bound
```

The finite transition domain is four abstract four-byte pages, eight two-byte
texels with an arbitrary bijective source-to-host permutation, three backings,
owners and preflight groups, two weak target sets, and three pending Worker
submissions. It checks exact invalidation permission and retile closure;
Live/Dirty/Cut updates; dirty/live-only conversions; fragment offsets and mapped
byte conservation; full-owner source-import protection and owner rollback;
unique physical allocation charging; GPU references plus paging retirement;
direct/Weak Driver guards; all-selected-group preflight before mutation;
release/change acknowledgement; equal-owner transfer; new-PA rebind; Worker
FIFO preservation on Busy with polling; and retired-copy registry cleanup.
Mathematical sets do not verify the Rust Vec/BTreeMap algorithms or their
allocation, overflow, panic and error behavior.

Additional lemmas use actual 64-bit byte addresses. For block sizes 256, 4096 and
65536 and page bits 12 through 16, matching in-block offset high bits preserve
the normalized absolute page only when the common placement is aligned to
`min(block,page)` and neither final address wraps. Separate algebra checks the
common placement `origin + mipOffset + blockIndex*block + slice*stride` under
that origin alignment and block-aligned mip offsets/stride. The tiled
constructor's tail/untailed alignment induction, common mip/tail/pitch/block
placement and valid equation outputs are manually inspected source premises,
not compiler-proved facts. Equal high equation masks and XOR bits imply equal
offset high bits for the same coordinate vector; 16 output masks suffice only
under the predicate's block-size cap. Linear layouts have identical normalized
addresses under shared placement/BPE and require no origin page alignment.

`live_closed` permits unaligned boundaries only at the original extent edges.
The corresponding 64-bit lemma explicitly assumes that every addressed source
and normalized-host texel byte lies inside that same original extent. This is
a valid-TextureCopy/layout obligation, including mip-tail views; page equality
alone cannot justify an arbitrary subpage extent boundary. Host normalization
removes the fixed mirror-window offset, which is divisible by all tested page
sizes. Complete-element CLIP arithmetic covers unsigned 64-bit addresses and
sizes 1/2/4/8/16. The model's gate-before-load/store event sequence is manually
associated with the frozen assembly; it does not verify the shader compiler.

The generation variable represents acknowledgement of a committed change,
**not** `SparseMappings.generation`: the code may save a newer input snapshot
generation while retaining old applied state and `deferred=true`. Likewise,
the FIFO theorem concerns `Worker::submissions`; it makes no FIFO claim about
`HostDevice::releases`, which uses `swap_remove`. All-group preflight is per
`FrameBoundary::forget` call, not an atomic transaction across every sparse
snapshot range. Fence observations, no intervening new Driver submission,
standard reference ownership, native page-table operations and quarantine
behavior remain explicit assumptions. A polling witness permits zero hardware
progress; no scheduling fairness or GPU/game liveness follows.

The strict-idle fallback separately models transitive page-coowner selection.
If page/whole invalidation cannot use the fast path, every selected owner must
be idle on all queues before restoring its complete group. All selected owners
are checked before any map, registry or mark changes. The finite worklist
closure and Busy/no-mutation checks do not prove the Rust graph traversal or
that waiting owners eventually retire. Mutants omitting transitive coowners or
checking only the first owner's idleness both have SAT counterexamples.

The 2026-12-06 `formal-partial-bound-02/result.json` run completed **64 UNSAT and
26 expected SAT** queries with Z3 5.0.0.0. SAT cases comprise 21 incorrect-policy
mutants, four accepted-branch reachability witnesses and one witness that a
poll call need not advance hardware. All 90 premise queries were SAT and all
180 exported premise/query SMT2 files replayed consistently in fresh solvers;
an additional Python-process replay checks their recorded SHA-256 hashes.
Each result records the solver/Python version, model/binding/source identity,
premise/query hashes and SAT witness. Unknown, timeout or a mismatched status
fails the run. This is same-engine replay, not independent prover validation.

The preceding bound-01 run completed its 62/23 solver queries against its pinned
source, then a subsequent current-source check detected the intended new
strict-idle Frame edit. That historical run is not the current implementation
binding. The change was manually reviewed, the fallback obligations were added,
and bound-02 uses the newly frozen Frame bytes; hashes were not blindly updated.

The models do not establish native WDDM mapping safety, actual PFN identity,
cache coherence, weak-memory ordering, OOM or partial native-failure recovery,
unbounded Rust correctness, performance, or entry into a 3D scene. Source
review, decoded-ISA tests and isolated native regressions remain separate
evidence. No GPU device is opened by this script.

## Source-line-ending and baseline reproducibility

The ImportPages tuple baseline is now the version-controlled fixture
`fixtures/imports_aos.rs`, copied byte-for-byte from the previously ignored
`.build` baseline. Its 8105 original CRLF bytes retain raw SHA-256
`c1cee05dbddb6b4a174e9ec69d969c210ec96c071adb9b0bc90a4dfebe7fff88`.
Replacing only CRLF pairs with LF produces
`c02aeb1cebcb3e01644dbd725b219bd71ad1672cee04f906a5433866d49fddfa`,
the same content as the reviewed HEAD tuple source. The original constructor,
representation and observer/run correspondence is unchanged. No ignored build
output is needed to run the planner model from a fresh checkout.

Both current models require source hash mode `crlf-to-lf-v1`. Only the bytes
used for **production/fixture source association** replace each `0d 0a` pair
with `0a` before SHA-256. They do not strip whitespace, remove BOMs, normalize
lone CR, parse source, or ignore any other byte. Binding manifests retain the
raw SHA-256 at manual review; every new result also records the current observed
raw and canonical source hashes. A checkout may legitimately have another raw
source hash only when this precisely defined canonical hash still matches.
This is a reviewed source-text association rule, not a general language or Rust
semantic-equivalence proof.

Model programs, binding manifests, exported SMT2 and all proof artifacts still
use **raw byte hashes**. Targeted `.gitattributes` entries keep the two model
programs/manifests and this README at LF in checkouts. The frozen baseline has
`-text` so Git preserves its original CRLF bytes. No production file was
rewritten or renormalized. Existing historical result hashes remain unchanged.

Actual validator regression checks accepted LF, CRLF and mixed source copies,
and rejected token, space, lone-CR and BOM changes. Raw artifact hash checks
continued to distinguish LF from CRLF. A small isolated Git repository was
committed and freshly cloned with `core.autocrlf=false` and `true`; both actual
validators passed, the raw model/manifest bytes matched, and the frozen fixture
kept its original raw bytes. Its report and the 13 validator checks are under
`.build/gtav-render-20261206/formal-reproducibility/`.

The fresh planner run `.build/import-cache-20261206/formal-repro-03/` completed
21 UNSAT and six expected SAT checks. The fresh partial run
`.build/gtav-render-20261206/formal-partial-bound-repro-03/` completed 64 UNSAT
and 26 expected SAT checks. All 117 premise checks were SAT, and all 234 raw
SMT2 files had matching hashes and statuses in separate-process fresh replays.
The transition formulas, finite domains, manual source relation and proof
limitations above were not expanded by this reproducibility change.

## CPU retirement-epoch retry branch

The subsequent frozen implementation extracts the existing `prepare` retirement
filter into private `refresh_retirements`. `prepare` reuses its returned epoch;
`bind_sparse_runs` invokes it before `outside_retiring` when any retirement
exists. This preserves the empty-retirement path without an eager memory
callback. `None` (unfinished release) and `Some(current_epoch)` stay excluded;
only a completed `Some(other_epoch)` record expires. Epochs are equality tokens,
not numerically ordered counters in the model.

The new finite branch uses three possibly overlapping retirement records, four
abstract pages and epochs 0..3. Six UNSAT checks cover the retention policy,
missing-memory-callback error conservation, empty-list callback avoidance,
same-epoch exclusion, direct fresh-epoch retry before any `prepare` or sparse
snapshot change, and an overlapping unfinished release that must still block
imports. The omit-refresh SAT mutant unrolls three identical CPU states: lost
pages block synchronization/admission, which prevents reaching the only old
refresh in `prepare`. A second mutant wrongly expires an unfinished release.
A further SAT witness preserves deferral when the actual import callback is
not ready, even after a valid epoch refresh. No epoch change alone proves that
CPU mappings, physical pages or GPU work are ready.

The manual association now includes `residency/sparse.rs` and the reviewed new
`residency/mod.rs`, retaining both source-only canonical and raw review hashes.
The existing 64/26 artifacts remain historical for the pre-epoch implementation;
they were not counted as covering this branch. The new
`formal-partial-epoch-bound-07/result.json` run has **70 UNSAT and 29 expected
SAT**, with all 99 premise queries SAT and 198 raw SMT2 files hash-checked and
replayed in separate fresh solvers. The original 90 queries are unchanged.

The parent's real WDDM A/B evidence is recorded separately in the binding: the
old implementation printed the target `bound=[]` versus the expected middle
range before watchdog exit93; exit93 itself is not the target failure evidence.
The final candidate reportedly passed direct epoch2 rebind, repeated same-epoch
zero reads, fresh-section GPU data, both neighbors and a clean second retry,
plus four existing sparse-retry regressions. These results isolate the CPU
exclusion bug. They do not fully attribute every failure in GTA fixed06 or prove
game progress, absence of other deadlocks, or entry into a 3D scene. This agent
did not run GPU tests or the game.
