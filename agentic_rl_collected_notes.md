# Agentic RL 资料凝练记录

本文件记录本次收集到的 Agentic RL rollout / gateway / trajectory reconstruction 相关知识，聚焦已观察到的公开仓库、论文、PR、issue 与架构信息。

## 本地资料

工作区：`C:\Users\29385\OneDrive\Desktop\AgenticRL`

本地 PDF：

- `10448_Verl_Tool_Towards_Holist.pdf`
- `2605.24220v1.pdf`

本次克隆的仓库：

- `repos/uni-agent`：https://github.com/verl-project/uni-agent，已拉取 PR #25 到本地分支 `pr-25`
- `repos/ProRL-Agent-Server`：https://github.com/NVIDIA-NeMo/ProRL-Agent-Server，对应 Polar 论文公开代码
- `repos/MiniMax-M2.5`：https://github.com/MiniMax-AI/MiniMax-M2.5，用于对照 MiniMax 公开的 Forge / RL Scaling 信息

## 核心问题

本次资料共同指向一个系统问题：如何在不改写现有 coding agent / agent harness 的前提下，通过 LLM API 边界采集多轮模型请求，并把一个 session 内多次 request 重建为 token-faithful RL trajectories。

关键约束：

- 现有 coding agent 可能是黑盒，例如 Codex CLI、Claude Code、Qwen Code、Pi、OpenCode。
- agent 内部可能有 planning、tool loop、context compaction、sub-agent、retry、best-of-N 等逻辑。
- RL trainer 需要 token 级训练样本，而不是外层文本日志。
- 训练样本需要保留 behavior policy 实际采样出的 token ids 与 logprobs。
- decode 成文本再 re-tokenize 可能产生 tokenization drift。
- 一个 agent session 往往包含多次 LLM API call，这些 request 之间存在前缀、分叉、压缩、重试等关系。

## uni-agent

链接：https://github.com/verl-project/uni-agent

Uni-Agent 是一个用于构建、运行、训练 general agents 的统一框架，围绕 `model`、`tool`、`env` 三层组织。其目标是复用同一 interaction stack 支持大规模 agent inference、verification 与 RL training。

与本次主题相关的是：uni-agent 正在引入 trainer-side agent framework 和 gateway runtime，让外部 agent 通过统一 gateway 与模型交互，并把交互转换成 trainer 可消费的轨迹。

## uni-agent PR #25

链接：https://github.com/verl-project/uni-agent/pull/25

标题：`init commit for external agent framework+gateway`

PR #25 在 uni-agent trainer 侧加入 agent framework 和 gateway runtime，使 OpenAI-compatible agent loop 可以接入 RL rollout，并将多轮 agent session 产生的 token-level trajectory 写入 verl TransferQueue。

新增模块：

- `uni_agent.trainer.framework`：`AgentFramework`、`OpenAICompatibleAgentFramework`、`AgentFrameworkRolloutAdapter`、`build_agent_framework`
- `uni_agent.trainer.gateway`：`_GatewayActor`、`GatewayManager`、`GatewayServingRuntime`、`GatewaySessionState`、`TrajectoryBuffer`

关键文件：

- `uni_agent/trainer/framework/entry.py`
- `uni_agent/trainer/framework/framework.py`
- `uni_agent/trainer/framework/multi_modal_postprocess.py`
- `uni_agent/trainer/gateway/gateway.py`
- `uni_agent/trainer/gateway/manager.py`
- `uni_agent/trainer/gateway/runtime.py`
- `uni_agent/trainer/gateway/types.py`

抽象数据流：

```text
verl trainer
  -> AgentFrameworkRolloutAdapter.generate_sequences()
  -> OpenAICompatibleAgentFramework.generate_sequences()
  -> 为每个 sample 创建一个或多个 session
  -> GatewayServingRuntime.create_session()
  -> agent_runner 调用 session base_url
  -> GatewayActor 接收 /v1/chat/completions
  -> normalize request / tokenize / backend.generate
  -> 记录 TrajectoryBuffer
  -> finalize_session()
  -> reward scoring
  -> 写入 TransferQueue
```

PR #25 当前 Gateway 状态模型：

- `GatewaySessionState` 维护 `request_tools`、`message_history`、`image_data`、`video_data`、`active_trajectory`、`trajectories`、`reward_info`、`request_lock`、`generation_lock`。
- `TrajectoryBuffer` 维护 `prompt_ids`、`response_ids`、`response_mask`、`response_logprobs`。
- 首次请求 full encode 并创建 `TrajectoryBuffer(prompt_ids)`。
- 如果 incoming messages 与当前 `message_history` prefix match，则复制当前 `active_trajectory`，只 encode 增量 messages，并以 `response_mask=0` 追加。
- 如果 prefix mismatch，则把当前 active trajectory materialize 到 `trajectories`，再对新请求 full encode，并替换 `active_trajectory`。
- 后端生成返回后，把 sampled response ids 追加到 `response_ids`，对应 mask 标为 1。
- 同 session 内 generate 由 `generation_lock` 串行保护。

当前模型的性质：一个 session 只有一个当前活跃分支；历史分支一旦 materialize，就不能继续 attach；prefix mismatch 会导致新请求 full encode；同 session 内模型调用被串行化。

## uni-agent issue #51

链接：https://github.com/verl-project/uni-agent/issues/51

标题：`[RFC] Prefix Trie for Multi-trajectories Storage for AgentGateway`

issue #51 讨论的是 PR #25 当前 Gateway 的 session state 表达问题。它指出线性 `message_history + active_trajectory` 有三类限制：

- 单活跃分支：sub-agent 切换、resample 路径选择、回到旧分支继续生成时，新请求无法挂回历史分支。
- 共享前缀重复编码：多条轨迹共享的 message/token prefix 在 branch switch 时会重复 materialize 和 retokenize。
- 同 session 不能并发推理：单一共享状态需要 `generation_lock`，LLM calls 被串行化。

issue #51 提出的方案是每个 session 内维护一棵 prefix trie：每条 message sequence 对应 root 到某个 node 的路径，assistant node 可以挂 `BranchCheckpoint`。新请求通过 longest-prefix match 找到已有分支，从最近 checkpoint clone request-local state，推理完成后 commit 到新的 assistant leaf。

单次 generation 生命周期：

```text
prepare -> tokenize -> commit
```

主要结构：`MessageKey`、`BranchCheckpoint`、`BranchHandle`、`PrepareResult`、`TrieNode`、`PrefixTrie`。

prefix trie 能表达的分叉：顺序延伸、system prompt 分裂、context condensation、best-of-N / output-keyed split、idempotent retry、warm-start。

## Polar 论文与仓库

PDF：`2605.24220v1.pdf`

标题：`Polar: Agentic RL on Any Harness at Scale`

公开代码：https://github.com/NVIDIA-NeMo/ProRL-Agent-Server

Polar 的核心问题是：能否在不打开 agent 黑盒的情况下，用 RL 训练 agents。它的核心观点是：agent harness 内部实现可以完全不同，但 LLM-based agent 都必须调用模型，因此 model API boundary 是最小公共接口。通过代理模型 API，可以在不修改 harness 的情况下捕获训练所需信息。

Polar 捕获的信息包括 request messages、response messages、prompt token IDs、sampled response token IDs、finish reason、response log probabilities、metadata。

Polar 架构：

- Rollout Server：接受 task request，扩展成多个 session，调度 gateway nodes，保存任务状态与结果，接收 gateway callbacks。
- Gateway Node：runtime prewarming、harness execution、proxy model requests、trajectory reconstruction、evaluation、resource teardown。
- Model API Proxy：检测 provider API，normalize request，capture token-level data，再把 response 转回 harness 期望的 provider shape。

Polar 支持 Anthropic Messages、OpenAI Chat Completions、OpenAI Responses、Google generateContent 等 provider shape。

Polar trajectory builders：

- `per_request`：每个 completion 形成一个 trace，保守但会把一个 session 切成很多短样本。
- `prefix_merging`：对 append-only chains 做合并；sampled assistant tokens 使用 inference 返回的 raw response ids；interstitial tokens 使用下一次 prompt 中的 canonical tokenization；sampled response token 的 `loss_mask=1`，tool result / template glue / 中间 user-tool 内容等非采样 token 的 `loss_mask=0`。

Polar 实验中，Qwen3.5-4B 在 SWE-Bench Verified 上通过不同 harness 训练后提升：Codex 3.8% -> 26.4%，Claude Code 29.8% -> 34.6%，Qwen Code 34.6% -> 35.2%，Pi 34.2% -> 40.4%。

Polar 代码关键文件：

- `src/polar/gateway/server.py`：FastAPI gateway proxy server，provider detection / transform
- `src/polar/gateway/storage.py`：session 内 completion records 存储，可加载为 `CompletionSession`
- `src/polar/gateway/node.py`：gateway node lifecycle，INIT / READY / RUNNING / POSTRUN stage
- `src/polar/rollout/server.py`：rollout orchestration server
- `src/polar/trajectory/builder/prefix_merging.py`：prefix merging trajectory builder
- `src/polar/agent/harnesses/codex.py`：Codex CLI harness

Codex harness 通过 `codex exec` 运行 Codex CLI，设置 `model_provider="harness_proxy"`，将 `model_providers.harness_proxy.base_url` 指向 gateway，并使用 `wire_api="responses"`。

## VERL-TOOL 论文

PDF：`10448_Verl_Tool_Towards_Holist.pdf`

标题：`VERL-TOOL: Towards Holistic Agentic Reinforcement Learning with Tool Use`

论文讨论 Agentic Reinforcement Learning with Tool use。它指出 RLVR 在 single-turn verifiable rewards 上有效，但 ARLT 需要 multi-turn tool interactions；现有系统常常是 task-specific codebases，存在碎片化、同步执行瓶颈、扩展弱等问题。

VERL-TOOL 的贡献：与 VeRL upstream alignment、统一 tool management、标准化 tool API、支持 text/image/video/structured modality、asynchronous rollout execution、覆盖 6 类 ARLT domains。

支持工具类型：FAISS search、Python executor、web search、bash terminal、SQL executor、image processing。

实验任务：VT-Math、VT-Search、VT-SQL、VT-VisualReasoner、VT-DeepSearch、VT-SWE。

与 Polar / uni-agent gateway 的区别：VERL-TOOL 更偏 framework-owned tool-use rollout；Polar 更强调 black-box harness 和 model API proxy；uni-agent PR #25 是在 verl/uni-agent trainer 内部加入 OpenAI-compatible gateway 和 framework adapter。

## MiniMax Forge / M2.5

公开资料：

- https://www.minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm
- https://github.com/MiniMax-AI/MiniMax-M2.5

M2.5 README 中称 M2.5 经过 hundreds of thousands of complex real-world environments 的 RL 训练，重点能力包括 coding、agentic tool use、search、office work。README 中明确提到 Forge 是 MiniMax 内部 agent-native RL framework。

Forge 公开描述中的架构：

- Agent Side：white-box / black-box agents，agent 作为 trajectory producer。
- Middleware Abstraction Layer：Gateway Server、Data Pool。
- Training and Inference Side：Rollout Engine、Train Engine。

Forge 关键概念：middleware decoupling、arbitrary agent scaffolds、black-box agent RL、gateway server、distributed data pool、asynchronous scheduling、sample off-policyness 控制、prefix redundancy、prefix tree merging、process reward、task completion time reward、reward-to-go。

Forge 与本次主题的关系：它同样把 gateway 作为 agent 与 LLM 之间的标准通信边界，同样把 black-box agent 的请求路由到 RL service gateway，同样关注 context management、history rewriting、complex internal agent loop，并把 prefix/tree merging 作为 agent RL 系统效率优化核心。

## 概念对照

| 概念 | 含义 |
|---|---|
| black-box harness | 不改 agent 内部，只从外部运行和观测 agent |
| model API proxy | 位于 agent 与 inference server 之间的 API 代理 |
| OpenAI-compatible gateway | 暴露 OpenAI 风格接口，内部转发到本地/训练推理后端 |
| session | 一次 agent task/run 的逻辑容器，包含多次模型请求 |
| completion record | 单次模型 request/response 的记录 |
| trajectory | trainer 可消费的训练轨迹 |
| prompt_ids | prompt 的 token ids |
| response_ids | response 的 token ids |
| response_logprobs | sampled tokens 的 log probabilities |
| loss_mask | 哪些 response tokens 参与训练损失 |
| per_request | 每个 completion 单独作为训练 trace |
| prefix_merging | 把 append-only 多轮 completion 合成更长 trace |
| prefix trie | 在 session 内以树结构存储多分支 message/token 状态 |
| BranchCheckpoint | 某个 prefix 上可复用的 token 状态 checkpoint |
| best-of-N | 同一输入下多个 assistant 输出分支 |
| context compaction | agent 压缩/重写上下文造成的分支变化 |
| generation_lock | 用于保护单一 active trajectory 的串行生成锁 |

## 高密度结论

- Agentic RL 的难点不只在 RL algorithm，还在 rollout 数据如何从复杂 agent harness 中被正确采集。
- 对 coding agent 来说，harness 内部逻辑很复杂，直接改写成 RL environment 成本高且容易改变行为。
- LLM API boundary 是最稳定、最低侵入的采集点。
- 只记录文本日志不够，RL 训练需要 token ids、logprobs、loss mask、reward、metadata。
- token-faithful reconstruction 的关键是保留 sampled response token ids，不对生成文本重新 tokenize。
- 一个 session 内多次 request 之间的关系决定了轨迹重建质量。
- 线性 `message_history + active_trajectory` 能支持简单多轮接续，但不能表达多分支、回退、best-of-N、并发 sibling generation。
- `prefix_merging` 是 post-hoc trajectory reconstruction 技术。
- `prefix trie` 是 online session state storage 技术。
- 两者都围绕共享 prefix、token fidelity、多轮 agent trajectory 展开，但所在层次不同。
- Polar 的系统边界更外部化：rollout server + gateway node + runtime + harness。
- uni-agent PR #25 的系统边界更 trainer 内部化：framework adapter + gateway actor + TransferQueue。
- MiniMax Forge 的公开描述显示工业级系统也在采用 gateway/middleware、asynchronous scheduling、tree merging 等相似思路。
