> **写在前面** 最近开始系统学习 DeepSeek 开源的 **DeepSeek Harness（简称 DSH）**，打算通过一个系列博客记录从概念理解、架构拆解到核心源码剖析的完整过程。
>
> 作为系列第一篇，本文主要回答三个问题：
>
> 1. 为什么只有 LLM 还不够，Agent 到底为什么需要 Harness？
> 2. 一个生产级的 Agent Harness 通常包含哪些核心模块？
> 3. DeepSeek Harness 在架构设计上有何独特之处，为什么选择“一切皆插件”的理念？
>

# 一、从一个问题开始：为什么LLM还不够？
假设现在有这样一个需求，让AI分析一个GitHub项目，阅读核心源码，梳理模块之间的依赖关系，修改其中存在问题的代码，运行测试，根据测试结果继续修复，最终生成一份技术分析报告。



如果使用传统的LLM API，常用流程是：**用户输入 → 构造 Prompt → 调用 LLM API → 获取模型响应 → 返回文本**。这套流程非常适合问答或者文本生成。但面对上述工程任务时，很快就会遇到一连串棘手的问题：

+ 模型如何读取本地的 GitHub 项目源码？
+ 模型如何真正执行测试命令，并判断上一次代码修改是否成功？
+ 当任务跨越几十轮交互甚至多个会话时，如何记住已经做完的工作？

这些问题并不是单纯提升模型参数规模（让模型更聪明）或优化 Prompt 就能解决的。



LLM本质上提供的是推理和生成能力。即使模型能够生成结构化Tool Call，也不代表它自己拥有执行工具、保存状态、管理权限和验证结果的基础设施。 因此，**我们必须在模型之外构建一套可靠的工程系统——这正是 Agent Harness 要解决的问题**。

# 二、什么是Agent Harness？
LangChain在2026年3月发布的文章《<!-- 这是一个链接，标题为：The Anatomy of an Agent Harness -->
[The Anatomy of an Agent Harness](https://www.langchain.com/blog/the-anatomy-of-an-agent-harness)》中给出了一个非常直观的定义：

> **<u>Agent = Model + Harness</u>**
>

<!-- 这是一张图片，ocr 内容为：AGENT HARNESS CONTEXT INJECTION PROMPTS,MEMORY,SKILLS,CONVERSATION CONTROL ACTION CALLS BASH,TOOLS,MCPS COMPACTION,ORCHESTRATION, MODEL RALPH LOOPS REASONSDECIDES RESULTS BACK TO CONTEXT WRITES READS OBSERVE&VERIFY BROWSER SCREENSHOTS,TEST PERSIST RESULTS, LOGS FILESYSTEM,GIT,PROGRESS FILES -->
![Agent Harness 的组成概览](https://cdn.nlark.com/yuque/0/2026/png/40921502/1796206444866-b11f1eb0-b761-448a-8d09-729f02b91936.png)

这里的Harness指模型之外的代码、配置和执行逻辑。它为模型提供状态管理、工具执行、反馈循环以及可执行的约束，使模型从一个能够生成响应的推理引擎，转变为能够完成实际任务的Agent。 常见的 Harness 职责包括：

+ System Prompt 组装与注入
+ Tools、Skills 与 MCP 协议集成
+ Filesystem、Sandbox 与 Browser 等运行环境
+ Subagent 协作与模型路由
+ Context Compaction（上下文压缩）与任务续跑
+ Hooks 与 Middleware 拦截机制

Model 与 Harness 的职责边界，可以通过下面这张表来区分：

| 能力 | Model | Harness |
| --- | --- | --- |
| 理解用户意图 | 推理与判断 | 提供输入上下文 |
| 任务规划 | 生成计划 | 管理计划和执行进度 |
| 工具调用 | 生成Tool Call | 注册、校验、执行工具 |
| 记忆管理 | 利用当前上下文 | 持久化、检索和压缩 |
| 文件操作 | 决定操作策略 | 提供文件系统和执行环境 |
| 安全控制 | 遵循指令 | 权限、审批、沙箱 |
| 错误处理 | 根据反馈重新推理 | 捕获错误、重试、恢复 |
| 结果验证 | 判断和分析结果 | 测试、校验、记录证据 |


简而言之，模型可以“提议”执行某个操作，但**是否允许执行、在哪里执行、如何执行、执行失败后怎么办**，都应该由 Harness 负责。因此，**<u>Harness 并不是为了让模型更聪明，而是为了让模型的能力能够安全、可靠地作用于外部世界</u>**。  

# 三、为什么Agent需要Harness？
我们可以把 Agent 离不开 Harness 的原因归纳为六个方面。

## 3.1 模型没有完整的外部执行环境
LLM能够生成代码、Shell命令和工具调用请求，但它本身并不拥有本地文件系统、进程管理器和数据库连接。例如，用户要求：“读取项目中的package.json，检查依赖版本，然后安装缺失的依赖。”， 模型可以生成cat package.json等命令，**<u>但是真正执行这些命令，需要宿主程序提供执行能力</u>**。



在一次完整的工具调用中，模型只负责生成结构化的 Tool Call 请求；而接收请求、解析工具名称与参数、校验合法性、调用真实工具并将结果回传给模型，这一整套链路都由 Harness 完成。**Tool Calling 只是模型提出的调用意图，Harness 才是真正负责履约的系统。**

## 3.2 Agent需要持续的任务状态
普通LLM API调用通常是请求与响应模式。复杂Agent任务则可能跨越几十次模型请求，甚至跨越多个运行会话。如果没有状态管理，Agent可能不知道自己完成了什么、当前正在处理什么，以及接下来应该做什么。 因此，Harness 需要系统性地管理多种状态概念：  

+ **Session**：一次任务的完整会话及其历史记录
+ **Turn**：一次完整的用户交互回合
+ **Step**：单次模型请求及其触发的工具执行过程
+ **State**：当前任务的工作状态
+ **Checkpoint**：用于中断保存与断点恢复的检查点



关于长程任务，推荐阅读 Anthropic 在 2025 年发布的《<!-- 这是一个链接，标题为：Effective harnesses for long-running agents -->
[Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)》。文章聚焦了一个非常现实的问题：当 Agent 需要跨越多个 Context Window 持续推进开发任务时，如何保证前后执行的一致性？  

Anthropic 提出了 **Initializer Agent + Coding Agent** 的两阶段模式：Initializer 负责初始化运行环境、拆分任务清单并建立进度文件；后续的 Coding Agent 每次只推进一个增量任务，并在结束前留下结构化记录，供下一次会话无缝接棒。

<!-- 这是一张图片，ocr 内容为：+ NEW CHAT SEARCH CONVERSATIONS... NOW CHAT NEW CHAT 21MINUTES AGO 4 WELCOME TO CLAUDE PYTHON PROGRAMMING ASSISTAN START A CONVERSATION OR CHOOSE AN EXAMPLE BELOW TO GET STARTED 28 MINUBES AGO WRITE CODE CREATE CONTENT CREATE A REACT COMPONENT FOR A TODO LIST WRITE A BLOG POST ABOUT THE BENEFITS OF WITH ADD,DELETE,AND MARK COMPLETE DESIGN SYSTEMS IN MODERN WEB ABOUT IHOUR AGO ANALYZE & PLAN TITLE:BRIEF TEST MESSAGE BRAINSTORM 1O CREATIVE PROJECT IDEAS FOR HELP ME PLON THE ARCHITECTURE FOR A REAL- TIME CHAT APPLICATION LEAMING TYPESCRIPT AND REACT ABOUT I HOUR AGO SETTINGS -->
![Agent 借助跨会话 Harness 机制持续构建出的应用演示](https://cdn.nlark.com/yuque/0/2026/gif/40921502/1796206636508-bb45a88f-0433-4145-90b5-57d59b0891b6.gif)

这说明，**单靠 Context Compaction（上下文压缩）本身并不能解决长期任务问题**。摘要压缩往往是有损的，一旦关键约束、未完成子任务或历史失败原因在摘要中被弱化，Agent 仍会出现重复劳动、偏离目标或误判进度。真正让长期任务稳定推进的，是与上下文压缩相辅相成的三根支柱：

1. **持久化状态**：把关键进度、决策和检查点落盘，而非全靠对话记忆
2. **任务拆解**：将大目标切分为可验证的增量单元，明确当前推进到哪一步
3. **环境管理**：初始化可复现的运行环境、依赖与工作区状态，确保每次接棒都在一致的基线上执行

## 3.3 上下文窗口有限
模型单次推理能处理的上下文长度是有限的。假设 Agent 已经阅读了 100 个源码文件，如果每次推理都把全部文件内容原样发给模型，不仅容易触发上下文溢出，还会带来高昂的 Token 成本、显著的推理延迟以及注意力稀释。



处理长上下文与海量文件读取的核心思路是**按需加载、分层记忆、状态压缩**，而非全量塞入——这本质上是一种**渐进式披露（Progressive Disclosure）**的设计思想。目前业界已有上下文压缩、检索增强生成（RAG）、摘要缓存等多种范式，而如何决定哪些信息进入当前 Context、哪些持久化到 Session、哪些压缩成摘要、哪些按需重新检索，正是 Harness 需要统筹的问题。

> 从工程演进视角看，我们已经经历了从 **Prompt Engineering**（如何写好单次指令），到 **Context Engineering**（如何组织与管理模型所需的信息），再到 **Harness Engineering**（如何构建完整的 Agent 执行与控制系统）的跨越。
>

## 3.4 复杂任务需要Orchestration
Harness 的 Orchestration 职责，核心在于协调与调度多个组件、任务或子智能体，使其按既定逻辑有序、可靠地协同运转。

复杂任务通常不是一次模型调用就能完成的，而是“推理 → 调用工具 → 获取反馈 → 继续推理”的循环组合。典型的 Agent Loop 流程如下：

<!-- 这是一张图片，ocr 内容为：AGENT LOOP TOOL CALLS TOOLS MODEL REQUEST RESULTS EXECUTE TOOL CALLS DECIDES NEXT STEP PROMPT + HISTORY EVERY PASS ADDS TO THE CONVERSATION HISTORY NO TOOL CALLS RESPONSE FINAL MESSAGE -->
![Agent Loop](https://cdn.nlark.com/yuque/0/2026/png/40921502/1796567417209-fd4da05e-9101-4499-b888-b282689d46a1.png)

写一个能跑通上述循环的 Demo 并不难，但系统真正上生产后，还必须处理诸多工程细节：多个 Tool Call 能否并行执行、工具超时或报错如何降级重试、用户能否在执行中途安全取消任务、循环失控时如何熔断止损——这些都属于 Harness 的编排职责。



## 3.5 安全与权限控制
Agent 一旦拥有调用工具、读写文件、执行命令或访问外部服务的权限，本质上就从“文本生成器”变成了“具备执行能力的行动者”。此时，**Harness 的安全与权限控制不再是锦上添花，而是系统能否上线运行的底线**。



当 Agent 获得 `rm` 等具备破坏性的系统执行能力时，若缺乏底层隔离与权限校验，单次模型幻觉或上下文理解偏差就足以演变为真实的数据灾难。需要强调的是，**依赖 Prompt 声明「禁止危险操作」属于非强制性的语义约束，无法作为生产系统的安全底线**——模型可能误解“危险”的边界，也可能在复杂任务或对抗性输入下绕过提示词限制。安全控制必须由执行层刚性落实。为此，Harness 需提供三层核心约束能力：  

+ **Sandbox（执行环境隔离）**：为 Agent 分配独立的容器、虚拟机或受限运行环境，确保即便发生误删或异常写入，也仅影响隔离副本而不会波及宿主机与关键业务数据
+ **Permission（最小权限与访问边界）**：在工具和系统调用层显式声明文件读写路径、命令白名单与操作作用域，从物理权限上剥夺 Agent 越界访问的能力
+ **Approval（高风险操作人工审批）**：建立敏感操作拦截点，在执行不可逆删除、批量修改或对外发布前自动暂停任务流，经由人类确认后方可执行

## 3.6 Agent需要反馈和结果验证
 Agent 工程中最容易被忽视、却最决定交付质量的核心问题是**“模型的自我感觉（Self-report）”与“客观现实（Ground Truth）”之间存在鸿沟**。  



**模型说任务已经完成，并不代表任务真的完成。** 在实际运行中，Agent 常常会表现出一种“盲目自信”。比如声称已经定位并修复了某个 Bug，但实际上代码甚至无法通过编译，或者修复了一处问题却破坏了原有的单元测试。如果缺乏外部校验，系统就会把模型的“主观断言”误当作“客观交付”。因此，Harness 必须为 Agent 提供真实、客观的反馈渠道，**<u>将原本单向的“执行输出”改造成“执行—验证—修复”的闭环</u>**。



OpenAI 在 2026 年发布的文章《<!-- 这是一个链接，标题为：Harness Engineering: Leveraging Codex in an Agent-First World -->
[Harness Engineering: Leveraging Codex in an Agent-First World](https://openai.com/index/harness-engineering/)》中，系统探讨了如何将自动化测试、构建验证、代码审查（Code Review）与持续反馈深度融入 Agent 开发环境。这背后反映了一种极具启发性的工程范式转变：**工程师的工作重心，不再只是引导 Agent 写出代码，而是设计出一套能让 Agent 自主验证结果的确定性环境。** 只有当编译报错、测试失败日志与类型检查结果实时回流给 Agent，让它客观感知自己改坏了什么，Agent 才能真正具备自我纠错与稳定交付的能力。  

# 四、 Agent Harness的整体架构
结合前面的分析，我们可以把 Agent Harness 从零散的工程技巧抽象为一个完整的系统架构。如下图所示，Harness 绝不仅仅是一层简单的“工具调用胶水”，而是承接大模型推理能力与真实业务环境之间的运行时底座（Agent Runtime），涵盖了任务生命周期管理、上下文与记忆治理、安全权限控制以及执行反馈闭环等核心能力。从整体架构上看，Harness 围绕 **LLM / Model**（负责核心的推理、规划与内容生成）构建了一个三阶段、多层级的运行闭环。

<!-- 这是一张图片，ocr 内容为：USER/TASK 用户任务与目标 AGENT INBOX 任务接入 接收任务,初睑化上下文 接收与访给化 DEEPSEEK HARNESS AGENT RUNTIME.工具执行.安全治理.结果验证 AGENT LOOP 任务循环,规划与调度 AGENT运行 任务规划与执行 SECURITY/ OBSERVABILITY/ TOOL EXECUTION SANDBOX CONTEXT VERIFICATION APPROVAL MANAGEMENT 隔离执行环境 工具注册与执行 安全与权限控制 执行日志,测试与验证 上下文与记忆 TOOL EXECUTION PIPELINE 工具执行流水线 实际工具 模型生成 结果规范化 写入 解析与 执行策略 TOOLS/ TOOLS/ TOOLS/ APPROVAL 与GUARD TOOL CALL SCHEMA校验 执行 POST-EXECUTE 与 RESULT SESSION PRE-EXECUTE EXECUTE 模型请求与响应 结果反馈 记录与回湖 LLM/MODEL 推理,规划与生成 -->
![Agent Harness架构图](https://cdn.nlark.com/yuque/0/2026/png/40921502/1796204705550-c0bf3210-e05b-4ccd-a0a9-df7bef04ea8b.png)

当 `User / Task` 下达目标后，首先进入 `Agent Inbox` 进行意图接收、环境准备与初始上下文装配（对应前文提到的 Initializer 职责），确保任务在干净、确定的基线上启动。核心调度引擎 `Agent Loop` 驱动多轮 `Step` 与 `Turn` 的循环，按需向底层 LLM 发起模型请求与响应交互，并将生成的行动计划交由各能力模块落地执行。每一次工具执行后的客观结果、测试状态与日志都会回流至 Harness，既作为下一轮推理的输入依据，也沉淀为可回溯、可恢复的审计与状态记录。



在 `Agent Loop` 之下，Harness 通过五个正交的子系统支撑复杂任务的稳定推进：

+ **Context Management（上下文与记忆）**：负责管理 Session 历史、Checkpoint 状态持久化与长程记忆调度，解决跨上下文窗口的一致性与断点续跑问题
+ **Tool Execution（工具注册与执行）**：统一管理工具的 Schema 定义、能力暴露与生命周期钩子，将模型的语义意图转化为确定性的外部调用
+ **Security / Approval（安全与权限控制）**：实施权限白名单、策略校验与人工审批拦截（HITL），把安全底线固化在系统执行层而非依赖模型自觉
+ **Sandbox（隔离执行环境）**：为代码运行与系统操作提供受限的容器或隔离工作区，将潜在的误操作与破坏半径严格控制在沙箱边界内
+ **Observability / Verification（执行日志、测试与验证）**：提供全链路可观测性与自动化测试/校验通道，用客观结果验证模型输出，打破模型的“盲目自信”

有了这套通用心智模型作为参照，接下来我们来看 **DeepSeek Harness（DSH）** 是如何将这些理念落到具体架构中的。

# 五、DeepSeek Harness究竟研究什么？
DeepSeek Harness（DSH）最具辨识度的架构理念，是 **Everything is a Plugin（一切皆插件）**。



许多现有的 Agent 框架虽然也支持扩展工具、技能或接入 MCP，但底层的执行循环、状态存储与核心调度往往是写死在主干里的。DSH 则更进一步：它把“运行时本身”视为可组合的乐高积木，借助 **Cordis 插件框架**，将模型适配器、工具注册表、会话事件日志、沙盒乃至 Agent Loop 全部抽象为插件。



在 Cordis 的支撑下，这种“一切皆插件”并不是无序拼接，而是围绕**空间可组合性**与**时间可组合性**运转：

+ **空间可组合性（解耦与拼装）：**插件之间通过上下文服务键（如 `ctx.llm`、`ctx.tools`、`ctx.sessions`、`ctx.agents`）声明依赖，由框架按依赖关系自动激活或停用，无需手动编排启动顺序。
+ **时间可组合性（生命周期与热插拔）：**插件注册的提示词片段、工具定义与事件监听均受生命周期追踪，支持可逆卸载；配合类型化事件（广播、拦截修改与短路决策），功能扩展与策略干预都能像中间件一样自然接入与撤出。

****

**两个关键概念的通俗理解**

1. **什么是上下文服务键？** 它是插件之间用来“注册能力”和“获取能力”的统一接口名，让插件无需直接 `import` 彼此的具体实现文件就能协作。假设有 **Agent Loop 插件**和 **LLM 适配器插件**：如果 Agent Loop 硬编码导入某个 `OpenAIAdapter`，未来切换到 DeepSeek、本地模型或 Mock 测试时就得修改 Loop 源码。通过上下文服务键，框架提供一个共享上下文对象 `ctx`，提供方把实例挂载到 `ctx.llm`，消费方只需声明依赖 `llm` 并在运行时调用 `ctx.llm` 即可。这和 Java 生态中的 **DI（依赖注入）** 如出一辙——面向抽象编程，由容器负责注入具体实现，而不是组件自己去 `new` 或硬编码依赖具体类。
2. **什么是类型化事件？** 即每个事件都有明确名称与固定数据结构（Payload）的事件机制。相比传统“字符串 + 任意字典/`any`”的弱类型事件，类型化事件的事件名、入参结构乃至返回契约都受强类型（如 TypeScript 接口）约束，让插件间的拦截与协作更安全可控。

由此，一次 Agent 任务的推进被转化为插件间的协同：模型适配器统一推理入口，工具层承接能力调用与执行流水线，Agent Loop 驱动多步闭环，追加式的会话事件日志完整沉淀运行事实，为恢复、分支、回放与轨迹分析提供底座。开发者可以通过裁剪或替换插件组合来塑造不同工作模式与受控实验环境，而无需直接改动核心主干。

## 5.1 DSH 核心架构
根据官方 Architecture 文档与 Core 源码，DSH 的核心运行时模块如下：

| 模块 | Context服务 | 职责 |
| --- | --- | --- |
| Session | `ctx.sessions` | 会话事件日志和历史管理 |
| System Prompt | `ctx.systemPrompt` | Prompt与工具Schema组装 |
| Tools | `ctx.tools` | 工具注册和执行流水线 |
| Agent | `ctx.agents` | Agent接口、注册表和事件 |
| Agent Loop | `ctx.agentLoop` | 默认Agent执行循环 |
| LLM | `ctx.llm` | 模型请求、消息和流式响应 |


这些模块并非松散的工具集合，而是通过 Cordis 的服务依赖注入与事件总线严密装配在一起。

## 5.2 DSH 中的 Agent Loop
在官方源码 `packages/core/agent-loop/src/index.ts` 中，可以看到如下定义：

```typescript
export class AgentLoop extends Service implements AgentFactory {
  static inject = [
    'agents',
    'sessions',
    'llm',
    'tools',
    'systemPrompt',
    'sessionProjections'
  ]
}
```

从这短短几行代码就能看出 DSH 的设计哲学：`AgentLoop` 并不是一个独立运行的普通类，而是一个标准的 **Cordis Service**。它通过 `static inject` 显式声明了自己依赖的六个服务，只有当这些依赖全部就绪，该插件才会进入激活流程。

这意味着 `AgentLoop` 完全不需要自己操心底层如何调模型、如何存会话、如何投影上下文或如何注册工具，只需通过依赖注入消费其他插件提供的能力——核心循环由此与具体的模型厂商、存储后端和工具实现彻底解耦。

## 5.3 DSH 中一次 Agent 任务运行过程
DSH 将一次 Agent 执行细分为 **Turn** 和 **Step**：一个 `Step` 代表一次模型请求及其触发的工具执行，一个 `Turn` 可以包含零个或多个 `Step`。典型执行链路如下：

<!-- 这是一张图片，ocr 内容为：USER INPUT AGENT INBOX 一 AGENT LOOP TURN START 构造上下文和工具SCHEMA STEP START LLM REQUEST ASSISTANT RESPONSE 是否存在TOOL CALL ? 否 是 TOOL REGISTRY STEP END 工具执行策略 P TURN END APPROVAL/GUARD 当模型返回TOOLCALL时, X TOOL EXECUTION AGENT会进入工具执行链路; 执行结果写回SESSION后, 目 TOOL RESULT 再进入下一次STEP,直到 甘 SESSION EVENT 本轮任务结束. 下一次STEP -->
![DSH 中一次 Agent 任务的 Turn / Step 运行链路](https://cdn.nlark.com/yuque/0/2026/png/40921502/1796204280997-c0757261-fed9-49b6-ab3d-a00744dc9b28.png)

图中最核心的设计是底部的 `Session Event`。DSH 采用事件溯源（Event Sourcing）风格的会话设计，将执行过程中的关键事实以追加事件的方式记录到 `ctx.sessions` 中，再通过 `ctx.sessionProjections` 从事件流派生出模型历史和各类任务视图。

这意味着 Agent 的运行记录不再是一段只能不断拼接字符串的“聊天文本”，而是一个具备明确事件类型、支持断点恢复、状态分支与历史回放的结构化运行过程。

## 5.4 DSH 中的 Tool Execution
在工具调用落地方面，DSH 并没有把模型返回的 Tool Call 直接交给函数执行，而是将其拆解为一条受控的事件流水线：

<!-- 这是一张图片，ocr 内容为：模型生成TOOL CALL 输入与校验 解析与SCHEMA校验 TOOLS/PRE-EXECUTE 执行策略与GUARD APPROVAL TOOLS/EXECUTE 执行流水线 实际工具执行 TOOLS/POST-EXECUTE 目 结果规范化 工具执行不是一次函数调用, O 而是一条包含校验,策略控制, TOOLS/RESULT 审批,执行,后处理与结果 写回的完整链路. 写入SESSION 会话记录 -->
![DSH 工具执行流水线](https://cdn.nlark.com/yuque/0/2026/png/40921502/1796204381761-aa4f2ce4-eddd-429d-80e3-6b6a59557bd8.png)

从模型生成 `Tool Call` 开始，请求依次经过**解析与 Schema 校验**、前置拦截钩子（`tools/pre-execute`）、**执行策略与 Guard 检查**、高危操作**人工 Approval**，再进入隔离环境中的**实际工具执行**（`tools/execute`），随后经过后置处理（`tools/post-execute`）、**结果规范化**（`tools/result`），最终写入 **Session**。



这条流水线的价值在于把“工具本身要做什么”与“权限校验、人工审批、超时熔断、结果清洗”彻底解耦。任何外部插件都可以挂载到对应事件节点上扩展或拦截工具行为，而无需修改 `AgentLoop` 的一行代码。

## 5.5 DSH 为什么选择 Cordis
回头看整套架构，Cordis 为 DSH 的插件化运行时提供了七个核心原语：

| 核心概念 | 作用 |
| --- | --- |
| Context | 共享上下文和服务访问 |
| Service | 插件对外提供能力 |
| Registry | 插件注册和管理 |
| inject | 依赖声明和解析 |
| Fiber | 插件实例生命周期 |
| Events | 插件之间的事件通信 |
| Effect | 副作用及其资源清理 |


举个具体例子：当某个插件在运行时注册了定时器、事件监听器和服务实例，一旦该插件被卸载，这些资源必须被完整回收。Cordis 通过 `Fiber` 和 `Effect` 自动追踪并清理副作用，避免插件热插拔后留下“野指针”或无主资源。

**DSH 将模型、工具、会话、投影和 Agent Loop 全部纳入这套插件体系，最终形成了它最鲜明的工程底座：以高度可扩展、可替换、可治理的插件化运行时，承载复杂 Agent 的确定性执行。**

# 小结与下一篇预告
回到开篇的“本地 GitHub 项目分析与修复”场景，现在我们能更清晰地看到：让 AI 真正交付工程结果，靠的从来**<u>不只是换一个更强的基座模型</u>**，而是模型之外那套涵盖**上下文治理、任务编排、安全沙箱、客观验证与状态持久化**的 Harness 系统。而 DeepSeek Harness 用“一切皆插件 + 事件化会话 + 流水线治理”给出了一套非常干净的参考实现。



下一篇，我们将真正拉取 DSH 源码、搭建本地运行环境，并沿着代码主线深入拆解 **Cordis 插件加载机制** 与 `**Session Event / Projection**`** 的底层实现**。

# 参考资料
+ LangChain. <!-- 这是一个链接，标题为：The Anatomy of an Agent Harness -->
[The Anatomy of an Agent Harness](https://www.langchain.com/blog/the-anatomy-of-an-agent-harness)[EB/OL]. 2026.
+ Anthropic. <!-- 这是一个链接，标题为：Effective harnesses for long-running agents -->
[Effective Harnesses for Long-Running Agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)[EB/OL]. 2025.
+ OpenAI. <!-- 这是一个链接，标题为：Harness Engineering: Leveraging Codex in an Agent-First World -->
[Harness Engineering: Leveraging Codex in an Agent-First World](https://openai.com/index/harness-engineering/)[EB/OL]. 2026.
+ DeepSeek AI. <!-- 这是一个链接，标题为：DeepSeek Harness: Architecture -->
[DeepSeek Harness: Architecture](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/architecture.zh.md)[EB/OL].
+ AgentField. <!-- 这是一个链接，标题为：What Is Harness Orchestration -->
[What Is Harness Orchestration](https://agentfield.ai/blog/what-is-harness-orchestration)[EB/OL].
+ OpenAI. <!-- 这是一个链接，标题为：Unlocking the Codex Harness: How We Built the App Server -->
[Unlocking the Codex Harness: How We Built the App Server](https://openai.com/index/unlocking-the-codex-harness/)[EB/OL]. 2026.

