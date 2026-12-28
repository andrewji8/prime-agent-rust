# Prime Agent Rust
[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](LICENSE)


[prime-agent-py](https://github.com/andrewji8/prime-agent-py) 的 **Rust** 重构版：一个用于编码与研究的「自我改进型」RLM AI 智能体框架。

## 这个项目是做什么的？

一句话：它是一个可以对话的 AI Agent，**会写代码、会执行任务、会记住教训、下次不犯同样的错**：

- **RLM（Recursive Language Model，递归语言模型）**：Agent 可以派生「子智能体」去完成独立的子任务（递归深度限制 3 层），子智能体的执行结果（`result` / `error`）会回传给父级，避免上下文无限膨胀。
- **Continual Harness（持续状态层）**：用 SQLite 存储 Agent 的「长期记忆」——事实记忆（memory）、可复用技能（skill）、提示词笔记（prompt note）、子智能体定义（subagent）与精化事件（refinement），分 `local` / `global` 两种作用域。
- **自我改进闭环**：轨迹中反复出现的失败会被自动汇总成「规避笔记」，并注入下一次会话的系统提示词，让 Agent「记住教训」。
- **会话持久化**：会话状态原子落盘（`sessions.json`），进程崩溃后重启会把残留的 `running` 记录降级为 `idle`（可恢复）。

如果你是第一次接触 AI Agent 项目，也不用担心——本 README 会手把手教你安装、构建、配置和使用。

---

## 1. 前置条件：安装 Rust 工具链

只需要 **Rust 工具链**（rustc + cargo），不需要 Python / Node 等其它运行时。

| 项 | 要求 |
| --- | --- |
| Rust 工具链 | 推荐 stable（本项目在 1.99 上验证过） |
| C 编译器 | 构建 bundled SQLite 需要：Windows 需 MinGW/MSVC，macOS 自带 clang，Linux 需 gcc |
| 磁盘空间 | 约 2–3 GB（依赖下载 + 编译产物） |
| 网络 | 首次构建需下载约 160 个 crates |

### 1.1 安装 rustup（推荐方式）

**Windows**（在 PowerShell 中运行，普通权限即可）：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://sh.rustup.rs | iex"
```

**macOS / Linux**：

```bash
curl --proto '=https' --tlsv10 -sSf https://sh.rustup.rs | sh
```

安装完成后，**关闭并重新打开终端**，让 `cargo` 进入 PATH。

### 1.2 验证安装

```bash
rustc --version
cargo --version
```

两条命令都能打印出版本号，就可以继续了。

### 1.3 构建说明（C 编译器）

本项目使用 `rusqlite` 的 `bundled` 特性：SQLite **从源码编译**并静态链接，**不需要**额外安装 SQLite 库；但编译过程需要一台 C 编译器：

- **Windows**：默认 MSVC 工具链需要 Visual Studio Build Tools；如果没有，可安装 MinGW（gcc）并切换 GNU 工具链：`rustup default stable-x86_64-pc-windows-gnu`。本机已在 MinGW（gcc）环境下验证可构建。
- **macOS**：自带 clang，开箱即用。
- **Linux**：`sudo apt install build-essential`（Debian/Ubuntu）或 `sudo dnf install gcc`（Fedora）。

---

## 2. 获取代码并构建

### 2.1 获取源码

```bash
git clone <你的仓库地址> prime-agent-rust
cd prime-agent-rust
```

（或者直接下载 zip 包解压也行。）

### 2.2 构建

```bash
# 调试版：编译快，适合日常开发
cargo build

# 发布版：经过优化（启用 LTO），适合分发/正式使用
cargo build --release
```

首次构建要下载并编译全部依赖，**可能需要几分钟**，之后会快很多。

构建产物位置：

- Windows：`target\debug\prime-agent.exe` / `target\release\prime-agent.exe`
- macOS / Linux：`target/debug/prime-agent` / `target/release/prime-agent`

提示：日常开发可以直接用 `cargo run`（等价于「构建 + 运行」）；把 `target\release` 加入系统 PATH 后就能在任意目录敲 `prime-agent`。

### 2.3 运行测试（可选，推荐）

```bash
cargo test                          # 28 个测试：21 单元 + 7 集成
cargo clippy --all-targets -- -D warnings   # 静态检查零告警
cargo fmt --all -- --check          # 格式零差异
```

---

## 3. 快速开始：5 分钟跑起来

### 3.1 不配 API Key 直接跑（模拟模式）

没有配置 `PRIME_AGENT_API_KEY` 时，Agent 使用**模拟后端（SimulatedBackend）**：不调用真实 LLM，而是回显一段 `[SIMULATED] ...` 占位响应。非常适合先熟悉命令流程和自我改进闭环。

```bash
# 一次性模式：把任务作为参数传入，跑完即退出
prime-agent "总结一下这个仓库的结构"

# 交互模式：不带参数，进入 > 提示符，输入 / 命令和对话行
prime-agent
```

预期输出（模拟模式，看到 `[SIMULATED]` 是**正常**的）：

```text
=== Prime Agent Rust v0.1.0 ===
Self-Improving RLM Agent

Session: a1b2c3d4-e5f6
Model: openrouter/nvidia/nemotron-3-ultra-550b-a55b:free
Type /help for commands, /quit to exit.

> [SIMULATED] Received prompt: 总结一下这个仓库的结构...
No LLM API key is configured; set PRIME_AGENT_API_KEY for real calls.
```

### 3.2 配置真实 LLM（OpenRouter 兼容接口）

Agent 的 LLM 接口走 **OpenRouter 兼容**（OpenAI 风格的 `/v1/chat/completions`）。步骤：

1. 到 <https://openrouter.ai> 注册并创建 API Key（`sk-or-...`；任何兼容接口均可）。
2. 设置环境变量：

   **Windows（PowerShell，仅当前会话）**：

   ```powershell
   $env:PRIME_AGENT_API_KEY = "sk-or-你的key"
   ```

   **Windows（永久）**：

   ```powershell
   [Environment]::SetEnvironmentVariable("PRIME_AGENT_API_KEY", "sk-or-你的key", "User")
   ```

   **Linux / macOS**：

   ```bash
   export PRIME_AGENT_API_KEY="sk-or-你的key"
   # 想永久生效：写进 ~/.bashrc 或 ~/.zshrc
   ```

3. （可选）指定模型：

   ```powershell
   $env:PRIME_AGENT_MODEL = "openai/gpt-4o"
   ```

   默认模型为 `openrouter/nvidia/nemotron-3-ultra-550b-a55b:free`；也可以用 `--model` 参数按次覆盖。

配置完成后，`prime-agent "你的任务"` 就会真正调用 LLM 并返回实际结果。
---

## 4. 命令行参数一览

`prime-agent` 有 **子命令模式**（`agents` / `status` / `shutdown`）和 **主会话模式**（其余情况）两类用法：

### 4.1 主会话模式：`prime-agent [任务] [选项...]`

| 参数 | 说明 |
| --- | --- |
| `任务`（位置参数，可省略） | 要交给 Agent 的提示词。给了就进入「一次性模式」：跑完这条任务直接退出；不给就进入交互模式（`>` 提示符） |
| `--model, -m <名称>` | 本次使用的模型（覆盖 `PRIME_AGENT_MODEL` 环境变量与默认值） |
| `--session, -s <ID>` | 续接指定会话：读取已持久化的会话记录并**回放其转录历史**恢复上下文；ID 不存在时按该 ID 新建会话 |
| `--no-session` | 临时（ephemeral）会话：不写入会话记录库，退出后不留痕 |
| `--verbose, -v` | 输出调试信息（入队的提示词、续接/回放日志、精化统计等） |
| `--help, -h` | 打印帮助 |

组合示例：

```powershell
# 用 GPT-4o 一次性执行任务
prime-agent -m openai/gpt-4o "给 README 增加一行安装说明"

# 续接 48 小时前的会话（--session 会回放该会话的转录）
prime-agent -s ab12cd34 -v "继续上次没做完的事"

# 不保存任何会话记录的临时试玩
prime-agent --no-session "打个招呼"
```

### 4.2 子命令模式

| 子命令 | 说明 |
| --- | --- |
| `prime-agent agents` | 列出**活跃**会话（`running` / `idle`）；加 `--all, -a` 可列出全部（含 `paused` / `stopped`） |
| `prime-agent status` | 显示守护进程统计：活跃会话数、总会话数、状态目录路径 |
| `prime-agent shutdown` | 关闭所有会话并清空注册表；`--force, -f` 硬停（标记 `stopped`），不加则优雅停（标记 `paused`，之后可 `--session` 恢复） |

子命令示例：

```powershell
prime-agent agents            # 列出活跃会话
prime-agent agents --all     # 列出全部（含已停止的）
prime-agent status           # 查看守护进程统计
prime-agent shutdown         # 优雅关闭所有会话（标记 paused）
prime-agent shutdown -f      # 强制关闭（标记 stopped）
```

---

## 5. 交互模式命令详解

进入交互模式后（不带任务参数运行），`>` 提示符下：

- 输入**普通文字** → 作为任务交给 Agent 执行；
- 输入**以 `/` 开头的命令** → 执行会话内指令；
- 输入 `/quit`、`exit`、`quit` → 退出（`/quit` 同时停止会话）。

| 命令 | 说明 |
| --- | --- |
| `/help` | 显示可用命令列表 |
| `/goal <目标>` | 设定当前目标。之后**每一轮**都会把「目标 + 进度」以系统提示词的形式注入上下文，引导 Agent 围绕目标推进 |
| `/goal` | 查看当前目标与进度 |
| `/progress <进度>` | 记录当前进度（供目标提示词与心跳使用） |
| `/progress` | 查看已记录的进度 |
| `/refine` | **执行自我改进闭环**：分析当前轨迹中的重复失败 → 在 Harness 中写入去重后的「规避笔记」→ 记录一条精化事件。下一轮 / 下一次会话时这些笔记会自动注入系统提示词 |
| `/resume` | 发出一条**心跳**提示词（携带目标 + 最后已知进度）并立即运行下一轮，相当于「从中断处继续」 |
| `/agents` | 列出已派生的子智能体及其 `result` / `error` 状态 |
| `/quit` | 退出 |

### 一个完整的典型工作流（模拟模式下可直接体验）

```text
> /goal ship the parser
> /progress 50% done
> 请实现一个能解析 CSV 的函数
[SIMULATED] Received prompt: 请实现一个能解析 CSV 的函数...
> /refine
Refinement: No repeated failures in the trajectory; no harness changes made. (1 event(s) logged in total)
> /resume
Heartbeat queued; running next turn...
[SIMULATED] Received prompt: [HEARTBEAT] ...
> /agents
  No spawned sub-agents.
> /quit
```

---

## 6. 数据目录说明（所有状态都在这里）

默认数据根目录是 **`~/.prime/agent`**（Windows 为 `%USERPROFILE%\.prime\agent`），首次运行自动创建：

| 路径 | 内容 | 何时产生 |
| --- | --- | --- |
| `harness_local.db` | 本机会话级 Harness：记忆 / 技能 / 提示笔记 / 精化事件 | 首次运行 |
| `harness_global.db` | 全局作用域 Harness（默认代码路径使用 local） | 按需 |
| `sessions/<会话ID>/transcript.jsonl` | 该会话的 JSONL 转录（每行一轮：role / content / timestamp），`--session` 续接时从这里回放 | 每次运行 |
| `daemon/sessions.json` | 会话记录表（原子写入：先 `sessions.json.tmp` 再 rename） | `--session` / 非临时模式 |
| `daemon/sessions.json.tmp` | 原子写的临时文件（正常结束后会被 rename 掉；**遗留的 `.tmp` 说明上次进程被强杀，可安全删除**） | 写入瞬间 |

### 重置 Agent 的全部状态

```powershell
# Windows
Remove-Item -Recurse -Force "$env:USERPROFILE\.prime\agent"
# Linux / macOS
rm -rf ~/.prime/agent
```

> 注意：删除前请确认没有正在运行的 `prime-agent` 进程（`prime-agent agents` 查看）。
---

## 7. 自我改进闭环是怎么工作的（原理详解）

这是本项目最有价值的机制，三步闭环，全部可审计：

1. **失败捕获** — 每一轮 LLM 调用失败都会以 `[ERROR] Turn N failed: ...` 形式写入转录（JSONL）。
2. **精化** — 执行 `/refine` 时，`refine.rs` 的确定性引擎（**不需要 LLM**）扫描轨迹：
   - 把重复出现的失败归一成「签名」（相同错误的不同轮次会合并）；
   - 出现 **≥ 2 次** 的失败签名，会写入一条 `avoid: <签名>` 提示词笔记（同名去重，不会重复写）；
   - 每次执行（无论有无变更）都记录一条 `refinement` 事件，可追溯。
3. **注入** — 下一轮 / 下一次会话启动时，`get_base_system_prompt()` 会把 Harness 里全部提示词笔记拼进系统提示词，Agent 在动手之前就被「提醒过」同样的错误。

验证方式：在 Harness SQLite 里可以直接查看（Windows 下可用 DB Browser for SQLite 打开 `~/.prime/agent/harness_local.db`）：

```sql
-- 查看所有规避笔记
SELECT id, name, content, created_at FROM harness_entities WHERE kind = 'prompt';
-- 查看所有精化事件
SELECT name, content FROM harness_entities WHERE kind = 'refinement' ORDER BY updated_at DESC;
```

---

## 8. 环境变量一览

| 变量 | 必填 | 作用 | 缺省行为 |
| --- | --- | --- | --- |
| `PRIME_AGENT_API_KEY` | 否 | LLM 接口的 API Key（OpenRouter 兼容） | 未设置 → 使用模拟后端（`[SIMULATED]` 回显），项目仍可完整体验 |
| `PRIME_AGENT_MODEL` | 否 | 默认模型名 | `openrouter/nvidia/nemotron-3-ultra-550b-a55b:free` |

注意：**环境变量只对当前 shell 会话生效**（PowerShell 里 `$env:` 前缀就是本会话的）；想全局生效请见 3.2 节的「永久」写法。

---

## 9. 注意事项（小白最容易踩的坑）

### 9.1 关于运行行为

1. **模拟模式看到 `[SIMULATED]` 是正常现象**，不代表出错——它表示没有配置 API Key。想跑真实 LLM，请按 3.2 配置 `PRIME_AGENT_API_KEY`。
2. **交互模式下每一行回车都会真正消耗一轮 LLM 调用**（配置了 Key 时），任务会持续到被 `/quit` 或达到 `max_turns`（默认 50 轮）。
3. `--session <ID>` 续接的是「状态目录里记录过」的会话；`--no-session` 产生的临时会话**没有**转录可回放。

### 9.2 关于文件与路径

4. 所有落盘数据都在 `~/.prime/agent`（见第 6 节）。**不要**手动编辑 `sessions.json`（它是原子写产物，手改可能破坏恢复逻辑）。
5. `daemon/sessions.json.tmp` 正常情况不会出现（它会被立刻 rename）；如果**长期**存在，说明上次进程被强制杀掉（如 Ctrl+Break / 断电），直接删除该 tmp 文件即可，主 `sessions.json` 不受影响。

### 9.3 关于构建

6. 首次 `cargo build` 会下载并编译约 160 个 crate（含 SQLite C 源码），**需要几分钟**，请耐心等；后续增量构建很快。
7. 构建需要 **C 编译器**（见 1.3 节）。Windows MSVC 用户装好 Visual Studio Build Tools 即可；MinGW 用户需切到 GNU 工具链（`rustup default stable-x86_64-pc-windows-gnu`）。
8. `cargo build` 与 `cargo build --release` 产物在**不同目录**（`target\debug` vs `target\release`），别找错地方。

### 9.4 关于 LLM 调用

9. 请求走 **`https://openrouter.ai/api/v1/chat/completions`**，客户端固定 120s 超时；HTTP 非 2xx 或响应含 `error` 字段都会**报错**（错误文本写入转录并显示为 `[ERROR] Turn N failed: ...`），不会静默吞掉。
10. `max_tokens` 默认 **80000**，会随请求发给 LLM；部分模型支持的最大 tokens 更小，报错时可用更小值（修改 `main.rs` 中 `AgentSessionConfig` 的 `max_tokens`）。
11. 你的 API Key **只保存在你的系统环境变量里**，代码仓库不包含任何凭据；请像保管密码一样保管它，泄漏后应立即在 OpenRouter 控制台吊销。

### 9.5 关于自我改进闭环

12. `/refine` 是**确定性**分析（只做轨迹中的重复失败归并），不是让 LLM 反思——因此即使没配 Key 也能工作；但「改进效果」要等下一轮 / 下一次会话注入笔记后才体现。
13. 规避笔记会**累积**：跑得越多、失败模式越多样，系统提示词里的 `[NOTICE]` 段越长。若发现提示词臃肿，可在 SQLite 中删除旧笔记（`DELETE FROM harness_entities WHERE kind = 'prompt'`）后重启。

---

## 10. 常见问题 FAQ

**Q1：`prime-agent` 命令找不到 / 提示不是内部命令？**
A：可执行文件在 `target\debug\`（或 `target\release\`），请 `cd` 过去运行，或把该目录加入 PATH。开发期最省心的是直接 `cargo run -- "任务"`。

**Q2：能直接看到 AI 的回答吗，还是只有日志？**
A：能。一轮结束后，最终回答会打印在 `>` 提示符下方（形如 `Result:` 段）；完整逐轮记录见 `~/.prime/agent/sessions/<ID>/transcript.jsonl`。

**Q3：子智能体（RLM）在哪里？**
A：`rlm.rs` 实现了子智能体派生（递归深度上限 3）与结果回传（`SubAgentHandle.result/error`）。当前 CLI 以「同步执行子任务」的方式跑子智能体（`rlm()` 会等待子任务完成并更新状态），交互式查看请用 `/agents`。

**Q4：Harness 的 local / global 作用域有什么区别？**
A：`local` 是「本机这套开发环境」的记忆（默认），`global` 是跨环境共享的记忆（需要显式打开 `harness_global.db`）。当前 CLI 默认使用 local。

**Q5：如何彻底清除 Agent 的「记忆」？**
A：见第 6 节「重置 Agent 的全部状态」。

**Q6：支持 Windows 吗？**
A：支持。本项目在 Windows + MinGW（gcc）环境完整验证（构建、28 个测试、clippy 零告警、CLI 冒烟）；Linux/macOS 理论上开箱即用（SQLite bundled 自带 C 源码编译）。

**Q7：`cargo test` 有 28 个测试都是什么？**
A：单元 21 个（harness CRUD / 精化 / 工具 / RLM / 会话 / 提示词 / 守护进程）+ 集成 7 个（跨模块：工具沙箱、Harness 作用域隔离、导出导入、daemon 崩溃恢复等）。

**Q8：项目有 License 吗？**
A：有，**MIT**（见 `LICENSE` 文件）。

---

## 11. 项目结构速查

```text
prime-agent-rust/
├── Cargo.toml / Cargo.lock   # 依赖与构建配置
├── LICENSE                   # MIT
├── README.md                 # 本文档
├── .github/workflows/ci.yml  # CI：fmt / build / test / clippy(-D warnings)
├── src/
│   ├── main.rs               # CLI 入口（会话 + 子命令）
│   ├── lib.rs                # 库根模块与公共工具函数
│   ├── agent.rs              # 会话执行循环、LlmBackend（OpenRouter / 模拟）
│   ├── rlm.rs                # 子智能体运行时（深度限制、结果回传、消息队列）
│   ├── harness.rs            # SQLite 持续 Harness（类型化错误 HarnessError）
│   ├── refine.rs             # 确定性精化引擎（重复失败 → 规避笔记 → 注入）
│   ├── tools.rs              # shell / fs(沙箱) / web / A2A 消息总线
│   ├── daemon.rs             # 会话持久化 + 崩溃恢复（原子写）
│   └── prompts.rs            # 提示词模板 + PromptManager
└── tests/
    └── integration.rs        # 跨模块集成测试
```

---

## License

本项目以 **MIT** 许可发布，见 [LICENSE](LICENSE) 文件。