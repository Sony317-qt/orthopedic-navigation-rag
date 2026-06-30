# 🦴 骨科导航助手 Agent

基于 LangChain 3.x + LangGraph 的 HTO（高位胫骨截骨）导航系统技术问答助手。
支持自主规划、ReAct 工具调用、MCP 协议互操作、多会话持久化、用户反馈闭环。

---

## 整体架构

```
┌──────────────────────────────────────────────────────────────────┐
│  CLI (main_orthopedic.py / main_tui.py)                         │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  OrthopedicAgent (agent_orthopedic.py)                    │   │
│  │                                                           │   │
│  │  query()           ──→ create_agent (工具循环)             │   │
│  │  plan_and_query()  ──→ LangGraph StateGraph 规划循环       │   │
│  │                      ┌─────────────────────────┐          │   │
│  │                      │ START → complexity      │          │   │
│  │                      │        → plan           │          │   │
│  │                      │        → execute        │          │   │
│  │                      │        → verify         │          │   │
│  │                      │        → END / replan   │          │   │
│  │                      └─────────────────────────┘          │   │
│  └──────────────────────────────────────────────────────────┘   │
│                          │                                       │
└──────────────────────────┼───────────────────────────────────────┘
                           │
          ┌────────────────┼────────────────┬──────────────────┐
          ▼                ▼                ▼                  ▼
   ┌────────────┐   ┌──────────────┐   ┌────────────┐   ┌───────────┐
   │ RAG 检索    │   │ 6 个骨科工具   │   │ MCP Server │   │ Planner  │
   │ (知识库)    │   │ (本地 @tool)  │   │ (stdio     │   │ (LangGraph│
   │ FAISS +    │   │              │   │  JSON-RPC) │   │  StateGraph│
   │ Cross-enc  │   │ + web_search │   │ 暴露为 MCP │   │  Plan→Exec│
   └────────────┘   └──────────────┘   │  协议      │   │  →Verify) │
                                       └───────────┘   └───────────┘
```

## 核心能力

### 1. 自主规划（Plan → Execute → Verify）

LangGraph StateGraph 实现的多步推理循环：

```
复杂问题: "如何配置NDI相机并计算HKA角？"

  PLAN ──→ LLM 拆解为子步骤
             "1. 检索NDI相机配置文档"
             "2. 检索HKA角计算文档"
             "3. 综合回答"

  EXECUTE ──→ 每个子步骤交给 ReAct Agent 执行（可调工具 / 检索）
                Step 1 → get_ndi_camera_setup_guide
                Step 2 → calculate_hka_angle
                Step 3 → 融合答案

  VERIFY ──→ LLM 检查完整性
               ✅ 通过 → 输出
               ❌ 不通过 → 重新规划缺失部分（最多 3 次）
```

三种模式（通过 `/plan` 切换）：
- **自动 🔄** — 默认。简单问题直接 ReAct，复杂问题自动走规划
- **强制 ✅** — 所有问题都经过规划循环
- **关闭 ❌** — 全部走直接 ReAct

### 2. ReAct 工具调用

6 个骨科专业工具（LangChain `@tool`），LLM 自主决策调用：

| 工具 | 功能 | 参数 |
|------|------|------|
| `calculate_hka_angle` | HKA（髋-膝-踝）角计算 | `hip_angle`, `knee_angle` |
| `calculate_force_line_intersection` | 下肢力线与胫骨平台线交点计算 | `ha_start`, `ha_end`, `lm_start`, `lm_end` |
| `get_bone_fracture_info` | 骨折分型查询（Garden/Schatzker/Lauge-Hansen） | `fracture_type` |
| `get_ndi_camera_setup_guide` | NDI Polaris 光学追踪相机配置指南 | 无 |
| `get_hto_surgery_overview` | HTO 手术流程概述 | 无 |
| `web_search` | 联网搜索实时信息 | `query` |

### 3. RAG 检索增强生成

6 阶段检索流水线：

```
文档预处理 ─→ 查询分析 ─→ 多路召回 ─→ 父文档补全 ─→ 两层重排序 ─→ 格式化输出
                                                              │
                                                        Metadata 排（规则）
                                                        Cross-encoder（可选）
```

- **文档分块**：MD 按标题、PDF 按段落+句子、PPTX 按页、TXT 按空行
- **向量索引**：all-MiniLM-L6-v2 → FAISS（384 维）
- **混合检索**：关键词（权重 0.6）+ 向量（权重 0.4）融合
- **自动降级**：Cross-encoder 不可用 → metadata 重排；FAISS 不可用 → 纯关键词

### 4. MCP（Model Context Protocol）互操作

项目通过 MCP 协议暴露所有骨科工具，使其他 AI Agent 也可以调用：

```bash
# 启动 MCP Server（stdin/stdout JSON-RPC）
python3 main_mcp.py

# 测试 MCP 通信
python3 main_mcp.py --test

# 从配置发现所有 MCP Server 的工具
python3 main_mcp.py --discover
```

在你的 Agent 中接入：
```python
from src.mcp_client import MCPToolRegistry

registry = MCPToolRegistry()
registry.register_server("ortho", "python3 -m src.mcp_server")
registry.connect_all()
mcp_tools = registry.get_all_langchain_tools()  # → 6 个 BaseTool
```

### 5. 持久化会话管理

- **Redis** — 对话消息存储（快速读写），不可用时自动降级到内存
- **SQLite** — 会话元信息持久化（进程重启不丢失）
- 多会话创建 / 切换 / 删除

### 6. 用户反馈闭环

- 每轮回答后收集 👍/👎 反馈
- 反馈持久化到 JSONL 文件
- 查看反馈统计和最近记录（`/feedback` / `/feedback list`）

---

## 项目结构

```
orthopedic-navigation-rag/
├── .venv/                        # Python 3.11 虚拟环境（uv 管理）
├── .env                          # 环境变量配置
├── requirements.txt              # 项目依赖
├── mcp_servers_config.json       # MCP Server 配置文件
├── main_orthopedic.py            # CLI 问答入口
├── main_mcp.py                   # MCP 入口（server/测试/发现）
├── docs/                         # 骨科知识库文档目录
│   └── ...                       # HTO 导航系统相关文档（MD/PDF/PPTX/XMind）
├── .cache/                       # 缓存目录
│   ├── sessions.db              # SQLite 会话数据
│   ├── orthopedic_faiss/        # FAISS 向量索引
│   ├── chunks.pkl               # 文档分块缓存
│   └── file_hashes.json         # 文件变更检测
└── src/
    ├── __init__.py               # 模块入口（惰性加载）
    ├── agent_orthopedic.py       # Agent 核心（create_agent + LangGraph 规划）
    ├── planner_agent.py          # LangGraph StateGraph 规划循环
    ├── rag_orthopedic.py         # RAG 检索模块（混合检索 + 重排序）
    ├── tools_orthopedic.py       # 6 个骨科 @tool
    ├── session_store.py          # Redis + SQLite 会话存储
    ├── utils_orthopedic.py       # 日志/降级/Token统计/反馈
    ├── config.py                 # 集中配置管理（模型/检索/缓存）
    ├── mcp_server.py             # MCP Server（stdio JSON-RPC 协议）
    └── mcp_client.py             # MCP Client + 动态 Tool 工厂 + 多 Server 注册器
```

---

## 快速开始

### 1. 环境准备

```bash
# 安装 uv（Python 版本管理 + 包管理）
pip install uv

# 创建 Python 3.11 虚拟环境并安装依赖
cd orthopedic-navigation-rag
uv venv --python 3.11
uv pip install -r requirements.txt

# 可选：安装 Cross-encoder（增强重排序精度，约 500MB）
uv pip install sentence-transformers
```

### 2. 配置环境变量

编辑 `.env` 文件：

```env
# LLM API（二选一）
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://api.deepseek.com/v1    # 使用 DeepSeek

# LLM 模型选择（可选，默认 deepseek）
LLM_MODEL_KEY=deepseek                # 可选: deepseek, deepseek-r1, gpt-4o-mini, gpt-4o, qwen-max, qwen-plus

# Redis（可选，不配则使用内存会话）
REDIS_HOST=localhost
REDIS_PORT=6379
```

### 3. 运行

```bash
# 激活虚拟环境
source .venv/bin/activate

# CLI 问答
python3 main_orthopedic.py

# MCP Server（供其他 Agent 调用）
python3 main_mcp.py

# MCP 通信测试
python3 main_mcp.py --test
```

### 4. 使用 uv run（不手动激活 venv）

```bash
cd orthopedic-navigation-rag
uv run python3 main_orthopedic.py
```

---

## CLI 命令

| 命令 | 功能 |
|------|------|
| `/help` | 显示帮助信息 |
| `/list` | 列出所有会话 |
| `/new` | 创建新会话 |
| `/switch <ID>` | 切换到指定会话 |
| `/delete <ID>` | 删除指定会话 |
| `/status` | 查看系统状态 + 组件健康度 |
| `/model [key]` | 查看/切换 LLM 模型 |
| `/plan` | 切换规划模式（自动 🔄 / 强制 ✅ / 关闭 ❌） |
| `/rebuild` | 重新加载知识库 |
| `/prompt` | 查看当前系统提示词 |
| `/feedback` | 查看反馈统计 |
| `/feedback list` | 查看最近反馈记录 |
| `/quit` | 退出程序 |

---

## 关键技术栈

| 组件 | 用途 |
|------|------|
| **LangChain 3.x** | Agent 框架，`create_agent` 工具循环 |
| **LangGraph** | StateGraph 规划循环（条件边自动路由） |
| **FAISS** | 向量数据库，384 维语义检索 |
| **Cross-encoder** | 搜索结果重排序（可选） |
| **all-MiniLM-L6-v2** | 文本嵌入模型 |
| **Redis** | 对话消息缓存（可选） |
| **SQLite** | 会话元信息持久化 |
| **MCP 协议** | stdio JSON-RPC 工具暴露与发现 |
| **uv** | Python 版本管理 + 虚拟环境 + 包管理 |

---

## 演进路线

| 阶段 | 状态 | 说明 |
|------|------|------|
| **Phase 1: ReAct Agent** | ✅ 已完成 | LangChain `create_agent` 替代 if-else 工具调用 |
| **Phase 2: 规划循环** | ✅ 已完成 | LangGraph StateGraph: Plan→Execute→Verify |
| **Phase 3: MCP 互操作** | ✅ 已完成 | MCP Server + Client，工具可被外部 Agent 调用 |

## 常见问题

**Q: 必须装 Redis 吗？**
不装也能跑。所有 Redis 操作有 try-catch 兜底，连不上自动降级为内存会话，功能完全正常。

**Q: Cross-encoder 不装影响大吗？**
不大。检索流水线会自动回退到 metadata 重排序，精度略有下降但功能不变。

**Q: Python 3.8 能用吗？**
不能。LangGraph 需要 Python 3.9+，项目已升级到 3.11。用 `uv python install 3.11` 一键安装。

**Q: 怎么切换到新会话？**
`/new` 创建后用 `/switch 2` 切换。所有会话历史持久化在 SQLite，重启不丢失。
