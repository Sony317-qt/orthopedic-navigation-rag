# 🦴 骨科导航助手 Agent

基于 LangChain 框架的 HTO（高位胫骨截骨）导航系统技术问答助手。

## 核心特性

### 1. RAG 检索增强生成
- 基于 FAISS 向量数据库的语义检索
- 关键词 + 向量多路召回融合
- Cross-encoder 重排序精排
- 自动降级机制（网络不可用时使用简化检索）

### 2. 骨科专业工具
- `calculate_hka` — HKA（髋-膝-踝）角计算
- `force_line` — 下肢力线与胫骨平台线交点计算
- `bone_fracture` — 骨折分型查询（Garden / Schatzker / Lauge-Hansen）
- `ndi_guide` — NDI Polaris 光学追踪相机配置指南
- `hto_overview` — HTO 手术流程概述
- `web_search` — 联网搜索实时信息

### 3. 持久化会话管理
- **Redis** — 对话消息存储（快速读写）
- **SQLite** — 会话元信息持久化
- 多会话创建、切换、删除
- 进程重启不丢失历史

### 4. 用户反馈闭环
- 每轮回答后收集 👍/👎 反馈
- 反馈持久化到 JSONL 文件
- 支持查看反馈统计和最近记录

## 项目结构

```
orthopedic-navigatiobn-rag/
├── .env                          # 环境变量配置
├── requirements.txt              # 项目依赖
├── main_orthopedic.py            # CLI 交互入口
├── docs/                         # 骨科知识库文档目录
│   └── ...                       # HTO 导航系统相关文档
├── .cache/                       # 缓存目录
│   ├── sessions.db              # SQLite 会话数据
│   ├── orthopedic_faiss/        # FAISS 向量索引
│   ├── chunks.pkl               # 文档分块缓存
│   └── file_hashes.json         # 文件变更检测
└── src/
    ├── __init__.py               # 模块入口
    ├── agent_orthopedic.py       # Agent 核心逻辑
    ├── rag_orthopedic.py         # RAG 检索模块
    ├── tools_orthopedic.py       # 骨科专业工具
    ├── utils_orthopedic.py       # 工具函数（日志/降级/Token统计）
    ├── config.py                 # 集中配置管理
    └── session_store.py          # Redis + SQLite 会话存储
```

## 快速开始

### 1. 安装依赖

```bash
cd orthopedic-navigatiobn-rag
pip install -r requirements.txt
```

### 2. 配置环境变量

编辑 `.env` 文件：

```env
# LLM API
OPENAI_API_KEY=your-api-key
# DeepSeek
OPENAI_BASE_URL=https://api.deepseek.com/v1

# Redis（会话消息存储，非必需，不配置则回退内存存储）
REDIS_HOST=localhost
REDIS_PORT=6379
```

### 3. 启动 Redis（可选）

需要有 Redis 服务用于会话消息持久化：

```bash
# 使用 Docker
docker run -d -p 6379:6379 redis:7

# 或系统自带 Redis
systemctl start redis
```

### 4. 运行

```bash
python3 main_orthopedic.py
```

## CLI 命令

| 命令 | 功能 |
|------|------|
| `/help` | 显示帮助信息 |
| `/list` | 列出所有会话 |
| `/new` | 创建新会话 |
| `/switch <ID>` | 切换到指定会话 |
| `/delete <ID>` | 删除指定会话 |
| `/status` | 查看系统状态 + Token 统计 |
| `/model [key]` | 查看/切换 LLM 模型 |
| `/rebuild` | 重新加载知识库 |
| `/feedback` | 查看反馈统计 |
| `/feedback list` | 查看最近反馈记录 |
| `/quit` | 退出程序 |

## 技术支持

- **LangChain** — AI 应用框架
- **FAISS** — 向量数据库
- **Redis** — 会话消息缓存
- **Cross-encoder** — 搜索结果重排序
