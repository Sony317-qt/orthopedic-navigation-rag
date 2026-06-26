# 📊 LangSmith 监控配置指南

## 什么是 LangSmith？

LangSmith 是 LangChain 官方提供的监控、调试和评估平台，帮助你：

- 📈 **追踪所有查询**：记录每次 Agent 运行的详细信息
- 🔍 **调试问题**：查看 Agent 的思考过程和工具调用
- 📊 **性能分析**：监控响应时间、Token 使用量和成本
- 🎯 **质量评估**：标注回答质量，识别常见错误

## 配置步骤

### 第一步：获取 LangSmith API Key

1. 访问 [https://smith.langchain.com](https://smith.langchain.com)
2. 注册/登录账号（免费）
3. 点击右上角 "Settings"
4. 在 "API Keys" 部分创建新的 API Key
5. 复制生成的 API Key

### 第二步：配置环境变量

编辑项目根目录下的 `.env` 文件：

```bash
# LangSmith 配置
LANGCHAIN_API_KEY=your-langsmith-api-key  # 替换为你的 API Key
LANGCHAIN_TRACING_V2=true                  # 启用追踪
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_PROJECT=my-weather-agent         # 项目名称
```

**参数说明：**

| 参数 | 说明 | 示例 |
|------|------|------|
| `LANGCHAIN_API_KEY` | 你的 LangSmith API Key | `lsv2_xxxxx` |
| `LANGCHAIN_TRACING_V2` | 是否启用追踪（v2 版本） | `true` |
| `LANGCHAIN_ENDPOINT` | LangSmith API 端点 | `https://api.smith.langchain.com` |
| `LANGCHAIN_PROJECT` | 项目名称（用于组织追踪数据） | `my-weather-agent` |

### 第三步：验证配置

运行测试脚本：

```bash
python3 test_agent.py
```

如果配置正确，你会看到类似输出：

```
✅ LangSmith 追踪已启用
📊 项目：my-weather-agent
```

## 查看监控数据

### 访问 LangSmith 控制台

1. 访问 [https://smith.langchain.com](https://smith.langchain.com)
2. 在左侧菜单选择 "Projects"
3. 找到并点击你的项目 `my-weather-agent`

### 监控界面功能

#### 1. Runs（运行记录）

查看每次查询的详细信息：

```
📋 每次运行包含：
- 用户输入
- Agent 思考过程
- 工具调用记录
- 最终回答
- 执行时间
- Token 使用量
```

#### 2. Traces（追踪链）

查看完整的执行链路：

```
🔗 追踪链结构：
Input
  ↓
Agent (思考)
  ↓
Tool Call (工具调用)
  ↓
Tool Result (工具结果)
  ↓
Agent (总结)
  ↓
Output (最终回答)
```

#### 3. Performance（性能指标）

查看性能数据：

```
📊 性能指标：
- 平均响应时间
- Token 使用量
- 成本估算
- 成功率
- 错误率
```

#### 4. Feedback（质量反馈）

手动标注回答质量：

```
🎯 质量评估：
- 好的回答 ✅
- 需要改进 ⚠️
- 错误的回答 ❌
```

## 高级功能

### 1. 自定义标签

在代码中添加标签，便于过滤和搜索：

```python
from langchain_core.tracers import LangChainTracer

tracer = LangChainTracer(
    project_name="my-weather-agent",
    tags=["production", "v1.0"]
)
```

### 2. 元数据追踪

添加自定义元数据：

```python
from langchain_core.callbacks import get_openai_callback

with get_openai_callback() as cb:
    result = agent.query("北京天气怎么样")
    print(f"Token 使用: {cb.total_tokens}")
    print(f"成本: ${cb.total_cost}")
```

### 3. 批量评估

使用 LangSmith 的评估功能：

```python
from langsmith import Client

client = Client()

# 创建评估数据集
dataset = client.create_dataset(
    name="weather-qa-dataset",
    description="天气问答评估数据集"
)

# 添加评估样本
client.create_example(
    inputs={"question": "北京天气怎么样？"},
    outputs={"answer": "北京当前天气：晴，温度26°C"},
    dataset_id=dataset.id
)
```

## 常见问题

### Q1: LangSmith 追踪不生效？

**检查清单：**

1. ✅ 确认 `.env` 文件配置正确
2. ✅ 确认 API Key 有效
3. ✅ 确认网络连接正常
4. ✅ 确认 `LANGCHAIN_TRACING_V2=true`

**调试方法：**

```python
import os
print(f"LANGCHAIN_API_KEY: {os.getenv('LANGCHAIN_API_KEY')}")
print(f"LANGCHAIN_TRACING_V2: {os.getenv('LANGCHAIN_TRACING_V2')}")
```

### Q2: 如何禁用 LangSmith 追踪？

**方法一：修改环境变量**

```bash
LANGCHAIN_TRACING_V2=false
```

**方法二：代码中禁用**

```python
import os
os.environ["LANGCHAIN_TRACING_V2"] = "false"
```

### Q3: LangSmith 免费额度是多少？

- **免费计划**：每月 10,000 次追踪
- **付费计划**：按需扩展

### Q4: 如何删除追踪数据？

1. 访问 LangSmith 控制台
2. 选择项目
3. 点击 "Settings"
4. 选择 "Delete Project"

## 最佳实践

### 1. 环境隔离

为不同环境使用不同的项目名称：

```bash
# 开发环境
LANGCHAIN_PROJECT=my-weather-agent-dev

# 测试环境
LANGCHAIN_PROJECT=my-weather-agent-test

# 生产环境
LANGCHAIN_PROJECT=my-weather-agent-prod
```

### 2. 版本标签

为不同版本添加标签：

```python
tags = ["v1.0", "production"]
```

### 3. 定期清理

定期清理旧的追踪数据，保持界面整洁。

### 4. 质量评估

定期标注回答质量，持续改进 Agent。

## 监控指标说明

### 关键指标

| 指标 | 说明 | 目标值 |
|------|------|--------|
| **响应时间** | 单次查询的平均响应时间 | < 3s |
| **Token 使用** | 每次查询的平均 Token 数 | < 1000 |
| **成功率** | 成功回答的比例 | > 95% |
| **工具调用率** | 调用工具的查询比例 | 根据需求 |
| **成本** | 每次查询的平均成本 | < $0.01 |

### 性能优化建议

1. **减少 Token 使用**：
   - 优化提示词
   - 限制上下文长度
   - 使用更高效的模型

2. **提高响应速度**：
   - 使用缓存
   - 并行调用工具
   - 优化 RAG 检索

3. **降低成本**：
   - 选择合适的模型
   - 限制输出长度
   - 使用批处理

## 总结

LangSmith 是开发和调试 LLM 应用的强大工具，通过合理配置和使用，可以：

- 🎯 快速定位问题
- 📈 持续优化性能
- 💰 控制成本
- 📊 提升质量

开始使用 LangSmith，让你的 Agent 更加可靠和高效！

## 相关资源

- [LangSmith 官方文档](https://docs.smith.langchain.com/)
- [LangChain 文档](https://python.langchain.com/)
- [DeepSeek API 文档](https://platform.deepseek.com/api-docs/)