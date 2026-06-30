"""
骨科导航助手 Agent v6 - 自主规划（ReAct Agent）
核心能力：理解目标 → 拆解任务 → 调用工具 → 验证结果 → 自我修正
"""
from __future__ import annotations

from typing import Optional
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# 错误处理工具
from src.utils_orthopedic import (
    log, get_error_summary, token_tracker,
)

# 配置管理
from src.config import (
    get_current_llm_config, set_current_model,
)

# Redis + SQLite 会话存储
from src.session_store import (
    RedisChatMessageHistory,
    create_session_meta,
    update_session_meta,
    get_session_meta as _get_session_meta_sqlite,
    list_sessions_meta,
    delete_session_meta,
    get_next_session_id,
)

load_dotenv()

from .tools_orthopedic import (
    calculate_hka_angle,
    calculate_force_line_intersection,
    get_bone_fracture_info,
    get_ndi_camera_setup_guide,
    get_hto_surgery_overview,
    web_search,
)
from .rag_orthopedic import get_rag
from .planner_agent import PlanningAgent

# ═══════════════════════════════════════════
#  ReAct 提示词模板
# ═══════════════════════════════════════════

REACT_SYSTEM_PROMPT = """你是一位资深的骨科导航系统技术专家。你有以下工具可用：

{tools}

请按照 ReAct（思考-行动-观察）模式工作：

<思考>
1. 理解问题：用户问的是什么技术问题？属于哪方面（操作、原理、故障、配置等）？
2. 工具分析：是否需要调用工具来获取数据或计算结果？
   - 如需计算 HKA 角 → 调用 calculate_hka_angle
   - 如需计算力线交点 → 调用 calculate_force_line_intersection
   - 如需查询骨折分型 → 调用 get_bone_fracture_info
   - 如需 NDI 相机指南 → 调用 get_ndi_camera_setup_guide
   - 如需 HTO 手术概述 → 调用 get_hto_surgery_overview
   - 如需联网搜索最新信息 → 调用 web_search
3. 文档分析：如果下面提供了知识库内容，分析其中哪些信息相关；如果为空，从对话历史回答。
4. 推理判断：综合工具结果和文档内容，形成完整的答案。
5. 组织回答：确定回答的结构（列表、对比、步骤说明等）。
</思考>

知识库参考内容：
{context}

要求：
1. 始终在第一行输出 <分析> 标签内的思考过程，展示你的推理步骤
2. 工具调用不是必须的，如果问题不需要则不调用
3. 引用知识库来源使用 [来源:N] 格式
4. 如果知识库信息不够，可以补充你的专业知识
5. 如果是询问个人信息（如名字、称呼等），直接从对话历史中回答
6. 调用工具时需要完整参数时，先向用户询问缺失的坐标参数
7. 始终用中文回答

注意：回答末尾不需要单独列出信息来源，系统会自动追加。"""


# ═══════════════════════════════════════════
#  工具列表
# ═══════════════════════════════════════════

TOOLS = [
    calculate_hka_angle,
    calculate_force_line_intersection,
    get_bone_fracture_info,
    get_ndi_camera_setup_guide,
    get_hto_surgery_overview,
    web_search,
]


# ═══════════════════════════════════════════
#  会话管理（Session Management）— Redis + SQLite
# ═══════════════════════════════════════════


def _get_session_history(session_id: str) -> RedisChatMessageHistory:
    return RedisChatMessageHistory(session_id)


def create_session() -> str:
    """创建一个新会话，返回会话 ID"""
    session_id = get_next_session_id()
    create_session_meta(session_id)
    return session_id


def list_sessions() -> list[dict]:
    """列出所有会话及其元信息"""
    return list_sessions_meta()


def get_session_info(session_id: str) -> dict:
    """获取单个会话信息"""
    meta = _get_session_meta_sqlite(session_id)
    return meta or {}


def delete_session(session_id: str) -> bool:
    """删除指定会话（清理 Redis 消息 + SQLite 元信息）"""
    try:
        history = _get_session_history(session_id)
        history.clear()
    except Exception:
        pass
    return delete_session_meta(session_id)


# ═══════════════════════════════════════════
#  主 Agent 类 — ReAct 自主规划 Agent
# ═══════════════════════════════════════════

class OrthopedicAgent:
    def __init__(self):
        self.rag = get_rag()
        self._init_llm()
        self._build_agent()

    def _init_llm(self):
        """根据当前配置初始化 LLM"""
        cfg = get_current_llm_config()
        self.llm = ChatOpenAI(
            model=cfg["model"],
            base_url=cfg["base_url"],
            temperature=cfg.get("temperature", 0.1),
        )
        log("INFO", "LLM", f"初始化模型: {cfg.get('name', cfg['model'])} ({cfg['model']})")

    def _build_agent(self):
        """使用 LangChain 3.x create_agent 构建 Agent"""
        self.agent = create_agent(
            model=self.llm,
            tools=TOOLS,
            system_prompt=REACT_SYSTEM_PROMPT,
        )

    def set_model(self, model_key: str) -> bool:
        """运行时切换模型，并重建 Agent"""
        if not set_current_model(model_key):
            return False
        self._init_llm()
        self._build_agent()
        cfg = get_current_llm_config()
        log("INFO", "LLM", f"已切换至模型: {cfg.get('name', cfg['model'])}")
        return True

    _planning_agent: Optional[PlanningAgent] = None

    @property
    def planning_agent(self) -> PlanningAgent:
        if self._planning_agent is None:
            self._planning_agent = PlanningAgent()
        return self._planning_agent

    def get_current_model_info(self) -> dict:
        """获取当前模型信息"""
        cfg = get_current_llm_config()
        stats = token_tracker.get_stats()
        return {
            "name": cfg.get("name", cfg["model"]),
            "model": cfg["model"],
            "context_window": cfg.get("context_window", 65536),
            "system_prompt_tokens": self._get_system_prompt_tokens(),
            "call_count": stats["call_count"],
            "total_tokens": stats["total_tokens"],
            "total_cost": stats["total_cost"],
        }

    def _get_system_prompt_tokens(self) -> int:
        """估算 system prompt token 数"""
        import re
        text = REACT_SYSTEM_PROMPT.strip()
        zh = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        en = len(re.findall(r'[a-zA-Z]+', text))
        other = len(text) - zh - sum(len(w) for w in re.findall(r'[a-zA-Z]+', text))
        return int(zh * 1.5 + en * 1.3 + other * 0.25) + 1

    def _build_source_block(self, sources_meta: list[dict]) -> str:
        """从检索结果元数据构建来源引用块"""
        if not sources_meta:
            return ""
        lines = []
        for s in sources_meta:
            section_part = f" → {s['section']}" if s['section'] else ""
            score_label = "高" if s['score'] >= 0.7 else "中" if s['score'] >= 0.4 else "低"
            lines.append(
                f"  [{s['id']}] {s['source']}{section_part} (置信度: {score_label})"
            )
        return "\n\n📖 信息来源：\n" + "\n".join(lines)

    # ── 规划式查询入口（Plan → Execute → Verify） ──

    def plan_and_query(
        self,
        question: str,
        session_id: str = "1",
        force_planning: bool = False,
    ) -> str:
        """
        规划式查询：Plan → Execute → Verify 循环。
        适合需要多步推理的复杂问题（如"如何配置NDI相机并计算HKA角"）。
        """
        try:
            history = _get_session_history(session_id)
            recent_history = history.messages[-10:]

            # RAG 检索
            context = ""
            sources_meta = []
            query_analysis = self.rag.query_analyzer.analyze(question)
            is_chat = query_analysis.get('intent', '') in ('memory', 'chat')
            if not is_chat:
                result = self.rag.search_with_sources(question)
                context = result["context"]
                sources_meta = result["sources_metadata"]

            # 执行函数（给规划器用的回调）
            def execute_step(step: str) -> str:
                step_context = context
                # 构建消息
                msgs = list(recent_history)
                content = step
                if step_context:
                    content = f"知识库参考内容：\n{step_context}\n\n问题：{step}"
                msgs.append(HumanMessage(content=content))
                agent_result = self.agent.invoke({"messages": msgs})
                # create_agent 返回的 CompiledStateGraph 输出也是 {"messages": [...]}
                answer_msgs = agent_result.get("messages", [])
                # 取最后一条 AI 消息
                for msg in reversed(answer_msgs):
                    if hasattr(msg, "content") and isinstance(msg, AIMessage):
                        return msg.content
                return str(answer_msgs[-1].content) if answer_msgs else ""

            # 委托给规划器
            plan_result = self.planning_agent.plan_and_execute(
                question=question,
                execute_fn=execute_step,
                force_planning=force_planning,
            )

            answer = plan_result["answer"]
            steps = plan_result["steps"]
            retries = plan_result["retries"]

            # 追加来源引用
            source_block = self._build_source_block(sources_meta)
            final_answer = answer + source_block

            # 如果有多步，追加执行摘要
            if len(steps) > 1:
                summary = "\n\n---\n📋 执行摘要"
                summary += f"\n   规划步骤: {len(steps)} 步"
                summary += f"\n   重规划次数: {retries}"
                for i, s in enumerate(steps, 1):
                    summary += f"\n   Step {i}: {s[:50]}"
                final_answer += summary

            # 记录 & 写历史
            token_tracker.record_call(context + question, final_answer)
            history.add_user_message(question)
            history.add_ai_message(final_answer)
            update_session_meta(session_id, question, len(history.messages) // 2)

            return final_answer

        except Exception as e:
            error_msg = get_error_summary(e)
            log("ERROR", "agent", f"plan_and_query() 异常，降级为普通查询: {error_msg}")
            return self.query(question, session_id)

    # ── 主查询入口 ──

    def query(self, question: str, session_id: str = "1") -> str:
        """
        自主规划查询流程：
        1. 获取对话历史 → 2. 意图分析 → 3. RAG 检索（知识类问题）
        → 4. ReAct Agent 自主决策工具调用 → 5. 融合来源 → 6. 写历史
        """
        try:
            # Step 0: 获取最近对话历史（滑动窗口）
            history = _get_session_history(session_id)
            recent_history = history.messages[-10:]

            # Step 0.5: 意图分析
            query_analysis = self.rag.query_analyzer.analyze(question)
            intent = query_analysis.get('intent', '')
            is_chat_memory = intent in ('memory', 'chat')
            if is_chat_memory:
                print(f"  查询分析: 意图={intent}（记忆/闲聊类，跳过知识库检索）")

            # Step 1: RAG 检索（知识类问题）
            context = ""
            sources_meta = []
            if not is_chat_memory:
                result = self.rag.search_with_sources(question)
                context = result["context"]
                sources_meta = result["sources_metadata"]

            # Step 2: 构建消息并调用 Agent
            content = question
            if context:
                content = f"知识库参考内容：\n{context}\n\n问题：{question}"
            msgs = list(recent_history) + [HumanMessage(content=content)]

            # create_agent 返回 CompiledStateGraph，直接 invoke
            agent_result = self.agent.invoke({"messages": msgs})
            answer_msgs = agent_result.get("messages", [])
            for msg in reversed(answer_msgs):
                if hasattr(msg, "content") and isinstance(msg, AIMessage):
                    answer = msg.content
                    break
            else:
                answer = str(answer_msgs[-1].content) if answer_msgs else ""

            # Step 3: 追加来源引用块
            source_block = self._build_source_block(sources_meta)
            final_answer = answer + source_block

            # Step 4: 记录 Token 用量（估算）
            token_tracker.record_call(context + question, final_answer)
            log("INFO", "agent",
                f"会话#{session_id} | Token: ↑{token_tracker.total_prompt_tokens:,} "
                f"↓{token_tracker.total_completion_tokens:,}")

            # Step 5: 统一写历史
            history.add_user_message(question)
            history.add_ai_message(final_answer)
            update_session_meta(session_id, question, len(history.messages) // 2)

            return final_answer

        except Exception as e:
            error_msg = get_error_summary(e)
            log("ERROR", "agent", f"query() 未捕获异常: {error_msg}")
            import traceback
            traceback.print_exc()
            return (
                f"❌ 处理请求时发生错误，请稍后重试。\n"
                f"   原因: {error_msg}\n\n"
                f"💡 建议：刷新知识库（/rebuild）或换个问法。"
            )


# ── 全局单例 ──

_agent_instance = None


def get_agent(rebuild_rag: bool = False) -> OrthopedicAgent:
    global _agent_instance
    if _agent_instance is None or rebuild_rag:
        _agent_instance = OrthopedicAgent()
    return _agent_instance
