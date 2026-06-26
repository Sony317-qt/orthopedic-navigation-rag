"""
骨科导航助手 Agent v5 - RAG 自动检索 + 工具调用需用户确认 + 多会话记忆管理 + 错误降级
"""
from __future__ import annotations # 启用类型提示

from typing import Optional
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder 
from langchain_core.output_parsers import StrOutputParser 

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

load_dotenv() # 加载环境变量

from .tools_orthopedic import (
    calculate_hka_angle,
    calculate_force_line_intersection,
    get_bone_fracture_info,
    get_ndi_camera_setup_guide,
    get_hto_surgery_overview,
)
from .rag_orthopedic import get_rag


# ── 联网搜索 ──

def _web_search(query: str) -> str:
    """执行联网搜索（内部函数，调用前先问用户）"""
    try:
        import urllib.parse, urllib.request, re
        encoded = urllib.parse.quote(query)
        url = f"https://html.duckduckgo.com/html/?q={encoded}"
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
        })
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        snippets = re.findall(
            r'<a[^>]*class="result__a"[^>]*>(.*?)</a>.*?<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
            html, re.DOTALL
        )
        if not snippets:
            return "未找到相关搜索结果"
        results = []
        for i, (title, snippet) in enumerate(snippets[:5]):
            title_clean = re.sub(r'<[^>]+>', '', title).strip()
            snippet_clean = re.sub(r'<[^>]+>', '', snippet).strip()
            results.append(f"{i+1}. {title_clean}\n   {snippet_clean}")
        return "\n\n".join(results)
    except Exception as e:
        return f"联网搜索失败: {e}"


TOOL_DESCRIPTIONS = {
    "calculate_hka": "计算 HKA（髋-膝-踝）角，需要股骨机械轴和胫骨机械轴的角度",
    "force_line": "计算下肢力线(HA)与胫骨平台线(LM)的交点位置和百分比",
    "bone_fracture": "查询特定骨折类型的分型信息（如股骨颈骨折 Garden 分型）",
    "ndi_guide": "获取 NDI Polaris 光学追踪相机的连接与配置指南",
    "hto_overview": "获取 HTO（高位胫骨截骨）手术概述",
    "web_search": "联网搜索实时信息（补充知识库之外的最新信息）",
}


# ═══════════════════════════════════════════
#  会话管理（Session Management）— Redis + SQLite
# ═══════════════════════════════════════════


def _get_session_history(session_id: str) -> RedisChatMessageHistory:
    """
    获取指定会话的历史记录对象（Redis 自动创建）。
    返回 RedisChatMessageHistory，读写自动同步到 Redis。
    """
    return RedisChatMessageHistory(session_id)


def create_session() -> str:
    """创建一个新会话，返回会话 ID（ID 持久化到 SQLite，重启不重置）"""
    session_id = get_next_session_id()
    create_session_meta(session_id)
    return session_id


def list_sessions() -> list[dict]:
    """列出所有会话及其元信息（从 SQLite 读取）"""
    return list_sessions_meta()


def get_session_info(session_id: str) -> dict:
    """获取单个会话信息（从 SQLite 读取）"""
    meta = _get_session_meta_sqlite(session_id)
    return meta or {}


def delete_session(session_id: str) -> bool:
    """删除指定会话（清理 Redis 消息 + SQLite 元信息）"""
    # 清理 Redis 中的消息
    try:
        history = _get_session_history(session_id)
        history.clear()
    except Exception:
        pass
    # 删除 SQLite 元信息
    return delete_session_meta(session_id)


# ═══════════════════════════════════════════
#  主 Agent 类
# ═══════════════════════════════════════════

class OrthopedicAgent:
    def __init__(self):
        self._init_llm()
        self.rag = get_rag()

        # 构建带历史占位符的提示模板
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一位资深的骨科导航系统技术专家。根据下方文档内容回答用户问题。

要求：
1. 先理解文档内容，用自己的话重新组织回答，不要大段照抄
2. 用分类、列表、对比等结构让回答清晰
3. **引用来源时，使用 [来源:N] 格式**（如 [来源:1] 表示引用第一份文档）
4. 如果文档信息不够，可以补充你的专业知识

注意：回答末尾不需要单独列出信息来源，系统会自动追加。"""),
            MessagesPlaceholder(variable_name="history"),
            ("user", "文档内容：\n{context}\n\n问题：{question}")
        ])

        # 基础链（无状态 LLM 调用，历史由 query() 统一管理）
        self.base_chain = self.prompt | self.llm | StrOutputParser()

    def _init_llm(self):
        """根据当前配置初始化 LLM"""
        cfg = get_current_llm_config()
        self.llm = ChatOpenAI(
            model=cfg["model"],
            base_url=cfg["base_url"],
            temperature=cfg.get("temperature", 0.1),
        )
        log("INFO", "LLM", f"初始化模型: {cfg.get('name', cfg['model'])} ({cfg['model']})")
    
    def set_model(self, model_key: str) -> bool:
        """运行时切换模型"""
        if not set_current_model(model_key):
            return False
        self._init_llm()
        # 重新创建链（使用新的 LLM）
        self.base_chain = self.prompt | self.llm | StrOutputParser()
        cfg = get_current_llm_config()
        log("INFO", "LLM", f"已切换至模型: {cfg.get('name', cfg['model'])}")
        return True
    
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
        """从 prompt 模板中提取系统提示词并估算 token 数"""
        for msg in self.prompt.messages:
            if hasattr(msg, "prompt") and hasattr(msg.prompt, "template"):
                template = msg.prompt.template
                if "系统" in template or "资深" in template:
                    text = template.strip()
                    import re
                    zh = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
                    en = len(re.findall(r'[a-zA-Z]+', text))
                    other = len(text) - zh - sum(len(w) for w in re.findall(r'[a-zA-Z]+', text))
                    return int(zh * 1.5 + en * 1.3 + other * 0.25) + 1
        return 0

    # ── RAG 知识查询（带会话记忆 + 来源溯源 + 错误重试） ──

    def _knowledge_query(self, question: str, history_messages: list = None) -> tuple:
        """
        知识蒸馏式 RAG 回答（带自动重试）。
        注意：不写历史，历史由 query() 统一管理。
        返回: (llm_answer_text, sources_metadata_list)
        检索失败时返回 ("", [])
        """
        # 用 search_with_sources 同时获取格式化的上下文 + 结构化来源元数据
        result = self.rag.search_with_sources(question)
        context = result["context"]
        sources_metadata = result["sources_metadata"]
        if not context:
            return ("", sources_metadata)

        # 带重试的 LLM 调用（传入历史，但不自动写历史）
        llm_answer = self._call_llm_with_retry(context, question, history_messages)
        return (llm_answer, sources_metadata)

    def _call_llm_with_retry(self, context: str, question: str, history_messages: list = None) -> str:
        """调用 LLM（无自动写历史副作用），history_messages 由 query() 传入"""
        if history_messages is None:
            history_messages = []
        for attempt in range(3):
            try:
                result = self.base_chain.invoke(
                    {"context": context, "question": question, "history": history_messages},
                )
                if result:
                    # 估算并记录 Token 用量
                    prompt_text = f"{context}\n\n问题：{question}"
                    token_tracker.record_call(prompt_text, result)
                    return result
            except Exception as e:
                error_summary = get_error_summary(e)
                if attempt < 2:
                    wait = 2 ** attempt
                    log("RETRY", "LLM",
                        f"第 {attempt + 1} 次失败，{wait}s 后重试: {error_summary}")
                    import time
                    time.sleep(wait)
                else:
                    log("ERROR", "LLM", f"3 次调用均失败: {error_summary}")
        
        log("DEGRADE", "LLM", "LLM 不可用，返回原始检索片段")
        return f"[LLM 暂时不可用，以下为知识库原始检索结果]\n\n{context}"

    # ── 工具调用确认 ──

    def _ask_confirm(self, tool_name: str, description: str, param_hint: str = "") -> bool:
        """询问用户是否要调用某个工具"""
        msg = f"\n🔧 是否需要调用「{tool_name}」？"
        if description:
            msg += f"\n   说明：{description}"
        if param_hint:
            msg += f"\n   参数：{param_hint}"
        msg += "\n   输入 y 确认调用，直接回车跳过："

        try:
            from prompt_toolkit import prompt as pt_prompt
            answer = pt_prompt(msg).strip().lower()
        except ImportError:
            answer = input(msg).strip().lower()

        return answer in ("y", "yes", "是", "确认")

    def _try_call_tool(self, question: str) -> Optional[str]:
        """根据问题判断是否需要调用工具，如需则询问用户"""
        q = question.lower()

        # ── 骨折分型 ──
        fracture_keywords = ["骨折", "分型", "garden", "schatzker", "lauge-hansen"]
        if any(kw in q for kw in fracture_keywords):
            if self._ask_confirm("查询骨折分型", TOOL_DESCRIPTIONS["bone_fracture"]):
                try:
                    return get_bone_fracture_info.invoke({"fracture_type": question})
                except Exception as e:
                    log("ERROR", "tool", f"骨折分型查询失败: {get_error_summary(e)}")
                    return "⚠️ 骨折分型查询暂时不可用，请稍后重试。"

        # ── HKA 角计算 ──
        if "hka" in q or ("计算" in q and ("角" in q or "角度" in q)):
            if self._ask_confirm("HKA 角计算", TOOL_DESCRIPTIONS["calculate_hka"],
                                  "需要提供股骨机械轴和胫骨机械轴的夹角"):
                try:
                    return calculate_hka_angle.invoke({"hip_angle": 0, "knee_angle": 0})
                except Exception as e:
                    log("ERROR", "tool", f"HKA 角计算失败: {get_error_summary(e)}")
                    return "⚠️ HKA 角计算暂时不可用，请稍后重试。"

        # ── NDI 相机 ──
        ndi_keywords = ["ndi", "相机", "polaris", "vega", "光学", "连接", "rom"]
        if any(kw in q for kw in ndi_keywords):
            if self._ask_confirm("NDI 相机配置指南", TOOL_DESCRIPTIONS["ndi_guide"]):
                try:
                    return get_ndi_camera_setup_guide.invoke({})
                except Exception as e:
                    log("ERROR", "tool", f"NDI 指南获取失败: {get_error_summary(e)}")
                    return "⚠️ NDI 配置指南暂时不可用，请稍后重试。"

        # ── HTO 概述 ──
        if "hto" in q and ("手术" in q or "流程" in q or "概述" in q or "是什么" in q):
            if self._ask_confirm("HTO 手术概述", TOOL_DESCRIPTIONS["hto_overview"]):
                try:
                    return get_hto_surgery_overview.invoke({})
                except Exception as e:
                    log("ERROR", "tool", f"HTO 概述失败: {get_error_summary(e)}")
                    return "⚠️ HTO 手术概述暂时不可用，请稍后重试。"

        # ── 力线计算 ──
        force_keywords = ["力线", "交点", "百分比", "胫骨平台线", "ha", "lm"]
        if any(kw in q for kw in force_keywords):
            if self._ask_confirm("力线交点计算", TOOL_DESCRIPTIONS["force_line"]):
                try:
                    # 让用户输入实际坐标
                    print("\n📐 请输入下肢力线(HA)和胫骨平台线(LM)的坐标：")
                    try:
                        ha_s = input("  HA 起点 (x,y) 如 0,0：").strip()
                        ha_e = input("  HA 终点 (x,y) 如 1,1：").strip()
                        lm_s = input("  LM 起点 (x,y) 如 0,1：").strip()
                        lm_e = input("  LM 终点 (x,y) 如 1,0：").strip()
                        def _parse_pair(s):
                            parts = s.split(",")
                            return [float(parts[0]), float(parts[1])]
                        return calculate_force_line_intersection.invoke({
                            "ha_start": _parse_pair(ha_s),
                            "ha_end": _parse_pair(ha_e),
                            "lm_start": _parse_pair(lm_s),
                            "lm_end": _parse_pair(lm_e),
                        })
                    except (ValueError, IndexError):
                        return ("⚠️ 坐标格式错误，请使用逗号分隔格式，如：0,0\n"
                                "也可直接描述情况，换种问法试试。")
                except Exception as e:
                    log("ERROR", "tool", f"力线计算失败: {get_error_summary(e)}")
                    return "⚠️ 力线计算暂时不可用，请稍后重试。"

        # ── 联网搜索 ──
        web_keywords = ["最新", "实时", "搜索", "查一下", "查一查", "2025", "2026",
                        "趋势", "新闻", "对比", "区别"]
        if any(kw in q for kw in web_keywords):
            if self._ask_confirm("联网搜索", TOOL_DESCRIPTIONS["web_search"],
                                  f'搜索词: "{question[:50]}"'):
                try:
                    return _web_search(question)
                except Exception as e:
                    log("ERROR", "tool", f"联网搜索失败: {get_error_summary(e)}")
                    return "⚠️ 联网搜索暂时不可用，请稍后重试。"

        return None

    # ── 主查询入口（带全局错误兜底） ──

    def query(self, question: str, session_id: str = "1") -> str:
        """
        查询流程：
        1. 先用 RAG 检索知识库回答
        2. 如果用户问题涉及工具调用，询问后再执行
        3. 工具结果 + RAG 结果融合输出
        4. 回答最后追加结构化来源引用块
        5. 统一写入会话历史（避免自动记录导致的混乱）
        """
        try:
            # Step 0: 取最近 5 轮对话历史（滑动窗口，避免上下文爆炸）
            history = _get_session_history(session_id)
            recent_history = history.messages[-10:]  # 5 轮 = 10 条消息（5问5答）

            # Step 1: RAG 检索（传入历史但不会自动写历史）
            kb_answer, sources_meta = self._knowledge_query(question, recent_history)

            # Step 2: 检查是否需要调工具
            tool_result = self._try_call_tool(question)

            # Step 3: 构造来源引用块
            source_block = ""
            if sources_meta:
                lines = []
                for s in sources_meta:
                    section_part = f" → {s['section']}" if s['section'] else ""
                    score_label = "高" if s['score'] >= 0.7 else "中" if s['score'] >= 0.4 else "低"
                    source_line = (
                        f"  [{s['id']}] {s['source']}{section_part}"
                        f" (置信度: {score_label})"
                    )
                    lines.append(source_line)
                source_block = "\n📖 信息来源：\n" + "\n".join(lines)

            # Step 4: 融合最终答案（所有分支统一处理）
            if kb_answer and tool_result:
                final = f"{kb_answer}\n\n---\n📎 补充信息：\n{tool_result}{source_block}"
            elif tool_result:
                final = tool_result + (source_block if kb_answer else "")
            elif kb_answer:
                final = kb_answer + source_block
            else:
                final = "抱歉，知识库中没有找到相关信息，你可以换个问法试试。"

            # Step 5: 统一写历史（唯一入口）
            history.add_user_message(question)
            history.add_ai_message(final)

            # 更新会话元数据到 SQLite
            update_session_meta(session_id, question, len(history.messages) // 2)

            return final

        except Exception as e:
            # 全局兜底：任何未捕获的异常都从这里返回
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
