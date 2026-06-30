"""
骨科导航规划器 — LangGraph StateGraph 实现 Plan→Execute→Verify 循环
核心能力：理解目标 → 拆解任务 → 调用工具 → 验证结果 → 自我修正
"""
from __future__ import annotations

import json
import re
from typing import List, Optional, TypedDict, Literal

from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver

from src.utils_orthopedic import log, get_error_summary
from src.config import get_current_llm_config
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


# ═══════════════════════════════════════════
#  提示词模板
# ═══════════════════════════════════════════

PLANNER_PROMPT = """你是一位骨科导航手术专家。你需要将一个复杂问题拆解为可执行的子步骤。

原始问题：{question}

要求：
1. 将问题拆解为 2-5 个独立的子步骤，每个步骤是一个可以直接执行的子问题
2. 步骤之间要有逻辑顺序（前一步的结果可能被后一步使用）
3. 每个步骤用一句话描述
4. 如果问题很简单（只需检索或只需计算），返回单个步骤即可
5. 输出格式为 JSON 数组：
```json
[
  "第一步：...",
  "第二步：...",
  "第三步：..."
]
```

只输出 JSON，不要其他内容。"""


VERIFIER_PROMPT = """你是一位骨科导航手术专家。请验证以下回答是否完整解决了用户的原始问题。

原始问题：{question}

生成的回答：
{answer}

请检查：
1. 是否所有子问题都得到了回答？
2. 是否有遗漏的关键信息？
3. 回答是否准确？

如果完整，输出：{{"complete": true, "missing": ""}}
如果不完整，输出：{{"complete": false, "missing": "描述缺少了什么"}}

只输出 JSON，不要其他内容。"""


COMPLEXITY_PROMPT = """判断以下问题是否需要多步骤规划才能回答。

问题：{question}

判断标准（满足任一即需要规划）：
- 问题同时涉及多个不同领域（如既问手术流程又问设备配置）
- 问题需要先检索信息，再基于检索结果进行计算或推理
- 问题包含多个子问题（如"xxx和xxx分别是什么？怎么配置？"）
- 问题需要对比多个概念或方案

输出格式：只输出 "plan" 或 "direct"，不要其他内容。"""


# ═══════════════════════════════════════════
#  LangGraph 状态定义
# ═══════════════════════════════════════════

class AgentState(TypedDict):
    """LangGraph 的共享状态"""
    question: str                    # 用户原始问题
    steps: List[str]                 # 规划出的子步骤列表
    current_step_index: int          # 当前执行到第几步
    step_results: List[dict]         # 每步的执行结果 [{"step": str, "answer": str}]
    retries: int                     # 已重规划次数
    max_retries: int                 # 最大重规划次数
    final_answer: str                # 融合后的最终答案
    is_complete: bool                # 是否验证通过


def make_initial_state(question: str, max_retries: int = 3) -> AgentState:
    """创建初始状态"""
    return {
        "question": question,
        "steps": [],
        "current_step_index": 0,
        "step_results": [],
        "retries": 0,
        "max_retries": max_retries,
        "final_answer": "",
        "is_complete": False,
    }


# ═══════════════════════════════════════════
#  LangGraph 节点函数
# ═══════════════════════════════════════════

def _parse_json(text: str) -> dict:
    """从 LLM 输出中提取并解析 JSON（和旧版保持相同逻辑）"""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass
    m = re.search(r'(\[.*?\])', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass
    return {}


def _get_llm():
    """获取当前配置的 LLM 实例（懒加载）"""
    cfg = get_current_llm_config()
    return ChatOpenAI(
        model=cfg["model"],
        base_url=cfg["base_url"],
        temperature=0.1,
    )


def complexity_node(state: AgentState) -> dict:
    """复杂度分析节点：判断是否需要多步规划"""
    llm = _get_llm()
    chain = ChatPromptTemplate.from_messages([
        ("system", COMPLEXITY_PROMPT),
    ]) | llm
    try:
        result = chain.invoke({"question": state["question"]})
        decision = result.content.strip().lower() if hasattr(result, "content") else str(result).strip().lower()
        needs_plan = "plan" in decision
    except Exception as e:
        log("WARN", "planner", f"复杂度分析失败，默认走规划: {get_error_summary(e)}")
        needs_plan = True

    log("INFO", "planner", f"复杂度分析: {'需要规划' if needs_plan else '直接回答'}")
    return {"steps": [] if needs_plan else [state["question"]]}


def plan_node(state: AgentState) -> dict:
    """规划节点：LLM 将问题拆解为子步骤"""
    llm = _get_llm()
    chain = ChatPromptTemplate.from_messages([
        ("system", PLANNER_PROMPT),
    ]) | llm

    try:
        result = chain.invoke({"question": state["question"]})
        text = result.content if hasattr(result, "content") else str(result)
        parsed = _parse_json(text)
        if isinstance(parsed, list):
            steps = parsed
        elif isinstance(parsed, dict):
            for key in ("steps", "plan", "subtasks", "sub_questions"):
                if key in parsed and isinstance(parsed[key], list):
                    steps = parsed[key]
                    break
            else:
                steps = list(parsed.values()) if parsed else []
        else:
            steps = []

        if not steps:
            steps = [state["question"]]

        log("INFO", "planner", f"规划完成: {len(steps)} 步")
        for i, s in enumerate(steps, 1):
            log("INFO", "planner", f"  Step {i}: {s[:80]}")

        return {
            "steps": steps,
            "current_step_index": 0,
        }
    except Exception as e:
        log("ERROR", "planner", f"规划失败: {get_error_summary(e)}")
        return {"steps": [state["question"]]}


def execute_node(state: AgentState) -> dict:
    """
    执行节点：执行当前步骤。
    每个步骤调用一次外部传入的 execute_fn。
    注意：execute_fn 在执行前由 PlanningAgent 注入。
    """
    if not state["steps"]:
        return {"current_step_index": 0}

    idx = state["current_step_index"]
    if idx >= len(state["steps"]):
        return {"current_step_index": idx}

    step = state["steps"][idx]
    log("INFO", "planner", f"执行 Step {idx + 1}/{len(state['steps'])}: {step[:60]}")

    # 获取 execute_fn（由 PlanningAgent 在 compile 时注入到配置中）
    step_answer = execute_node._execute_fn(step) if hasattr(execute_node, "_execute_fn") else f"（未设置执行函数）"

    new_results = list(state["step_results"])
    new_results.append({"step": step, "answer": step_answer})

    return {
        "step_results": new_results,
        "current_step_index": idx + 1,
    }


def verify_node(state: AgentState) -> dict:
    """验证节点：检查执行结果是否完整"""
    # 先融合结果
    merged = _merge_results(state["step_results"], state["question"])

    llm = _get_llm()
    chain = ChatPromptTemplate.from_messages([
        ("system", VERIFIER_PROMPT),
    ]) | llm

    try:
        result = chain.invoke({
            "question": state["question"],
            "answer": merged[-3000:],
        })
        text = result.content if hasattr(result, "content") else str(result)
        parsed = _parse_json(text)
        is_complete = parsed.get("complete", True)
        missing = parsed.get("missing", "")
    except Exception as e:
        log("WARN", "planner", f"验证失败（默认通过）: {get_error_summary(e)}")
        is_complete = True
        missing = ""

    log("INFO", "planner",
        f"验证结果: {'✅ 通过' if is_complete else '❌ 不通过'}"
        + (f" 缺失: {missing[:60]}" if missing else ""))

    return {
        "final_answer": merged,
        "is_complete": is_complete,
    }


def router(state: AgentState) -> Literal["plan", "done", "execute"]:
    """条件边路由器：决定下一步"""
    if state["is_complete"]:
        return "done"

    if state["retries"] < state["max_retries"]:
        log("INFO", "planner",
            f"重规划第 {state['retries'] + 1}/{state['max_retries']} 次")
        return "plan"

    log("WARN", "planner", "达到最大重规划次数，输出当前结果")
    return "done"


def _merge_results(results: List[dict], question: str) -> str:
    """将多步执行结果合并为一段完整回答"""
    if not results:
        return ""
    parts = []
    for i, r in enumerate(results):
        parts.append(f"【步骤 {i + 1}】{r['step']}")
        parts.append(r['answer'])
    merged = "\n\n".join(parts)
    if len(merged) > 4000:
        merged = f"以下是对问题「{question}」的多步回答汇总：\n\n" + results[-1]["answer"]
    return merged


# ═══════════════════════════════════════════
#  PlanningAgent 类（封装 LangGraph）
# ═══════════════════════════════════════════

class PlanningAgent:
    """
    基于 LangGraph StateGraph 的规划 Agent。
    Plan → Execute → Verify 循环，条件边自动路由。

         ┌─────────────────────────────────────┐
         │  START                               │
         │    │                                 │
         │    ▼                                 │
         │  complexity_node (判断是否需规划)      │
         │    │                                 │
         │    ▼                                 │
         │  plan_node (LLM 拆解为子步骤)          │
         │    │                                 │
         │    ▼                                 │
         │  execute_node (逐个执行)               │
         │    │                                 │
         │    ▼                                 │
         │  verify_node (LLM 验证完整性)          │
         │    │                                 │
         │    ├── 通过 ──→ END                   │
         │    └── 不通过 ──→ plan_node (重规划)   │
         └─────────────────────────────────────┘
    """

    def __init__(self):
        self._execute_fn = None  # 由 plan_and_execute 设置
        self._has_complexity = True

    def plan_and_execute(
        self,
        question: str,
        execute_fn,
        force_planning: bool = False,
    ) -> dict:
        """
        规划并执行，返回完整结果。

        Args:
            question: 用户原始问题
            execute_fn: 执行函数，接收一个子问题字符串，返回答案字符串
            force_planning: 是否强制走规划路径

        Returns:
            {"answer": str, "steps": [str], "retries": int}
        """
        # 注入执行函数到 execute_node（LangGraph 节点是无状态的纯函数）
        execute_node._execute_fn = execute_fn

        # 构建图
        builder = StateGraph(AgentState)

        # 添加节点
        if not force_planning:
            builder.add_node("complexity", complexity_node)
        builder.add_node("plan", plan_node)
        builder.add_node("execute", execute_node)
        builder.add_node("verify", verify_node)

        # 连接边
        if not force_planning:
            builder.add_edge(START, "complexity")
            # complexity 输出空 steps → 需要规划，走 plan
            # complexity 输出非空 steps → 直接执行，走 execute
            builder.add_conditional_edges(
                "complexity",
                lambda s: "plan" if len(s.get("steps", [])) == 0 else "execute",
                {"plan": "plan", "execute": "execute"},
            )
        else:
            builder.add_edge(START, "plan")

        builder.add_edge("plan", "execute")
        builder.add_edge("execute", "verify")
        builder.add_conditional_edges(
            "verify",
            router,
            {"plan": "plan", "done": END},
        )

        # 编译图
        graph = builder.compile()

        # 执行
        initial = make_initial_state(question)
        result = graph.invoke(initial)

        steps = result.get("steps", [question])
        retries = result.get("retries", 0)
        final_answer = result.get("final_answer", "")

        return {
            "answer": final_answer,
            "steps": steps,
            "retries": retries,
        }

