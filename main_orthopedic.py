#!/usr/bin/env python3
"""
骨科导航助手 Agent - CLI 入口
基于 HTO 导航系统文档知识库的技术问答助手
支持多会话管理 + 用户反馈闭环
"""
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils_orthopedic import (
    load_env_file, validate_api_keys, print_welcome_message,
    FeedbackStore,
)
from src.agent_orthopedic import (
    get_agent,
    create_session,
    list_sessions,
    delete_session,
)

# 全局输入历史（支持上下键翻查）
_input_history: list = []

# 是否启用规划模式
_planning_mode: bool = True  # 默认开启（自动判断是否需要规划）


def get_input(prompt: str) -> str:
    """获取用户输入（支持中文退格删除 + 上下键历史）"""
    try:
        from prompt_toolkit import prompt as pt_prompt
        from prompt_toolkit.history import InMemoryHistory
        hist = InMemoryHistory()
        for item in _input_history:
            hist.append_string(item)
        return pt_prompt(prompt, history=hist)
    except ImportError:
        return input(prompt)


def stream_print(text: str, delay: float = 0.02):
    """流式输出效果：逐字符打印"""
    if not text:
        return
    for char in text:
        print(char, end="", flush=True)
        time.sleep(delay)
    print()


def print_sessions_table():
    """打印会话列表"""
    sessions = list_sessions()
    if not sessions:
        print("  暂无会话")
        return

    print(f"  {'ID':<4} {'创建时间':<14} {'对话数':<8} {'首条问题':<20}")
    print(f"  {'─'*4} {'─'*14} {'─'*8} {'─'*20}")
    for s in sessions:
        print(f"  {s['id']:<4} {s['created_at']:<14} {s['count']:<8} {s['first_question'][:20]:<20}")


def show_help():
    """显示帮助信息"""
    print("""
📖 可用命令：
  /help 或 /h      - 显示帮助信息
  /list 或 /ls     - 列出所有会话
  /new             - 创建新会话
  /switch <ID>     - 切换到指定会话
  /delete <ID>     - 删除指定会话
  /current 或 /cur - 查看当前会话信息
  /rebuild         - 重新加载知识库
  /status          - 查看系统状态 + Token 统计
  /token           - Token 使用统计详情
  /model [key]     - 查看/切换模型（/model list 查看所有）
  /prompt          - 查看当前系统提示词
  /plan            - 切换规划模式（自动/强制/关闭）
  /feedback        - 查看反馈统计
  /feedback list   - 查看最近反馈记录
  /quit 或 /exit   - 退出程序

💡 每次回答后可以输入 👍 或 👎 反馈答案质量。
""")


def show_status(agent, current_session: str):
    """显示系统状态"""
    from src.agent_orthopedic import get_session_info
    from src.utils_orthopedic import degradation, token_tracker

    info = get_session_info(current_session)
    model_info = agent.get_current_model_info()
    
    print(f"\n📍 当前会话：#{current_session}")
    print(f"  创建时间：{info.get('created_at', '')}")
    print(f"  对话数：{info.get('count', 0)}")
    
    # 模型信息
    print(f"\n🤖 当前模型：{model_info['name']} ({model_info['model']})")
    print(f"  上下文窗口：{model_info['context_window']:,} tokens")
    print(f"  系统提示词：~{model_info.get('system_prompt_tokens', 0)} tokens")
    
    # Token 统计
    stats = token_tracker.get_stats()
    if stats["call_count"] > 0:
        ctx_pct = stats["total_prompt_tokens"] / model_info["context_window"] * 100 if model_info["context_window"] > 0 else 0
        print(f"\n📊 Token 统计（累计）：")
        print(f"  调用次数：{stats['call_count']}")
        print(f"  输入/输出：{stats['total_prompt_tokens']:,}/{stats['total_completion_tokens']:,}")
        print(f"  总计 Token：{stats['total_tokens']:,}")
        print(f"  估算费用：${stats['total_cost']:.6f}")
        bar_len = 20
        filled = min(int(ctx_pct / 100 * bar_len), bar_len)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"  上下文占用：{ctx_pct:.1f}% {bar}")
    
    # 组件状态
    print(f"\n📊 组件状态：")
    if hasattr(degradation, 'components') and degradation.components:
        for name, comp in sorted(degradation.components.items()):
            status_icon = {
                degradation.LEVEL_NORMAL: "✅",
                degradation.LEVEL_DEGRADED: "⚠️",
                degradation.LEVEL_FALLBACK: "⬇️",
                degradation.LEVEL_DISABLED: "❌",
            }.get(comp["status"], "❓")
            print(f"  {status_icon} {name}: {comp['status']}")
    else:
        print("  暂无组件状态信息")
    
    # 反馈统计
    stats_fb = FeedbackStore.get_stats()
    if stats_fb["total"] > 0:
        ratio = stats_fb["positive"] / stats_fb["total"] * 100 if stats_fb["total"] > 0 else 0
        print(f"\n👍 用户反馈：共 {stats_fb['total']} 条（好评率 {ratio:.1f}%）")
    
    print()


def show_feedback(stats: dict = None, recent: list = None):
    """显示反馈信息"""
    if stats is None:
        stats = FeedbackStore.get_stats()
    
    print(f"\n📊 反馈统计：")
    print(f"  总反馈数：{stats['total']}")
    print(f"  👍 好评：{stats['positive']}")
    print(f"  👎 差评：{stats['negative']}")
    print(f"  ⏭ 跳过：{stats['skip']}")
    if stats['total'] > 0:
        ratio = stats['positive'] / stats['total'] * 100
        bar_len = 20
        filled = int(ratio / 100 * bar_len)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"  好评率: {ratio:.1f}% {bar}")
    
    if recent:
        print(f"\n📝 最近反馈：")
        for i, r in enumerate(reversed(recent), 1):
            rating = r.get("rating", "?")
            q = r.get("question", "")[:40]
            ts = r.get("timestamp", "")[5:16]
            print(f"  {i}. {rating} [{ts}] {q}")


def _parse_feedback(text: str):
    """将用户输入解析为好评/差评，返回 "👍"/"👎"/None"""
    positive = {"👍", "好", "赞", "棒", "不错", "有用", "是", "yes", "y", "1", "正面", "满意"}
    negative = {"👎", "差", "不好", "不行", "没用", "否", "no", "n", "0", "负面", "不满意"}
    t = text.strip()
    if t in positive:
        return "👍"
    if t in negative:
        return "👎"
    # 也匹配小写英文
    if t.lower() in positive:
        return "👍"
    if t.lower() in negative:
        return "👎"
    return None


def collect_feedback(question: str, answer: str, session_id: str):
    """在回答后询问用户反馈"""
    # 第一步：选择 👍 / 👎
    fb = get_input("  这个回答对你有帮助吗？(👍/👎，或输 好/赞/棒 或 差/不好，回车跳过): ").strip()
    parsed = _parse_feedback(fb)
    if parsed == "👍":
        FeedbackStore.save(
            question=question,
            answer=answer,
            rating="👍",
            session_id=session_id,
        )
        print("  💪 谢谢鼓励！会继续保持！")
    elif parsed == "👎":
        # 第二步：收集修改建议
        reason = get_input("  请告诉我哪里不满意，或者有什么改进建议（回车跳过）: ").strip()
        rating = f"👎: {reason}" if reason else "👎"
        FeedbackStore.save(
            question=question,
            answer=answer,
            rating=rating,
            session_id=session_id,
        )
        print("  📈 谢谢反馈！会继续努力改进！")


def main():
    load_env_file()

    if not validate_api_keys():
        return

    print_welcome_message()

    # 创建默认会话
    current_session = create_session()
    print(f"✅ 已创建默认会话 #1")

    print("正在加载骨科知识库...")
    try:
        agent = get_agent()
        print("骨科导航助手初始化完成！\n")
    except Exception as e:
        print(f"⚠️ 知识库加载异常: {e}")
        print("尝试以基础模式运行...\n")
        agent = get_agent(rebuild=True)
    
    print("输入 /help 查看可用命令\n")

    while True:
        try:
            prompt_text = f"👤 [会话#{current_session}] 你："
            user_input = get_input(prompt_text)
            # 记录非空输入到历史（供上下键翻查）
            if user_input.strip():
                _input_history.append(user_input)

            # ── 退出 ──
            if user_input.lower() in ["quit", "exit", "退出", "/quit", "/exit"]:
                # 退出前显示反馈统计
                stats = FeedbackStore.get_stats()
                if stats["total"] > 0:
                    print(f"\n📊 本轮使用中共收到 {stats['total']} 条反馈，谢谢！")
                print("👋 再见！")
                break

            # ── 帮助 ──
            if user_input.lower() in ["/help", "/h"]:
                show_help()
                continue

            # ── 会话列表 ──
            if user_input.lower() in ["/list", "/ls"]:
                print("\n📋 会话列表：")
                print_sessions_table()
                print()
                continue

            # ── 当前会话 ──
            if user_input.lower() in ["/current", "/cur"]:
                from src.agent_orthopedic import get_session_info
                info = get_session_info(current_session)
                print(f"\n📍 当前会话：#{current_session}")
                print(f"  创建时间：{info.get('created_at', '')}")
                print(f"  对话数：{info.get('count', 0)}")
                print(f"  首条问题：{info.get('first_question', '')}")
                print()
                continue

            # ── 新会话 ──
            if user_input.lower() == "/new":
                current_session = create_session()
                print(f"\n✅ 已创建并切换到新会话 #{current_session}\n")
                continue

            # ── 切换会话 ──
            if user_input.lower().startswith("/switch"):
                parts = user_input.split()
                if len(parts) < 2:
                    print("❌ 请指定会话 ID，如：/switch 2\n")
                    continue
                target_id = parts[1]
                sessions = list_sessions()
                if any(s["id"] == target_id for s in sessions):
                    current_session = target_id
                    info = next(s for s in sessions if s["id"] == target_id)
                    print(f"\n✅ 已切换到会话 #{target_id}")
                    print(f"  首条问题：{info['first_question']}")
                    print(f"  已有 {info['count']} 轮对话\n")
                else:
                    print(f"❌ 会话 #{target_id} 不存在，可用 /list 查看所有会话\n")
                continue

            # ── 删除会话 ──
            if user_input.lower().startswith("/delete"):
                parts = user_input.split()
                if len(parts) < 2:
                    print("❌ 请指定要删除的会话 ID，如：/delete 2\n")
                    continue
                target_id = parts[1]
                sessions = list_sessions()
                if not any(s["id"] == target_id for s in sessions):
                    print(f"❌ 会话 #{target_id} 不存在\n")
                    continue
                if target_id == current_session:
                    print("❌ 不能删除当前会话，请先切换到其他会话再删除\n")
                    continue
                confirm = get_input(f"⚠️  确认删除会话 #{target_id}？(y/n): ").strip().lower()
                if confirm in ("y", "yes", "是"):
                    delete_session(target_id)
                    print(f"✅ 已删除会话 #{target_id}\n")
                else:
                    print("已取消删除\n")
                continue

            # ── 重建知识库 ──
            if user_input.lower() == "/rebuild":
                print("⏳ 正在重新加载知识库...")
                try:
                    agent = get_agent(rebuild_rag=True)
                    print("✅ 知识库加载完成！\n")
                except Exception as e:
                    print(f"⚠️ 知识库重新加载异常: {e}\n")
                continue

            # ── 系统状态 ──
            if user_input.lower() == "/status":
                show_status(agent, current_session)
                continue

            # ── Token 统计 ──
            if user_input.lower() == "/token":
                from src.utils_orthopedic import token_tracker
                model_info = agent.get_current_model_info()
                print(f"\n📊 Token 使用统计")
                print(f"{'─'*40}")
                print(token_tracker.format_summary(model_info["context_window"]))
                print()
                continue

            # ── 模型管理 ──
            if user_input.lower() == "/model":
                from src.config import list_available_models
                models = list_available_models()
                current = agent.get_current_model_info()
                print(f"\n🤖 当前模型：{current['name']}")
                print(f"\n可用模型：")
                for m in models:
                    marker = " ★" if m["active"] else "  "
                    print(f"  {marker} {m['key']:<14} {m['name']:<22} (窗口: {m['context_window']//1024}k)")
                print(f"\n使用 /model <key> 切换模型，如：/model gpt-4o-mini")
                print()
                continue

            if user_input.lower().startswith("/model "):
                model_key = user_input.split(" ", 1)[1].strip()
                from src.config import list_available_models
                valid_keys = [m["key"] for m in list_available_models()]
                if model_key not in valid_keys:
                    print(f"❌ 未知模型：{model_key}")
                    print(f"   可用模型: {', '.join(valid_keys)}\n")
                    continue
                if agent.set_model(model_key):
                    model_info = agent.get_current_model_info()
                    # 重置 Token 统计（切换模型后重新计数）
                    from src.utils_orthopedic import token_tracker
                    token_tracker.reset()
                    print(f"✅ 已切换至: {model_info['name']}")
                    print(f"   模型: {model_info['model']}")
                    print(f"   上下文窗口: {model_info['context_window']:,} tokens\n")
                else:
                    print(f"❌ 模型切换失败\n")
                continue

            # ── 查看提示词 ──
            if user_input.lower() == "/prompt":
                from src.agent_orthopedic import OrthopedicAgent
                # 获取当前 agent 的 system prompt
                prompt_obj = agent.prompt
                # 找出 system message
                for msg in prompt_obj.messages:
                    if hasattr(msg, "prompt"):
                        content = msg.prompt.template if hasattr(msg.prompt, "template") else str(msg.prompt)
                        if "system" in str(msg).lower() or "资深" in content:
                            print(f"\n📝 系统提示词：")
                            print(f"{'─'*40}")
                            print(content.strip())
                            print(f"{'─'*40}")
                            print()
                            break
                else:
                    print("无法读取提示词内容\n")
                continue

            # ── 规划模式切换 ──
            if user_input.lower() == "/plan":
                global _planning_mode
                current_mode = _planning_mode
                if current_mode is True:
                    _planning_mode = "force"
                    print("\n🔧 规划模式：强制开启 ✅ 所有问题都会经过 Plan→Execute→Verify 循环\n")
                elif current_mode == "force":
                    _planning_mode = False
                    print("\n🔧 规划模式：关闭 ❌ 使用直接 ReAct 回答\n")
                else:
                    _planning_mode = True
                    print("\n🔧 规划模式：自动 🔄 复杂问题走规划，简单问题直接回答\n")
                continue

            # ── 反馈查看 ──
            if user_input.lower() == "/feedback":
                stats = FeedbackStore.get_stats()
                show_feedback(stats=stats)
                print()
                continue

            if user_input.lower() == "/feedback list":
                stats = FeedbackStore.get_stats()
                recent = FeedbackStore.get_recent(10)
                show_feedback(stats=stats, recent=recent)
                print()
                continue

            # ── 空输入 ──
            if not user_input.strip():
                continue

            # ── 未知命令 ──
            if user_input.startswith("/"):
                print(f"❌ 未知命令: {user_input}，输入 /help 查看可用命令\n")
                continue

            # ── 正常对话 ──
            print("⏳ 正在思考...")

            # 根据规划模式选择查询路径
            if _planning_mode == "force":
                print("  🔧 规划模式：强制规划")
                answer = agent.plan_and_query(user_input, session_id=current_session, force_planning=True)
            elif _planning_mode is True:
                # 自动模式：让规划器判断复杂度
                answer = agent.plan_and_query(user_input, session_id=current_session, force_planning=False)
            else:
                # 关闭：直接 ReAct
                answer = agent.query(user_input, session_id=current_session)

            print("\n" + "-" * 60)
            print("🤖 ", end="", flush=True)
            stream_print(answer, delay=0.015)
            print("-" * 60)

            # 显示 Token 用量进度
            from src.utils_orthopedic import token_tracker
            stats = token_tracker.get_stats()
            model_info = agent.get_current_model_info()
            if stats["call_count"] > 0:
                ctx_pct = stats["total_prompt_tokens"] / model_info["context_window"] * 100
                bar_len = 15
                filled = min(int(ctx_pct / 100 * bar_len), bar_len)
                bar = "█" * filled + "░" * (bar_len - filled)
                tokens_display = f"[Token: ↑{stats['total_prompt_tokens']:,} ↓{stats['total_completion_tokens']:,} | ${stats['total_cost']:.6f}]"
                ctx_display = f"[上下文: {ctx_pct:.1f}% {bar}]"
                print(f"  {tokens_display}  {ctx_display}")

            # ── 收集反馈 ──
            collect_feedback(user_input, answer, current_session)

        except KeyboardInterrupt:
            stats = FeedbackStore.get_stats()
            if stats["total"] > 0:
                print(f"\n📊 共收到 {stats['total']} 条反馈，谢谢！")
            print("\n👋 再见！")
            break
        except EOFError:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"❌ 发生未预期的错误: {type(e).__name__}: {e}")
            traceback.print_exc()
            print("\n💡 输入 /status 查看系统状态，或 /rebuild 重新加载知识库\n")


if __name__ == "__main__":
    main()
