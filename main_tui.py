#!/usr/bin/env python3
"""
骨科导航助手 - Textual TUI 版本

使用 Textual 框架构建的终端图形界面，替代原有 CLI 交互方式。
支持会话管理、RAG 知识检索、工具调用、反馈收集等全部功能。

用法：
    python main_tui.py

依赖：
    pip install textual
"""
from __future__ import annotations

import sys
import os
import re
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Header, Footer, Input, RichLog, ListView, ListItem, Label, Button, Static
from textual.binding import Binding
from textual import work
from textual.reactive import var

from src.utils_orthopedic import (
    load_env_file, validate_api_keys,
    FeedbackStore, token_tracker,
    set_log_callback, clear_log_callbacks,
)
from src.agent_orthopedic import (
    get_agent, create_session, list_sessions, delete_session, get_session_info,
)
from src.config import list_available_models
from src.rag_orthopedic import _query_cache


# ═══════════════════════════════════════════
#  stdout 捕获器
# ═══════════════════════════════════════════

class StdoutCapture:
    """捕获 print 输出并实时写入 RichLog（线程安全）"""

    def __init__(self, app: App, rich_log: RichLog):
        self.app = app
        self.rich_log = rich_log
        self.buffer = ""

    def write(self, text: str):
        self.buffer += text
        if "\n" in text:
            lines = self.buffer.split("\n")
            for line in lines[:-1]:
                if line.strip():
                    self.app.call_from_thread(self.rich_log.write, f"[#565f89]{line.strip()}[/]")
            self.buffer = lines[-1]

    def flush(self):
        if self.buffer.strip():
            self.app.call_from_thread(self.rich_log.write, f"[#565f89]{self.buffer.strip()}[/]")
        self.buffer = ""


# ═══════════════════════════════════════════
#  反馈解析（与 main_orthopedic.py 一致）
# ═══════════════════════════════════════════

def _parse_feedback(text: str):
    """将用户输入解析为好评/差评，返回 '👍'/'👎'/None"""
    positive = {"👍", "好", "赞", "棒", "不错", "有用", "是", "yes", "y", "1", "正面", "满意"}
    negative = {"👎", "差", "不好", "不行", "没用", "否", "no", "n", "0", "负面", "不满意"}
    t = text.strip()
    if t in positive:
        return "👍"
    if t in negative:
        return "👎"
    if t.lower() in positive:
        return "👍"
    if t.lower() in negative:
        return "👎"
    return None


# ═══════════════════════════════════════════
#  TUI 主应用
# ═══════════════════════════════════════════

class OrthopedicTUI(App):
    """骨科导航助手 TUI 界面"""

    CSS = """
    Screen {
        background: #1a1b26;
    }

    #main-container {
        height: 1fr;
    }

    /* ── 左侧会话面板 ── */

    #sessions-panel {
        width: 30;
        dock: left;
        background: #24253a;
        border-right: solid #3b3d5c;
        padding: 0 1;
    }

    #sessions-panel > .panel-title {
        margin: 1 0;
        text-style: bold;
        color: #a9b1d6;
        padding: 0 1;
    }

    #sessions-list {
        height: 1fr;
        margin: 0 0 1 0;
    }

    #session-buttons {
        height: 3;
        align: center middle;
    }

    #session-buttons Button {
        width: 13;
        margin: 0 1;
    }

    #status-summary {
        margin: 1 0;
        height: auto;
        color: #565f89;
        padding: 0 1;
    }

    /* ── 右侧聊天面板 ── */

    #chat-panel {
        height: 1fr;
    }

    #chat-log {
        height: 1fr;
        margin: 0 1;
        border: none;
        background: #1a1b26;
    }

    #input-area {
        height: 3;
        dock: bottom;
        margin: 0 1 1 1;
    }

    #message-input {
        width: 1fr;
    }

    #btn-send {
        width: 10;
        margin-left: 1;
    }

    /* ── 底部状态栏 ── */

    #status-bar {
        height: 1;
        dock: bottom;
        background: #1f2335;
        color: #565f89;
        padding: 0 2;
    }

    /* ── 列表项样式 ── */

    ListView {
        background: #24253a;
    }

    ListItem {
        padding: 0 1;
    }

    ListItem:hover {
        background: #3b3d5c;
    }

    ListItem > Label {
        color: #a9b1d6;
    }

    ListItem:focus {
        background: #3b3d5c;
    }

    /* ── 输入框样式 ── */

    Input {
        background: #1f2335;
        color: #c0caf5;
        border: solid #3b3d5c;
    }

    Input:focus {
        border: solid #7aa2f7;
    }

    /* ── 按钮样式 ── */

    Button {
        background: #3b3d5c;
        color: #a9b1d6;
    }

    Button:hover {
        background: #565f89;
    }

    Button:focus {
        border: solid #7aa2f7;
    }

    Button.-primary {
        background: #2f3f5c;
        color: #7aa2f7;
    }

    Button.-primary:hover {
        background: #3b5a8a;
    }

    Button.-error {
        background: #3c2f3c;
        color: #f7768e;
    }

    Button.-error:hover {
        background: #5c3f3f;
    }
    """

    # 查询状态
    _querying = var(False)

    # ── 组件组合 ──

    def compose(self):
        yield Header(show_clock=True)
        with Horizontal(id="main-container"):
            with Vertical(id="sessions-panel"):
                yield Label("📋 会话列表", classes="panel-title")
                yield ListView(id="sessions-list")
                with Horizontal(id="session-buttons"):
                    yield Button("➕ 新建", id="btn-new", variant="primary")
                    yield Button("🗑 删除", id="btn-delete", variant="error")
                yield Static(id="status-summary")
            with Vertical(id="chat-panel"):
                yield RichLog(id="chat-log", highlight=True, markup=True, max_lines=10000)
                with Horizontal(id="input-area"):
                    yield Input(id="message-input", placeholder="输入骨科相关问题...")
                    yield Button("发送", id="btn-send", variant="primary")
        yield Static(id="status-bar")
        yield Footer()

    # ── 初始化 ──

    def on_mount(self):
        """应用启动初始化"""
        load_env_file()
        if not validate_api_keys():
            self.notify("❌ API Key 验证失败，请检查 .env 文件", severity="error", timeout=5)
            self.set_timer(2, self.exit)
            return

        # 注册日志回调（捕获 utils_orthopedic.log() 输出）
        set_log_callback(lambda t: self.call_from_thread(self._write_log, t.strip()))

        # 初始化 Agent
        self.agent = get_agent()
        self.current_session = "1"
        self._last_answer = ""
        self._last_question = ""
        self._awaiting_feedback = False

        # 加载会话列表
        self._refresh_sessions()

        # 更新状态
        self._update_status()

        # 显示欢迎信息
        chat_log = self.query_one("#chat-log", RichLog)
        chat_log.write("[bold #7aa2f7]🦴 骨科导航助手已启动[/]")
        chat_log.write("[#565f89]输入问题开始咨询，或使用 /help 查看命令[/]")
        chat_log.write("")

        # 聚焦输入框
        self.query_one("#message-input", Input).focus()

    def on_unmount(self):
        """清理"""
        clear_log_callbacks()

    # ── 日志回调 ──

    def _write_log(self, text: str):
        """写入日志到 chat-log"""
        chat_log = self.query_one("#chat-log", RichLog)
        chat_log.write(text)

    # ── 会话列表 ──

    def _refresh_sessions(self):
        """刷新左侧会话列表"""
        sessions = list_sessions()
        sessions_list = self.query_one("#sessions-list", ListView)
        sessions_list.clear()
        for s in sessions:
            q = s.get("first_question", "") or ""
            prefix = "● " if s["id"] == self.current_session else "  "
            item = ListItem(
                Label(f"{prefix}#{s['id']}  {q[:20] or '(空)'}"),
                id=f"session-{s['id']}",
            )
            sessions_list.append(item)

    # ── 状态更新 ──

    def _update_status(self):
        """更新底部状态栏和侧边栏统计"""
        stats = token_tracker.get_stats()
        model_info = self.agent.get_current_model_info()
        status = self.query_one("#status-bar", Static)

        tokens = stats["total_tokens"]
        cost = stats["total_cost"]
        model_name = model_info["name"]
        calls = stats["call_count"]

        status.update(
            f"  🤖 {model_name}  |  📊 Token: {tokens:,}  |  💰 ${cost:.4f}  |  "
            f"📞 {calls} 次  |  📝 会话 #{self.current_session}"
        )

        # 侧边栏统计
        summary = self.query_one("#status-summary", Static)
        fb = FeedbackStore.get_stats()
        ratio = f"{fb['positive']/fb['total']*100:.0f}%" if fb["total"] > 0 else "暂无"
        redis_status = "✅" if _query_cache._redis_ok else "⬇️ 内存"
        summary.update(f"  👍 好评率: {ratio}\n  🅁 Redis: {redis_status}")

    # ── 等待状态 ──

    def _show_waiting(self):
        """进入等待状态（禁用输入）"""
        self.query_one("#message-input", Input).disabled = True
        self.query_one("#btn-send", Button).disabled = True
        self._querying = True
        self._awaiting_feedback = False

    def _hide_waiting(self):
        """恢复输入状态"""
        self.query_one("#message-input", Input).disabled = False
        self.query_one("#btn-send", Button).disabled = False
        self.query_one("#message-input", Input).focus()
        self._querying = False

    # ── 输入处理 ──

    def on_input_submitted(self, event: Input.Submitted):
        """输入框按回车"""
        if event.input.id == "message-input" and not self._querying:
            self._handle_input(event.value)

    def on_button_pressed(self, event: Button.Pressed):
        """按钮点击"""
        bid = event.button.id
        if bid == "btn-send" and not self._querying:
            inp = self.query_one("#message-input", Input)
            self._handle_input(inp.value)
        elif bid == "btn-new":
            self.current_session = create_session()
            self._refresh_sessions()
            chat_log = self.query_one("#chat-log", RichLog)
            chat_log.write(f"[#9ece6a]✅ 已创建并切换到新会话 #{self.current_session}[/]")
            self._update_status()
            self.query_one("#message-input", Input).focus()
        elif bid == "btn-delete":
            self._delete_current_session()

    def _handle_input(self, text: str):
        """处理用户输入"""
        text = text.strip()
        if not text:
            return

        inp = self.query_one("#message-input", Input)
        inp.value = ""  # 清空输入框

        # 如果处于等待反馈状态，处理反馈
        if self._awaiting_feedback and not text.startswith("/"):
            parsed = _parse_feedback(text)
            if parsed == "👍":
                FeedbackStore.save(
                    question=self._last_question,
                    answer=self._last_answer,
                    rating="👍",
                    session_id=self.current_session,
                )
                chat_log = self.query_one("#chat-log", RichLog)
                chat_log.write("[#9ece6a]  💪 谢谢鼓励！会继续保持！[/]")
                self._awaiting_feedback = False
                self._update_status()
                return
            elif parsed == "👎":
                chat_log = self.query_one("#chat-log", RichLog)
                chat_log.write("[#e0af68]  💬 请告诉我哪里不满意：[/]")
                self._awaiting_feedback = False
                self._collect_negative_feedback()
                return
            # 不是反馈，按正常查询处理

        # 处理命令
        if text.startswith("/"):
            self._handle_command(text)
            return

        # 显示用户消息
        chat_log = self.query_one("#chat-log", RichLog)
        chat_log.write(f"\n[#7dcfff]👤 你：[/] [bold]{text}[/]")

        # 记录当前问题
        self._last_question = text
        self._awaiting_feedback = False

        # 开始查询
        self._show_waiting()
        self._run_query(text)

    def _collect_negative_feedback(self):
        """收集差评原因"""
        # 简化处理：直接在消息里提示
        # 用户下一条输入会被视为差评原因
        self._awaiting_feedback = True
        # 设置一个标志表示正在收集原因
        self._expecting_reason = True

    # ── 命令处理 ──

    def _handle_command(self, text: str):
        """处理内部命令"""
        cmd = text.lower()

        chat_log = self.query_one("#chat-log", RichLog)

        if cmd == "/help":
            self._show_help()
        elif cmd == "/new":
            self.current_session = create_session()
            self._refresh_sessions()
            chat_log.write(f"[#9ece6a]✅ 已创建并切换到新会话 #{self.current_session}[/]")
            self._update_status()
        elif cmd == "/list":
            self._refresh_sessions()
            chat_log.write("[#9ece6a]✅ 会话列表已刷新[/]")
        elif cmd.startswith("/switch "):
            target = cmd.split(" ", 1)[1].strip()
            sessions = list_sessions()
            if any(s["id"] == target for s in sessions):
                self.current_session = target
                self._refresh_sessions()
                chat_log.write(f"[#9ece6a]✅ 已切换到会话 #{target}[/]")
                self._update_status()
            else:
                chat_log.write(f"[#f7768e]❌ 会话 #{target} 不存在[/]")
        elif cmd.startswith("/delete "):
            target = cmd.split(" ", 1)[1].strip()
            if target == self.current_session:
                chat_log.write("[#f7768e]❌ 不能删除当前会话，请先切换到其他会话[/]")
                return
            delete_session(target)
            self._refresh_sessions()
            chat_log.write(f"[#9ece6a]✅ 已删除会话 #{target}[/]")
        elif cmd == "/status":
            self._show_status()
        elif cmd == "/model":
            self._show_model_menu()
        elif cmd.startswith("/model "):
            model_key = cmd.split(" ", 1)[1].strip()
            if self.agent.set_model(model_key):
                token_tracker.reset()
                chat_log.write(f"[#9ece6a]✅ 已切换至 {model_key}[/]")
                self._update_status()
            else:
                chat_log.write(f"[#f7768e]❌ 未知模型: {model_key}，查看 /model[/]")
        elif cmd == "/feedback":
            self._show_feedback()
        elif cmd == "/token":
            from src.utils_orthopedic import token_tracker as tt
            model_info = self.agent.get_current_model_info()
            summary_text = tt.format_summary(model_info["context_window"])
            chat_log.write(f"[#a9b1d6]📊 Token 使用统计[/]")
            chat_log.write(summary_text)
        elif cmd == "/clear":
            chat_log.clear()
        else:
            chat_log.write(f"[#f7768e]❌ 未知命令: {text}，输入 /help 查看可用命令[/]")

    # ── 各种展示面板 ──

    def _show_help(self):
        """显示帮助信息"""
        chat_log = self.query_one("#chat-log", RichLog)
        chat_log.write("""
[#a9b1d6]📖 可用命令：[/]
  [#7aa2f7]/help[/]        查看帮助
  [#7aa2f7]/new[/]         创建新会话
  [#7aa2f7]/list[/]        列出会话
  [#7aa2f7]/switch <ID>[/] 切换会话
  [#7aa2f7]/delete <ID>[/] 删除会话
  [#7aa2f7]/status[/]      系统状态 + Token 统计
  [#7aa2f7]/token[/]       Token 详细统计
  [#7aa2f7]/model[/]       查看可用模型
  [#7aa2f7]/model <key>[/] 切换模型
  [#7aa2f7]/feedback[/]    反馈统计
  [#7aa2f7]/clear[/]       清屏
  [#7aa2f7]/quit[/]        退出
  [#7aa2f7]Ctrl+C[/]       退出

💡 回答后可输入 👍/👎 或 好/差 反馈
""")

    def _show_status(self):
        """显示系统状态"""
        info = get_session_info(self.current_session)
        model_info = self.agent.get_current_model_info()
        stats = token_tracker.get_stats()
        fb = FeedbackStore.get_stats()

        lines = [
            f"[#a9b1d6]📍 当前会话：#{self.current_session}[/]",
            f"  创建时间：{info.get('created_at', '')}",
            f"  对话数：{info.get('count', 0)}",
            "",
            f"[#a9b1d6]🤖 模型：{model_info['name']} ({model_info['model']})[/]",
            f"  上下文窗口：{model_info['context_window']:,} tokens",
            "",
            f"[#a9b1d6]📊 Token 统计：[/]",
            f"  调用次数：{stats['call_count']}",
            f"  输入/输出：{stats['total_prompt_tokens']:,}/{stats['total_completion_tokens']:,}",
            f"  总计：{stats['total_tokens']:,}",
            f"  估算费用：${stats['total_cost']:.6f}",
        ]
        if fb["total"] > 0:
            ratio = fb["positive"] / fb["total"] * 100
            lines.append("")
            lines.append(f"[#a9b1d6]👍 反馈：共 {fb['total']} 条，好评率 {ratio:.0f}%[/]")

        chat_log = self.query_one("#chat-log", RichLog)
        chat_log.write("\n".join(lines))

    def _show_model_menu(self):
        """显示模型切换菜单"""
        models = list_available_models()
        lines = ["[#a9b1d6]📋 可用模型：[/]"]
        for m in models:
            marker = "[#7aa2f7]★[/]" if m["active"] else " "
            lines.append(
                f"  {marker} {m['key']:<14} {m['name']:<22} (窗口: {m['context_window']//1024}k)"
            )
        lines.append("")
        lines.append("[#565f89]输入 /model <key> 切换，如：/model gpt-4o-mini[/]")
        chat_log = self.query_one("#chat-log", RichLog)
        chat_log.write("\n".join(lines))

    def _show_feedback(self):
        """显示反馈统计"""
        fb = FeedbackStore.get_stats()
        recent = FeedbackStore.get_recent(5)
        lines = [
            f"[#a9b1d6]📊 反馈统计：[/]",
            f"  总反馈数：{fb['total']}",
            f"  👍 好评：{fb['positive']}",
            f"  👎 差评：{fb['negative']}",
            f"  ⏭ 跳过：{fb['skip']}",
        ]
        if fb["total"] > 0:
            ratio = fb["positive"] / fb["total"] * 100
            lines.append(f"  好评率：{ratio:.1f}%")
        if recent:
            lines.append("")
            lines.append("[#a9b1d6]📝 最近反馈：[/]")
            for r in reversed(recent):
                rating = r.get("rating", "?")
                q = r.get("question", "")[:30]
                ts = r.get("timestamp", "")[5:16]
                lines.append(f"  {rating} [{ts}] {q}")

        chat_log = self.query_one("#chat-log", RichLog)
        chat_log.write("\n".join(lines))

    # ── 会话管理 ──

    def _delete_current_session(self):
        """删除当前会话并切换到其他会话"""
        sessions = list_sessions()
        if len(sessions) <= 1:
            chat_log = self.query_one("#chat-log", RichLog)
            chat_log.write("[#f7768e]❌ 至少保留一个会话[/]")
            return
        other = [s for s in sessions if s["id"] != self.current_session]
        if other:
            old = self.current_session
            self.current_session = other[0]["id"]
            delete_session(old)
            self._refresh_sessions()
            self._update_status()
            chat_log = self.query_one("#chat-log", RichLog)
            chat_log.write(f"[#9ece6a]✅ 已删除会话 #{old}，切换到 #{self.current_session}[/]")

    def on_list_view_selected(self, event: ListView.Selected):
        """点击会话列表项切换会话"""
        if not event.item or self._querying:
            return
        item_id = event.item.id or ""
        m = re.match(r"session-(\d+)", item_id)
        if m:
            target = m.group(1)
            if target != self.current_session:
                self.current_session = target
                self._refresh_sessions()
                self._update_status()
                chat_log = self.query_one("#chat-log", RichLog)
                chat_log.write(f"[#9ece6a]✅ 已切换到会话 #{target}[/]")

    # ── 查询执行（后台线程） ──

    @work(thread=True, exit_if_running=True)
    def _run_query(self, question: str) -> None:
        """在后台线程中执行 agent.query()"""
        old_stdout = None
        try:
            capture = StdoutCapture(self, self.query_one("#chat-log", RichLog))
            old_stdout = sys.stdout
            sys.stdout = capture

            answer = self.agent.query(question, session_id=self.current_session)

            sys.stdout.flush()
            sys.stdout = old_stdout
            old_stdout = None

            if answer:
                self.call_from_thread(self._show_answer, answer)
            else:
                self.call_from_thread(self._write_log, "[#f7768e]❌ 未获取到回答[/]")

        except Exception as e:
            if old_stdout:
                sys.stdout = old_stdout
            self.call_from_thread(self._write_log, f"[#f7768e]❌ 查询出错: {type(e).__name__}: {e}[/]")
        finally:
            if old_stdout:
                sys.stdout = old_stdout
            self.call_from_thread(self._after_query)

    def _show_answer(self, answer: str):
        """显示 AI 回答"""
        chat_log = self.query_one("#chat-log", RichLog)

        # 移除最后一条 "⏳ 正在思考..." 状态（如果有）
        # RichLog 不支持删除，所以直接追加

        chat_log.write(f"[#c0caf5]🤖 AI：[/]")
        chat_log.write(answer)
        self._last_answer = answer

        # 更新状态
        self._update_status()

        # 提示反馈
        chat_log.write("[#565f89]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/]")
        chat_log.write("[#565f89]💬 输入 👍 或 👎（或 好/差）评价回答[/]")
        chat_log.write("")
        self._awaiting_feedback = True

    def _after_query(self):
        """查询结束后恢复输入"""
        self._hide_waiting()

    # ── 快捷键 ──

    BINDINGS = [
        Binding("ctrl+c", "quit", "退出", priority=True),
        Binding("ctrl+l", "clear_screen", "清屏"),
        Binding("ctrl+n", "new_session", "新建会话"),
    ]

    def action_clear_screen(self):
        """清屏"""
        self.query_one("#chat-log", RichLog).clear()

    def action_new_session(self):
        """新建会话"""
        self.current_session = create_session()
        self._refresh_sessions()
        chat_log = self.query_one("#chat-log", RichLog)
        chat_log.write(f"[#9ece6a]✅ 已创建并切换到新会话 #{self.current_session}[/]")
        self._update_status()
        self.query_one("#message-input", Input).focus()


# ═══════════════════════════════════════════
#  入口
# ═══════════════════════════════════════════

def main():
    app = OrthopedicTUI()
    app.run()


if __name__ == "__main__":
    main()
