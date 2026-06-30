"""
骨科导航助手 - 工具函数模块（增强版错误处理）
提供重试装饰器、日志记录、降级策略等通用工具
"""
from __future__ import annotations

import os
import time
import functools
import traceback
from typing import Any, Callable, Optional

from src.config import CACHE_CONFIG


# ═══════════════════════════════════════════
#  日志记录
# ═══════════════════════════════════════════

LOG_ENABLED = CACHE_CONFIG["log_enabled"]

# 日志回调机制（供 TUI 等 UI 层捕获日志输出）
_log_callbacks = []

def set_log_callback(callback):
    """注册日志回调函数"""
    _log_callbacks.append(callback)

def clear_log_callbacks():
    """清除所有日志回调"""
    _log_callbacks.clear()

def log(level: str, module: str, msg: str):
    """统一日志输出"""
    if not LOG_ENABLED:
        return
    icons = {"INFO": "ℹ️", "WARN": "⚠️", "ERROR": "❌", "RETRY": "🔄", "DEGRADE": "⬇️"}
    icon = icons.get(level, "📋")
    text = f"  {icon} [{module}] {msg}"
    print(text)
    for cb in _log_callbacks:
        cb(text)

# ═══════════════════════════════════════════
#  重试装饰器
# ═══════════════════════════════════════════

def retry(
    max_retries: int = 3, # 最大重试次数（不含首次）
    delay: float = 1.0, # 初始等待时间（秒）
    backoff: float = 2.0, # 退避因子（每次重试等待时间 *= backoff）
    exceptions: tuple = (Exception,), # 捕获的异常类型
    module_name: str = "", # 日志模块名
):
    """
    重试装饰器：函数执行失败时自动重试，指数退避。
    
    参数:
        max_retries: 最大重试次数（不含首次）
        delay: 初始等待时间（秒）
        backoff: 退避因子（每次重试等待时间 *= backoff）
        exceptions: 捕获的异常类型
        module_name: 日志模块名
    
    用法:
        @retry(max_retries=2, module_name="LLM")
        def call_llm():
            ...
    """
    def decorator(func: Callable) -> Callable: # 重试装饰器
        @functools.wraps(func) # 保持原始函数元数据
        def wrapper(*args, **kwargs):
            last_exception = None
            current_delay = delay
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        log("RETRY", module_name or func.__name__,
                            f"第 {attempt + 1}/{max_retries} 次重试，等待 {current_delay:.1f}s: {e}")
                        time.sleep(current_delay)
                        current_delay *= backoff
                    else:
                        log("ERROR", module_name or func.__name__,
                            f"重试 {max_retries} 次均失败: {e}")
            raise last_exception
        return wrapper
    return decorator


# ═══════════════════════════════════════════
#  降级管理器
# ═══════════════════════════════════════════

class DegradationManager:
    """
    降级管理器：追踪各组件状态，执行降级策略。
    
    用法:
        dm = DegradationManager()
        
        # 注册降级方案
        dm.register("faiss", fallback="keyword_only")
        dm.register("cross_encoder", fallback="metadata_rerank")
        
        # 在代码中标记失败
        dm.record_failure("faiss")
        
        # 检查当前应该使用哪个级别
        dm.get_level("faiss")  # → "normal" | "keyword_only"
    """
    
    LEVEL_NORMAL = "normal"     # 正常运行级别
    LEVEL_DEGRADED = "degraded"     # 降级运行级别
    LEVEL_FALLBACK = "fallback"     # 回退降级至的级别
    LEVEL_DISABLED = "disabled"     # 组件已禁用
    
    def __init__(self, auto_recover_seconds: float = 300.0):
        self.components: dict[str, dict] = {}  # 组件状态记录
        self.auto_recover_seconds = auto_recover_seconds  # 自动恢复时间间隔（秒）
    
    def register(self, name: str, fallback: str = "", dependencies: list = None):
        """注册一个组件及其降级方案"""
        self.components[name] = {
            "status": self.LEVEL_NORMAL,  # 组件当前运行级别
            "fallback": fallback,  # 回退降级至的级别
            "dependencies": dependencies or [],  # 依赖组件列表
            "failed_at": 0.0,  # 上次失败时间戳
            "consecutive_failures": 0,  # 连续失败次数
        }
    
    def record_failure(self, name: str):
        """记录组件失败"""
        comp = self.components.get(name)  # 获取组件状态
        if not comp:
            return
        comp["status"] = self.LEVEL_DEGRADED  # 组件状态设为降级
        comp["consecutive_failures"] += 1  # 连续失败次数增加1
        comp["failed_at"] = time.time()  # 更新上次失败时间戳
        
        # 连续失败3次 → 进入 fallback
        if comp["consecutive_failures"] >= 3:
            comp["status"] = self.LEVEL_FALLBACK  # 组件状态设为回退降级
            log("DEGRADE", name,
                f"连续 {comp['consecutive_failures']} 次失败，降级至「{comp['fallback']}」")
        
        # 依赖组件也降级
        for dep_name in comp["dependencies"]:  # 遍历依赖组件
            self.record_failure(dep_name)  # 递归记录依赖组件失败
    
    def record_success(self, name: str):
        """记录组件成功（恢复状态）"""
        comp = self.components.get(name)  # 获取组件状态
        if not comp:
            return
        if comp["status"] != self.LEVEL_NORMAL:  # 如果组件状态不是正常运行
            log("INFO", name, "组件恢复，状态重置为 normal")
        comp["status"] = self.LEVEL_NORMAL  # 组件状态设为正常运行
        comp["consecutive_failures"] = 0  # 重置连续失败次数
        comp["failed_at"] = 0.0  # 重置上次失败时间戳
    
    def get_level(self, name: str) -> str:
        """获取组件当前运行级别"""
        comp = self.components.get(name)  # 获取组件状态
        if not comp:
            return self.LEVEL_NORMAL
        
        # 检查是否可自动恢复
        if comp["status"] != self.LEVEL_NORMAL and self.auto_recover_seconds > 0:  # 如果组件状态不是正常运行且有自动恢复时间间隔
            if time.time() - comp["failed_at"] > self.auto_recover_seconds:
                comp["status"] = self.LEVEL_NORMAL  # 组件状态设为正常运行
                comp["consecutive_failures"] = 0  # 重置连续失败次数
                log("INFO", name, "自动恢复尝试，重置为 normal")
        
        return comp["status"]


# ── 全局降级管理器 ──
degradation = DegradationManager()


# ═══════════════════════════════════════════
#  环境与配置
# ═══════════════════════════════════════════

def load_env_file(env_path: str = ".env") -> None:
    """加载环境变量文件"""
    if os.path.exists(env_path):
        from dotenv import load_dotenv
        load_dotenv(env_path)
        print(f"环境变量已从 {env_path} 加载")
    else:
        print(f"警告：未找到环境变量文件 {env_path}")


def validate_api_keys() -> bool:
    """验证必要的 API Key 是否存在"""
    required_keys = ["OPENAI_API_KEY"]
    missing_keys = [key for key in required_keys if not os.getenv(key)]
    
    if missing_keys:
        print(f"错误：缺少必要的环境变量: {', '.join(missing_keys)}")
        return False
    
    if not os.getenv("LANGCHAIN_API_KEY"):
        print("警告：未配置 LangSmith API Key，将无法使用监控功能")
    
    return True


def print_welcome_message():
    """打印欢迎信息"""
    print("=" * 60)
    print("     🦴  骨科导航助手 Agent")
    print("=" * 60)
    print("基于文档知识库的 HTO 导航系统技术问答")
    print()
    print("支持功能：")
    print("  📚 知识库查询 - 架构设计、开发文档、技术总结")
    print("  🔧 工具计算 - HKA 角、力线交点、骨折分型")
    print("  📖 设备指南 - NDI 相机配置、HTO 手术流程")
    print("=" * 60)
    print("输入 'quit' 或 'exit' 退出")
    print("")


def print_answer(answer: str):
    """打印回答"""
    print("\n" + "-" * 60)
    print("🤖 回答：")
    print(answer)
    print("-" * 60 + "\n")


def get_error_summary(e: Exception) -> str:
    """从异常中提取简洁的摘要信息"""
    tb = traceback.format_exception_only(type(e), e)
    msg = tb[-1].strip() if tb else str(e)
    # 限制长度
    if len(msg) > 120:
        msg = msg[:117] + "..."
    return msg


# ═══════════════════════════════════════════
#  Token 使用统计
# ═══════════════════════════════════════════

import re as _re


class TokenTracker:
    """
    Token 使用统计追踪器。
    由于 LangChain 的 ChatOpenAI 不直接返回 token 数（需 callback），
    这里基于字符数做近似估算，提供参考用量。
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cost = 0.0
        self.call_count = 0
    
    def estimate_tokens(self, text: str) -> int:
        """估算文本的 token 数量（中英文混合）"""
        if not text:
            return 0
        # 中文字符
        zh_chars = len(_re.findall(r'[\u4e00-\u9fff]', text))
        # 英文单词
        en_words = len(_re.findall(r'[a-zA-Z]+', text))
        # 其他字符（数字、标点等）
        other = len(text) - zh_chars - sum(len(w) for w in _re.findall(r'[a-zA-Z]+', text))
        
        return int(zh_chars * 1.5 + en_words * 1.3 + other * 0.25) + 1
    
    def record_call(self, prompt_text: str, completion_text: str, model_info: str = ""):
        """
        记录一次 LLM 调用的 token 用量。
        返回 (prompt_tokens, completion_tokens, total_tokens)
        """
        prompt_tok = self.estimate_tokens(prompt_text)
        completion_tok = self.estimate_tokens(completion_text)
        
        self.total_prompt_tokens += prompt_tok
        self.total_completion_tokens += completion_tok
        self.call_count += 1
        
        # 粗略费用估算（仅供参考，实际价格以 API 定价为准）
        # DeepSeek: 输入 ~0.0005/1K tokens, 输出 ~0.002/1K tokens
        prompt_cost = prompt_tok * 0.0005 / 1000
        completion_cost = completion_tok * 0.002 / 1000
        self.total_cost += prompt_cost + completion_cost
        
        return prompt_tok, completion_tok, prompt_tok + completion_tok
    
    def get_stats(self) -> dict:
        """获取统计摘要"""
        return {
            "call_count": self.call_count,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "total_cost": round(self.total_cost, 6),
        }
    
    def format_usage(self, prompt_tok: int = 0, completion_tok: int = 0) -> str:
        """格式化单次调用的 token 用量"""
        parts = []
        if prompt_tok:
            parts.append(f"↑{prompt_tok}")
        if completion_tok:
            parts.append(f"↓{completion_tok}")
        if parts:
            return f"[Token {' '.join(parts)}]"
        return ""
    
    def format_summary(self, context_window: int = 65536) -> str:
        """格式化累计用量摘要"""
        s = self.get_stats()
        if s["call_count"] == 0:
            return "暂无 Token 使用记录"
        
        # 上下文窗口占用估算
        if s["total_prompt_tokens"] > 0:
            ctx_pct = s["total_prompt_tokens"] / context_window * 100
        else:
            ctx_pct = 0
        
        return (
            f"  调用次数: {s['call_count']}\n"
            f"  输入 Token: {s['total_prompt_tokens']:,}\n"
            f"  输出 Token: {s['total_completion_tokens']:,}\n"
            f"  总计 Token: {s['total_tokens']:,}\n"
            f"  估算费用: ${s['total_cost']:.6f}\n"
            f"  上下文占用: {ctx_pct:.1f}% ({s['total_prompt_tokens']:,}/{context_window:,})"
        )


# 全局 Token 追踪器
token_tracker = TokenTracker()


# ═══════════════════════════════════════════
#  用户反馈存储
# ═══════════════════════════════════════════

import json
from datetime import datetime

FEEDBACK_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ".cache",
    "feedback.jsonl",
)


class FeedbackStore:
    """
    用户反馈存储：将每次反馈追加到 JSONL 文件。
    
    每条反馈包含:
        question, answer, rating, source_docs, session_id, timestamp
    """
    
    @staticmethod
    def save(
        question: str,
        answer: str,
        rating: str,          # "👍" | "👎" | "skip"
        session_id: str = "",
        source_info: str = "",
    ):
        """保存一条反馈记录"""
        os.makedirs(os.path.dirname(FEEDBACK_FILE), exist_ok=True)
        record = {
            "timestamp": datetime.now().isoformat(),
            "session_id": session_id,
            "question": question[:200],
            "answer_head": answer[:300],
            "rating": rating,
            "source_info": source_info[:200],
        }
        try:
            with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            return True
        except Exception as e:
            log("ERROR", "feedback", f"保存反馈失败: {get_error_summary(e)}")
            return False
    
    @staticmethod
    def get_stats() -> dict:
        """获取反馈统计信息"""
        if not os.path.exists(FEEDBACK_FILE):
            return {"total": 0, "positive": 0, "negative": 0, "skip": 0}
        
        total = pos = neg = skip = 0
        try:
            with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    total += 1
                    record = json.loads(line)
                    r = record.get("rating", "")
                    if r == "👍":
                        pos += 1
                    elif r == "👎":
                        neg += 1
                    else:
                        skip += 1
        except Exception:
            pass
        
        return {
            "total": total,
            "positive": pos,
            "negative": neg,
            "skip": skip,
        }
    
    @staticmethod
    def get_recent(n: int = 20) -> list[dict]:
        """获取最近 n 条反馈"""
        if not os.path.exists(FEEDBACK_FILE):
            return []
        
        records = []
        try:
            with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    records.append(json.loads(line))
        except Exception:
            return []
        
        return records[-n:]
