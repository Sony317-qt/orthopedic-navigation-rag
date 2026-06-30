"""
Redis + SQLite 会话存储

职责划分：
  - Redis: 存储对话消息列表（快速读写）
  - SQLite: 存储会话元信息（持久化结构化数据）
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Optional

import redis as redis_module

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

from src.config import CACHE_DIR

from src.utils_orthopedic import log


# ═══════════════════════════════════════════
#  Redis 连接
# ═══════════════════════════════════════════

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", None)

_redis_client = None


def _get_redis():
    """获取 Redis 连接，失败时返回 None（调用方自行降级）"""
    global _redis_client
    if _redis_client is not None:
        return _redis_client
    try:
        client = redis_module.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            password=REDIS_PASSWORD or None,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        client.ping()
        _redis_client = client
        return _redis_client
    except Exception:
        log("WARN", "redis", f"Redis {REDIS_HOST}:{REDIS_PORT} 不可用，回退内存会话")
        _redis_client = None  # 标记为已尝试但失败，避免重复重试
        return None


_MESSAGE_KEY_PREFIX = "session:messages:"


# ═══════════════════════════════════════════
#  Redis 版 ChatMessageHistory
# ═══════════════════════════════════════════

class RedisChatMessageHistory(ChatMessageHistory):
    """
    消息存储在 Redis List 中的 ChatMessageHistory。
    Redis 不可用时自动降级为纯内存 ChatMessageHistory。

    用法与 ChatMessageHistory 完全一致：
      - add_user_message / add_ai_message → 追加并持久化
      - .messages → 从 Redis 加载
      - clear() → 清空
    """

    def __init__(self, session_id: str):
        # 先调用父类初始化（正常设置 Pydantic 内部状态和 messages=[]）
        super().__init__()
        # session_id 和 redis 不是 Pydantic 字段，用 object.__setattr__ 绕过
        object.__setattr__(self, "session_id", session_id)
        redis = _get_redis()
        object.__setattr__(self, "redis", redis)
        if redis is not None:
            self._load_from_redis()

    def _redis_key(self) -> str:
        return f"{_MESSAGE_KEY_PREFIX}{self.session_id}"

    def _load_from_redis(self):
        """从 Redis 加载消息到内存"""
        if self.redis is None:
            return
        raw_messages = self.redis.lrange(self._redis_key(), 0, -1)
        loaded = []
        for raw in raw_messages:
            try:
                data = json.loads(raw)
                if data["type"] == "human":
                    loaded.append(HumanMessage(content=data["content"]))
                elif data["type"] == "ai":
                    loaded.append(AIMessage(content=data["content"]))
            except (json.JSONDecodeError, KeyError):
                continue
        # 用 object.__setattr__ 绕过 Pydantic 的 __fields_set__ 校验
        object.__setattr__(self, "messages", loaded)

    def _persist(self):
        """将当前所有消息写回 Redis（全量覆盖），Redis 不可用时静默跳过"""
        if self.redis is None:
            return
        key = self._redis_key()
        self.redis.delete(key)
        for msg in self.messages:
            entry = {
                "type": "human" if isinstance(msg, HumanMessage) else "ai",
                "content": msg.content,
            }
            self.redis.rpush(key, json.dumps(entry, ensure_ascii=False))

    def add_user_message(self, message: str):
        super().add_user_message(message)
        self._persist()

    def add_ai_message(self, message: str):
        super().add_ai_message(message)
        self._persist()

    def clear(self):
        super().clear()
        if self.redis is not None:
            self.redis.delete(self._redis_key())


# ═══════════════════════════════════════════
#  SQLite 会话元信息
# ═══════════════════════════════════════════

_SQLITE_DB_PATH = os.path.join(CACHE_DIR, "sessions.db")


def _get_conn() -> sqlite3.Connection:
    """获取 SQLite 连接（自动创建表）"""
    os.makedirs(os.path.dirname(_SQLITE_DB_PATH), exist_ok=True)
    conn = sqlite3.connect(_SQLITE_DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id          TEXT PRIMARY KEY,
            created_at  TEXT NOT NULL,
            first_question TEXT DEFAULT '',
            count       INTEGER DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS counters (
            name    TEXT PRIMARY KEY,
            value   INTEGER NOT NULL
        )
    """)
    conn.commit()  # 提交事务，确保表结构创建完成
    return conn


def create_session_meta(session_id: str):
    """在 SQLite 中创建一条会话记录"""
    conn = _get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO sessions (id, created_at) VALUES (?, ?)",
        (session_id, datetime.now().strftime("%m-%d %H:%M")),
    )
    conn.commit()
    conn.close()


def update_session_meta(session_id: str, question: str, count: int):
    """更新会话元信息"""
    conn = _get_conn()
    conn.execute(
        """UPDATE sessions
           SET count = ?,
               first_question = CASE WHEN first_question = '' THEN ? ELSE first_question END
           WHERE id = ?""",
        (count, question[:30], session_id),
    )
    conn.commit()
    conn.close()


def get_session_meta(session_id: str) -> Optional[dict]:
    """查询单个会话元信息"""
    conn = _get_conn()
    row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def list_sessions_meta() -> list[dict]:
    """列出所有会话元信息"""
    conn = _get_conn()
    rows = conn.execute("SELECT * FROM sessions ORDER BY id ASC").fetchall()
    conn.close()
    return [dict(row) for row in rows]


def delete_session_meta(session_id: str) -> bool:
    """删除会话元信息"""
    conn = _get_conn()
    cursor = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def get_next_session_id() -> str:
    """从 SQLite 获取下一个可用会话 ID（自动递增）"""
    conn = _get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO counters (name, value) VALUES ('session_id', 1)"
    )
    row = conn.execute(
        "SELECT value FROM counters WHERE name = 'session_id'"
    ).fetchone()
    next_id = row["value"] if row else 1
    conn.execute(
        "UPDATE counters SET value = value + 1 WHERE name = 'session_id'"
    )
    conn.commit()
    conn.close()
    return str(next_id)


# ═══════════════════════════════════════════
#  通用查询缓存（Redis → 内存兜底）
# ═══════════════════════════════════════════

class QueryCache:
    """
    轻量查询缓存，优先 Redis（带 TTL），Redis 不可用时自动回退内存 dict。

    用法：
        cache = QueryCache(ttl=3600, max_size=200)
        cache.get("key")       # → value 或 None
        cache.set("key", val)  # → 写入
        cache.clear()           # → 清空
    """

    def __init__(self, ttl: int = 3600, max_size: int = 200):
        self.ttl = ttl
        self.max_size = max_size
        self._redis_prefix = "cache:query:"
        self._fallback: dict[str, str] = {}  # 内存兜底缓存
        self._redis_ok = False

        # 尝试初始化 Redis 连接
        try:
            self._redis = _get_redis()
            self._redis.ping()
            self._redis_ok = True
        except Exception:
            self._redis = None
            self._redis_ok = False

    def _make_key(self, raw: str) -> str:
        import hashlib
        return f"{self._redis_prefix}{hashlib.md5(raw.encode()).hexdigest()}"

    def get(self, key: str) -> str | None:
        """获取缓存值"""
        redis_key = self._make_key(key)
        if self._redis_ok:
            try:
                val = self._redis.get(redis_key)
                return val if val is not None else None
            except Exception:
                self._redis_ok = False
        return self._fallback.get(redis_key)  # 如果 Redis 失败，返回内存兜底缓存值

    def set(self, key: str, value: str):
        """写入缓存"""
        redis_key = self._make_key(key)
        if self._redis_ok:
            try:
                self._redis.setex(redis_key, self.ttl, value)
                return
            except Exception:
                self._redis_ok = False
        # 内存兜底
        if len(self._fallback) >= self.max_size:
            self._fallback.clear()  # 清空内存兜底缓存
        # 内存兜底写入
        self._fallback[redis_key] = value  # 内入内存兜底缓存值

    def clear(self):
        """清空缓存"""
        if self._redis_ok:
            try:
                for key in self._redis.scan_iter(match=f"{self._redis_prefix}*"):  # 遍历所有键,sacn_iter的作用是批量遍历匹配某个模式的 key
                    self._redis.delete(key)
            except Exception:
                pass
        self._fallback.clear()
