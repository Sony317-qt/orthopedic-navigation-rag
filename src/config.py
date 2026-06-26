"""
骨科导航助手 - 集中配置文件
所有可配置参数统一管理，避免散落在各模块中
"""
from __future__ import annotations

import os


# ═══════════════════════════════════════════
#  路径配置
# ═══════════════════════════════════════════

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # 项目根目录
CACHE_DIR = os.path.join(PROJECT_ROOT, ".cache") # 缓存目录
DOCS_DIR = os.path.join(PROJECT_ROOT, "docs") # 文档目录
MODEL_CACHE_DIR = os.path.join(PROJECT_ROOT, ".model_cache") # 模型缓存目录

# 缓存文件
CHUNKS_CACHE_PATH = os.path.join(CACHE_DIR, "chunks.pkl") # 分块缓存路径
VECTOR_DB_PATH = os.path.join(CACHE_DIR, "orthopedic_faiss") # 向量数据库路径
FILE_HASH_PATH = os.path.join(CACHE_DIR, "file_hashes.json") # 文件哈希缓存路径

# 环境变量文件
ENV_PATH = os.path.join(PROJECT_ROOT, ".env") # 环境变量文件路径


# ═══════════════════════════════════════════
#  LLM 配置 — 支持运行时切换
# ═══════════════════════════════════════════

# 预设模型列表
MODEL_PRESETS = {
    "deepseek": {
        "name": "DeepSeek Chat",
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "max_tokens": 8192,
        "context_window": 65536,
    },
    "deepseek-r1": {
        "name": "DeepSeek R1",
        "model": "deepseek-reasoner",
        "base_url": "https://api.deepseek.com/v1",
        "max_tokens": 8192,
        "context_window": 65536,
    },
    "gpt-4o-mini": {
        "name": "GPT-4o Mini",
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
        "max_tokens": 16384,
        "context_window": 128000,
    },
    "gpt-4o": {
        "name": "GPT-4o",
        "model": "gpt-4o",
        "base_url": "https://api.openai.com/v1",
        "max_tokens": 16384,
        "context_window": 128000,
    },
    "qwen-max": {
        "name": "通义千问 Max",
        "model": "qwen-max",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "max_tokens": 8192,
        "context_window": 32768,
    },
    "qwen-plus": {
        "name": "通义千问 Plus",
        "model": "qwen-plus",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "max_tokens": 8192,
        "context_window": 131072,
    },
}

# 当前激活的模型（默认 deepseek）
DEFAULT_MODEL_KEY = os.getenv("LLM_MODEL_KEY", "deepseek")

# 构建当前 LLM 配置
_initial_model_key = DEFAULT_MODEL_KEY
_current_model_config = dict(MODEL_PRESETS.get(_initial_model_key, MODEL_PRESETS["deepseek"]))
# 允许环境变量覆盖
_current_model_config["temperature"] = float(os.getenv("LLM_TEMPERATURE", "0.1"))


def get_current_llm_config() -> dict:
    """获取当前 LLM 配置"""
    return dict(_current_model_config)

def set_current_model(model_key: str) -> bool:
    """切换到指定预设模型"""
    global _current_model_config
    if model_key not in MODEL_PRESETS:
        return False
    cfg = dict(MODEL_PRESETS[model_key])
    cfg["temperature"] = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    _current_model_config = cfg
    return True


def list_available_models() -> list[dict]:
    """列出所有可用模型"""
    result = []
    for key, cfg in MODEL_PRESETS.items():
        is_current = key == _current_model_config.get("model_key", DEFAULT_MODEL_KEY)
        result.append({
            "key": key,
            "name": cfg["name"],
            "context_window": cfg["context_window"],
            "active": is_current,
        })
    return result


# ═══════════════════════════════════════════
#  Token 估算常量
# ═══════════════════════════════════════════

# 中文 Token 估算：约 1.5 token/字
TOKEN_RATIO_ZH = 1.5
# 英文 Token 估算：约 1.3 token/词
TOKEN_RATIO_EN = 1.3


# ═══════════════════════════════════════════
#  检索配置
# ═══════════════════════════════════════════

RETRIEVAL = {
    # 分块大小
    "max_chars_per_chunk": int(os.getenv("CHUNK_SIZE", "2000")),
    
    # 各阶段候选数量
    "hybrid_top_k": int(os.getenv("HYBRID_TOP_K", "20")),
    "rerank_top_k": int(os.getenv("RERANK_TOP_K", "10")),
    "final_top_k": int(os.getenv("FINAL_TOP_K", "5")),
    
    # 融合权重（关键词 : 向量）
    "keyword_weight": float(os.getenv("KEYWORD_WEIGHT", "0.6")),
    "vector_weight": float(os.getenv("VECTOR_WEIGHT", "0.4")),
}

# ═══════════════════════════════════════════
#  嵌入模型配置
# ═══════════════════════════════════════════

EMBEDDING_CONFIG = {
    "model_name": os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
    "hf_mirror": os.getenv("HF_ENDPOINT", "https://hf-mirror.com"),
    "download_timeout": int(os.getenv("EMBEDDING_TIMEOUT", "15")),
}

RERANKER_CONFIG = {
    "model_name": os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    "max_text_length": int(os.getenv("RERANKER_TEXT_LENGTH", "512")),
    "load_timeout": int(os.getenv("RERANKER_TIMEOUT", "120")),
    "show_progress": os.getenv("RERANKER_PROGRESS", "false").lower() == "true",
}


# ═══════════════════════════════════════════
#  错误处理配置
# ═══════════════════════════════════════════

ERROR_HANDLING = {
    "llm_retry_count": int(os.getenv("LLM_RETRY", "3")),
    "llm_retry_base_delay": float(os.getenv("LLM_RETRY_DELAY", "1.0")), # 初始重试延迟（秒）
    "llm_retry_backoff": float(os.getenv("LLM_RETRY_BACKOFF", "2.0")), # 指数退避系数
    
    "auto_recover_seconds": float(os.getenv("AUTO_RECOVER", "300")), # 自动恢复时间间隔（秒）
    "degrade_threshold": int(os.getenv("DEGRADE_THRESHOLD", "3")), # 降级阈值（秒）
}


# ═══════════════════════════════════════════
#  缓存配置
# ═══════════════════════════════════════════

CACHE_CONFIG = {
    "enabled": os.getenv("CACHE_ENABLED", "true").lower() == "true", # 是否启用缓存
    "query_cache_max": int(os.getenv("QUERY_CACHE_MAX", "200")), # 最大缓存查询数量
    "log_enabled": os.getenv("LOG_ENABLED", "true").lower() == "true", # 是否启用日志记录
}


# ═══════════════════════════════════════════
#  会话配置
# ═══════════════════════════════════════════

SESSION_CONFIG = {
    "stream_delay": float(os.getenv("STREAM_DELAY", "0.015")), # 流式输出延迟（秒）
    "default_session_id": os.getenv("DEFAULT_SESSION", "1"), # 默认会话 ID
}


# ═══════════════════════════════════════════
#  工具函数: 打印当前配置
# ═══════════════════════════════════════════

def print_config():
    """打印当前配置摘要"""
    print("=" * 60)
    print("📋 系统配置")
    print("=" * 60)
    
    sections = [
        ("LLM", get_current_llm_config()),
        ("检索", RETRIEVAL),
        ("嵌入模型", EMBEDDING_CONFIG),
        ("重排序", RERANKER_CONFIG),
        ("错误处理", ERROR_HANDLING),
        ("缓存", CACHE_CONFIG),
    ]
    
    for name, cfg in sections:
        print(f"\n  [{name}]")
        for key, value in cfg.items():
            print(f"    {key}: {value}")
    
    print(f"\n  路径:")
    print(f"    项目根目录: {PROJECT_ROOT}")
    print(f"    文档目录: {DOCS_DIR}")
    print(f"    缓存目录: {CACHE_DIR}")
    print(f"    模型缓存: {MODEL_CACHE_DIR}")
    print("=" * 60)
