"""
骨科导航助手 Agent 项目

提供统一的导入入口，简化外部模块的导入路径。
所有导入均为惰性加载，仅在首次访问时触发。
"""

__all__ = [
    # Agent
    "OrthopedicAgent",
    "get_agent",
    "create_session",
    "list_sessions",
    "get_session_info",
    "delete_session",
    # Tools
    "calculate_hka_angle",
    "calculate_force_line_intersection",
    "get_bone_fracture_info",
    "get_ndi_camera_setup_guide",
    "get_hto_surgery_overview",
    # RAG
    "OrthopedicRAG",
    "get_rag",
    # Utils
    "load_env_file",
    "validate_api_keys",
    "print_welcome_message",
    "print_answer",
    "log",
    "degradation",
    "get_error_summary",
    "TokenTracker",
    "token_tracker",
    "FeedbackStore",
    # Config
    "get_current_llm_config",
    "set_current_model",
    "list_available_models",
    "MODEL_PRESETS",
    "print_config",
]

_import_map = {
    # Agent
    "OrthopedicAgent": ".agent_orthopedic",
    "get_agent": ".agent_orthopedic",
    "create_session": ".agent_orthopedic",
    "list_sessions": ".agent_orthopedic",
    "get_session_info": ".agent_orthopedic",
    "delete_session": ".agent_orthopedic",
    # Tools
    "calculate_hka_angle": ".tools_orthopedic",
    "calculate_force_line_intersection": ".tools_orthopedic",
    "get_bone_fracture_info": ".tools_orthopedic",
    "get_ndi_camera_setup_guide": ".tools_orthopedic",
    "get_hto_surgery_overview": ".tools_orthopedic",
    # RAG
    "OrthopedicRAG": ".rag_orthopedic",
    "get_rag": ".rag_orthopedic",
    # Utils
    "load_env_file": ".utils_orthopedic",
    "validate_api_keys": ".utils_orthopedic",
    "print_welcome_message": ".utils_orthopedic",
    "print_answer": ".utils_orthopedic",
    "log": ".utils_orthopedic",
    "degradation": ".utils_orthopedic",
    "get_error_summary": ".utils_orthopedic",
    "TokenTracker": ".utils_orthopedic",
    "token_tracker": ".utils_orthopedic",
    "FeedbackStore": ".utils_orthopedic",
    # Config
    "get_current_llm_config": ".config",
    "set_current_model": ".config",
    "list_available_models": ".config",
    "MODEL_PRESETS": ".config",
    "print_config": ".config",
}


def __getattr__(name):
    """惰性加载：首次访问时导入对应的模块"""
    if name in _import_map:
        import importlib
        mod = importlib.import_module(_import_map[name], __package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
