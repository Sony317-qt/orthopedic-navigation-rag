"""
MCP (Model Context Protocol) Server — 轻量实现
通过 stdio 传输 JSON-RPC 2.0 消息，暴露骨科专业工具。

协议参考: https://spec.modelcontextprotocol.io
"""
from __future__ import annotations

import json
import sys
import traceback
from typing import Any, Callable


# ═══════════════════════════════════════════
#  MCP 协议常量
# ═══════════════════════════════════════════

JSON_RPC_VERSION = "2.0"
MCP_PROTOCOL_VERSION = "2024-11-05"

# 标准方法名
METHOD_INITIALIZE = "initialize"
METHOD_TOOLS_LIST = "tools/list"
METHOD_TOOLS_CALL = "tools/call"
METHOD_RESOURCES_LIST = "resources/list"
METHOD_RESOURCES_READ = "resources/read"
METHOD_NOTIFICATION_INITIALIZED = "notifications/initialized"


# ═══════════════════════════════════════════
#  JSON-RPC 消息构建
# ═══════════════════════════════════════════

def _make_request(id: int, method: str, params: dict = None) -> dict:
    """构建 JSON-RPC 请求"""
    msg = {
        "jsonrpc": JSON_RPC_VERSION,
        "id": id,
        "method": method,
    }
    if params:
        msg["params"] = params
    return msg


def _make_response(id: int, result: Any = None) -> dict:
    """构建 JSON-RPC 成功响应"""
    return {
        "jsonrpc": JSON_RPC_VERSION,
        "id": id,
        "result": result,
    }


def _make_error(id: int, code: int, message: str, data: Any = None) -> dict:
    """构建 JSON-RPC 错误响应"""
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {
        "jsonrpc": JSON_RPC_VERSION,
        "id": id,
        "error": err,
    }


def _send(msg: dict):
    """向 stdout 发送一条 JSON-RPC 消息"""
    line = json.dumps(msg, ensure_ascii=False)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


# ═══════════════════════════════════════════
#  工具 Schema 构建
# ═══════════════════════════════════════════

def langchain_tool_to_mcp_schema(tool) -> dict:
    """
    将 LangChain BaseTool 转换为 MCP Tool Schema。

    LangChain @tool 装饰器生成的工具自带 args_schema (Pydantic),
    我们可以从中提取 JSON Schema。
    """
    # 尝试从 args_schema 获取 JSON Schema
    schema = {
        "name": tool.name,
        "description": tool.description or "",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    }

    if hasattr(tool, "args_schema") and tool.args_schema is not None:
        try:
            # Pydantic v1: .schema()
            raw_schema = tool.args_schema.schema()
            if "properties" in raw_schema:
                # 过滤掉 Pydantic 内部字段
                props = {
                    k: v for k, v in raw_schema["properties"].items()
                    if k not in ("args", "kwargs", "name", "description")
                }
                schema["inputSchema"]["properties"] = props
            if "required" in raw_schema:
                req = [r for r in raw_schema["required"]
                       if r in schema["inputSchema"]["properties"]]
                schema["inputSchema"]["required"] = req
        except Exception:
            pass

    # fallback: 如果 schema 完全是空的，尝试从函数签名推断参数名
    if not schema["inputSchema"]["properties"]:
        import inspect
        try:
            sig = inspect.signature(tool.func if hasattr(tool, "func") else tool._run)
            for name, param in sig.parameters.items():
                if name in ("self", "kwargs", "args"):
                    continue
                prop = {"type": "string", "description": ""}
                if param.annotation != inspect.Parameter.empty:
                    # 类型映射
                    type_map = {
                        float: "number", int: "integer",
                        str: "string", bool: "boolean",
                        list: "array", dict: "object",
                    }
                    origin = getattr(param.annotation, "__origin__", param.annotation)
                    prop["type"] = type_map.get(origin, "string")
                    if origin == list:
                        prop["items"] = {"type": "string"}
                schema["inputSchema"]["properties"][name] = prop
                if param.default == inspect.Parameter.empty:
                    schema["inputSchema"]["required"].append(name)
        except Exception:
            pass

    return schema


# ═══════════════════════════════════════════
#  MCPServer 类
# ═══════════════════════════════════════════

class MCPServer:
    """
    轻量 MCP Server — 通过 stdio 与 MCP Client 通信。

    用法:
        server = MCPServer(tools=[tool1, tool2])
        server.run()  # 阻塞，监听 stdin
    """

    def __init__(self, tools: list, server_info: dict = None):
        self.tools = tools
        self.server_info = server_info or {
            "name": "orthopedic-navigation-mcp",
            "version": "1.0.0",
        }
        self._request_id = 0
        self._initialized = False

        # 构建工具列表（MCP Schema 格式）
        self._tool_schemas = [
            langchain_tool_to_mcp_schema(t) for t in self.tools
        ]

        # 工具查找表
        self._tool_map: dict[str, Any] = {}
        for t in self.tools:
            # 找到可调用的函数
            if hasattr(t, "func") and callable(t.func):
                self._tool_map[t.name] = t.func
            elif hasattr(t, "_run") and callable(t._run):
                self._tool_map[t.name] = t._run
            else:
                self._tool_map[t.name] = t

    # ── 协议方法 ──

    def _handle_initialize(self, params: dict) -> dict:
        """处理 initialize 请求"""
        self._initialized = True
        return {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {
                "tools": {},  # 声明支持 tools
                "resources": {},  # 声明支持 resources
            },
            "serverInfo": self.server_info,
        }

    def _handle_tools_list(self, params: dict = None) -> dict:
        """处理 tools/list 请求"""
        return {
            "tools": self._tool_schemas,
        }

    def _handle_tools_call(self, params: dict) -> dict:
        """处理 tools/call 请求"""
        name = params.get("name", "")
        arguments = params.get("arguments", {})

        if name not in self._tool_map:
            raise ValueError(f"未知工具: {name}")

        tool_fn = self._tool_map[name]
        result = tool_fn(**arguments)

        # 处理返回值——如果是字符串，包装成 content
        if isinstance(result, str):
            return {
                "content": [{"type": "text", "text": result}],
            }
        return {
            "content": [{"type": "text", "text": str(result)}],
        }

    def _handle_resources_list(self, params: dict = None) -> dict:
        """处理 resources/list 请求 — 返回资源列表"""
        return {"resources": []}

    # ── 消息分发 ──

    def _dispatch(self, msg: dict) -> dict | None:
        """
        分发一条 JSON-RPC 请求，返回响应。
        如果是 Notification（无 id），返回 None。
        """
        msg_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params", {})

        # Notification 不需要响应
        if msg_id is None:
            return None

        try:
            if method == METHOD_INITIALIZE:
                result = self._handle_initialize(params)
            elif method == METHOD_TOOLS_LIST:
                result = self._handle_tools_list(params)
            elif method == METHOD_TOOLS_CALL:
                result = self._handle_tools_call(params)
            elif method == METHOD_RESOURCES_LIST:
                result = self._handle_resources_list(params)
            elif method == METHOD_NOTIFICATION_INITIALIZED:
                # 纯通知，不需要响应
                return None
            else:
                return _make_error(msg_id, -32601, f"方法未找到: {method}")

            return _make_response(msg_id, result)

        except ValueError as e:
            return _make_error(msg_id, -32602, str(e))
        except TypeError as e:
            return _make_error(msg_id, -32602, f"参数错误: {e}")
        except Exception as e:
            return _make_error(
                msg_id, -32603, f"内部错误: {e}",
                data={"traceback": traceback.format_exc()},
            )

    # ── 主循环 ──

    def run(self):
        """启动 MCP Server，从 stdin 读取 JSON-RPC 请求"""
        import sys as _sys
        # 检查 stdin 是否为 TTY（交互式终端）
        if _sys.stdin.isatty():
            print("⚠️ MCP Server 通过 stdio 协议通信，不要在终端直接启动。", file=_sys.stderr)
            print("   正确用法：", file=_sys.stderr)
            print("     python3 main_mcp.py              # 子进程 stdio 模式", file=_sys.stderr)
            print("     python3 main_mcp.py --test       # 通信测试", file=_sys.stderr)
            print("     python3 main_mcp.py --discover   # 工具发现", file=_sys.stderr)
            _sys.exit(1)

        for line in _sys.stdin:
            line = line.strip()
            if not line:
                continue

            try:
                msg = json.loads(line)
            except json.JSONDecodeError as e:
                # 无法解析的 JSON，发送解析错误
                error_msg = _make_error(None, -32700, f"JSON 解析错误: {e}")
                _send(error_msg)
                continue

            response = self._dispatch(msg)
            if response is not None:
                _send(response)


# ═══════════════════════════════════════════
#  便捷启动
# ═══════════════════════════════════════════

def run_mcp_server(tools: list = None):
    """
    启动 MCP Server，默认使用所有骨科工具。
    此函数可以作为 CLI 入口点。
    """
    if tools is None:
        from .tools_orthopedic import (
            calculate_hka_angle, calculate_force_line_intersection,
            get_bone_fracture_info, get_ndi_camera_setup_guide,
            get_hto_surgery_overview, web_search,
        )
        tools = [
            calculate_hka_angle, calculate_force_line_intersection,
            get_bone_fracture_info, get_ndi_camera_setup_guide,
            get_hto_surgery_overview, web_search,
        ]

    server = MCPServer(tools=tools)
    server.run()


if __name__ == "__main__":
    run_mcp_server()
