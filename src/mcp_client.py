"""
MCP (Model Context Protocol) Client — 轻量实现
通过子进程 stdio 与 MCP Server 通信，支持工具发现与调用。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from typing import Any, Optional
from queue import Queue
from langchain_core.tools import BaseTool, tool as langchain_tool_decorator


# ═══════════════════════════════════════════
#  MCP Client 异常
# ═══════════════════════════════════════════

class MCPClientError(Exception):
    """MCP Client 通用异常"""
    pass


class MCPConnectionError(MCPClientError):
    """MCP 连接异常"""
    pass


class MCPToolCallError(MCPClientError):
    """MCP 工具调用异常"""
    pass


# ═══════════════════════════════════════════
#  JSON-RPC 传输层
# ═══════════════════════════════════════════

class StdioTransport:
    """
    通过子进程 stdio 实现 JSON-RPC 传输。

    维护一个子进程，进程的 stdin/stdout 分别用于发送请求和接收响应。
    使用 request_id 映射匹配请求和响应。
    """

    def __init__(self, cmd: str, cwd: str = None, env: dict = None):
        self.cmd = cmd
        self.cwd = cwd or os.getcwd()
        self.env = env
        self._process: Optional[subprocess.Popen] = None
        self._request_id = 0
        self._pending: dict[int, Queue] = {}  # id → Queue
        self._reader_thread: Optional[threading.Thread] = None
        self._running = False

    def connect(self):
        """启动子进程并建立连接"""
        env = os.environ.copy()
        if self.env:
            env.update(self.env)

        self._process = subprocess.Popen(
            self.cmd,
            shell=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.cwd,
            env=env,
            text=True,
            bufsize=1,  # 行缓冲
        )

        if self._process.stdout is None:
            raise MCPConnectionError("子进程 stdout 不可用")

        self._running = True
        self._reader_thread = threading.Thread(
            target=self._read_loop,
            daemon=True,
        )
        self._reader_thread.start()

        # 启动 stderr 读取线程（只打日志）
        if self._process.stderr:
            stderr_thread = threading.Thread(
                target=self._stderr_loop,
                daemon=True,
            )
            stderr_thread.start()

    def _stderr_loop(self):
        """读取子进程 stderr 并打印"""
        try:
            for line in self._process.stderr:
                if line.strip():
                    print(f"  [MCP Server] {line.strip()}", file=sys.stderr)
        except Exception:
            pass

    def _read_loop(self):
        """后台读取 stdout 并根据 id 分发响应"""
        try:
            for line in self._process.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue

                msg_id = msg.get("id")
                if msg_id is not None and msg_id in self._pending:
                    self._pending[msg_id].put(msg)
        except Exception:
            pass
        finally:
            self._running = False
            # 通知所有等待的请求
            for q in self._pending.values():
                q.put(None)

    def send_request(self, method: str, params: dict = None) -> dict:
        """
        发送 JSON-RPC 请求并等待响应。

        Args:
            method: 方法名
            params: 参数

        Returns:
            响应中的 result 部分

        Raises:
            MCPToolCallError: 如果返回错误
        """
        if not self._running or self._process is None:
            raise MCPConnectionError("MCP 连接未建立")

        self._request_id += 1
        req_id = self._request_id
        request = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if params:
            request["params"] = params

        # 创建等待队列
        q = Queue()
        self._pending[req_id] = q

        try:
            # 发送请求
            line = json.dumps(request, ensure_ascii=False) + "\n"
            self._process.stdin.write(line)
            self._process.stdin.flush()

            # 等待响应（超时 30 秒）
            response = q.get(timeout=30)
            if response is None:
                raise MCPConnectionError("连接已关闭")

            if "error" in response:
                err = response["error"]
                err_msg = err.get("message", "未知错误")
                err_code = err.get("code", -1)
                raise MCPToolCallError(f"[{err_code}] {err_msg}")

            return response.get("result", {})

        except MCPToolCallError:
            raise
        except Exception as e:
            if isinstance(e, MCPConnectionError):
                raise
            raise MCPConnectionError(f"请求超时或失败: {e}")
        finally:
            self._pending.pop(req_id, None)

    def close(self):
        """关闭连接"""
        self._running = False
        if self._process:
            try:
                self._process.terminate()
                self._process.wait(timeout=5)
            except Exception:
                self._process.kill()
            self._process = None


# ═══════════════════════════════════════════
#  MCP Client 主类
# ═══════════════════════════════════════════

class MCPClient:
    """
    MCP Client — 连接 MCP Server，发现并调用工具。

    用法:
        client = MCPClient("python3 -m src.mcp_server")
        client.connect()
        tools = client.list_tools()   # → [{"name": "...", ...}]
        result = client.call_tool("calculate_hka_angle", {"hip_angle": 85, ...})
        client.disconnect()
    """

    def __init__(self, server_command: str, server_name: str = None):
        self.server_command = server_command
        self.server_name = server_name or "mcp-server"
        self._transport: Optional[StdioTransport] = None
        self._connected = False
        self._cached_tools: list[dict] = []

    def connect(self):
        """连接到 MCP Server"""
        self._transport = StdioTransport(self.server_command)
        self._transport.connect()

        # 发送 initialize 请求
        result = self._transport.send_request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {
                "name": "orthopedic-navigation-mcp-client",
                "version": "1.0.0",
            },
        })

        # 发送 initialized 通知（无 id，不等待响应）
        self._send_notification("notifications/initialized", {})

        self._connected = True
        return result

    def disconnect(self):
        """断开连接"""
        if self._transport:
            self._transport.close()
        self._connected = False
        self._cached_tools = []

    def _send_notification(self, method: str, params: dict = None):
        """发送通知（不等待响应）"""
        if not self._transport or not self._transport._process:
            return
        notification = {
            "jsonrpc": "2.0",
            "method": method,
        }
        if params:
            notification["params"] = params
        try:
            line = json.dumps(notification, ensure_ascii=False) + "\n"
            self._transport._process.stdin.write(line)
            self._transport._process.stdin.flush()
        except Exception:
            pass

    def list_tools(self) -> list[dict]:
        """获取 MCP Server 提供的能力列表"""
        result = self._transport.send_request("tools/list", {})
        self._cached_tools = result.get("tools", [])
        return self._cached_tools

    def call_tool(self, name: str, arguments: dict = None) -> Any:
        """
        调用 MCP Server 上的工具。

        Args:
            name: 工具名
            arguments: 参数字典

        Returns:
            工具执行结果的 content 列表
        """
        result = self._transport.send_request("tools/call", {
            "name": name,
            "arguments": arguments or {},
        })
        return result.get("content", [])

    def get_tool_schemas(self) -> list[dict]:
        """获取缓存的工具 Schema"""
        return self._cached_tools

    def to_langchain_tools(self, verbose: bool = False) -> list[BaseTool]:
        """
        将 MCP Server 暴露的工具转换为 LangChain BaseTool 列表，
        这样可以直接注册到 ReAct Agent。

        工作原理：
        1. 调用 MCP Server 的 tools/list 获取工具 Schema
        2. 为每个工具创建一个继承 BaseTool 的子类
        3. 子类的 _run 方法通过 MCPClient.call_tool 调用远端工具
        """
        tools = self.list_tools()
        langchain_tools = []

        for tool_schema in tools:
            name = tool_schema["name"]
            description = tool_schema.get("description", "")
            input_schema = tool_schema.get("inputSchema", {})

            if verbose:
                print(f"  📦 MCP 工具发现: {name}")

            # 解析参数
            props = input_schema.get("properties", {})
            required = input_schema.get("required", [])
            type_map = {
                "string": str, "number": float, "integer": int,
                "boolean": bool, "array": list, "object": dict,
            }

            # 用工厂函数创建独立类（避免闭包共享）
            tool = _create_mcp_tool(
                tool_name=name,
                tool_description=description,
                mcp_client=self,
                props=props,
                required=required,
                type_map=type_map,
            )
            langchain_tools.append(tool)

        return langchain_tools


def _create_mcp_tool(
    tool_name: str,
    tool_description: str,
    mcp_client: MCPClient,
    props: dict,
    required: list,
    type_map: dict,
) -> BaseTool:
    """
    工厂函数：为单个 MCP 工具创建独立的 BaseTool 子类实例。
    用函数作用域隔离每个工具的 name/client，避免 Python 闭包共享问题。
    """
    class _MCPTool(BaseTool):
        """通过 MCP 协议调用的远程工具"""

        name: str = tool_name
        description: str = tool_description

        class Config:
            underscore_attrs_are_private = False
            extra = "allow"

        def _run(self, **kwargs) -> str:
            try:
                arguments = {k: v for k, v in kwargs.items() if v is not None}
                content_list = mcp_client.call_tool(tool_name, arguments)
                texts = [
                    c.get("text", "") for c in content_list
                    if c.get("type") == "text"
                ]
                return "\n".join(texts) if texts else "（工具返回空结果）"
            except Exception as e:
                return f"⚠️ MCP 工具调用失败: {e}"

        async def _arun(self, **kwargs) -> str:
            return self._run(**kwargs)

    # 构建 args_schema
    if props:
        try:
            from pydantic import BaseModel, Field, create_model
            fields = {}
            for pname, pdef in props.items():
                ptype = type_map.get(pdef.get("type", "string"), str)
                pdesc = pdef.get("description", "")
                # 必填参数用 default=...(省略号)，可选参数用 default=None
                if pname in required:
                    fields[pname] = (ptype, Field(..., description=pdesc))
                else:
                    fields[pname] = (ptype, Field(None, description=pdesc))
            if fields:
                schema_model = create_model(f"{tool_name}_args", **fields)
                _MCPTool.args_schema = schema_model
        except Exception:
            pass

    return _MCPTool()


# ═══════════════════════════════════════════
#  MCP 工具注册器（供 agent 使用）
# ═══════════════════════════════════════════

class MCPToolRegistry:
    """
    MCP 工具注册器 — 管理多个 MCP Server 的连接与工具发现。

    用法:
        registry = MCPToolRegistry()
        registry.register_server("ortho", "python3 -m src.mcp_server")
        registry.connect_all()
        all_tools = registry.get_all_langchain_tools()
        # → 将 all_tools 合并到 agent 的工具列表
    """

    def __init__(self):
        self._clients: dict[str, MCPClient] = {}

    def register_server(self, name: str, command: str):
        """注册一个 MCP Server"""
        self._clients[name] = MCPClient(command, server_name=name)

    def connect_all(self, verbose: bool = True) -> list[str]:
        """连接所有已注册的 Server，返回连接成功的列表"""
        connected = []
        for name, client in self._clients.items():
            try:
                client.connect()
                tools = client.list_tools()
                if verbose:
                    print(f"✅ MCP [{name}] 已连接 (发现 {len(tools)} 个工具)")
                connected.append(name)
            except Exception as e:
                if verbose:
                    print(f"❌ MCP [{name}] 连接失败: {e}")
        return connected

    def disconnect_all(self):
        """断开所有连接"""
        for name, client in self._clients.items():
            try:
                client.disconnect()
            except Exception:
                pass

    def get_all_langchain_tools(self, verbose: bool = False) -> list[BaseTool]:
        """从所有 Server 获取 LangChain 工具列表"""
        all_tools = []
        for name, client in self._clients.items():
            try:
                tools = client.to_langchain_tools(verbose=verbose)
                if verbose:
                    print(f"  📦 [{name}] 注册了 {len(tools)} 个 MCP 工具")
                all_tools.extend(tools)
            except Exception as e:
                if verbose:
                    print(f"  ⚠️ [{name}] 获取工具失败: {e}")
        return all_tools

    def get_client(self, name: str) -> Optional[MCPClient]:
        """按名称获取 MCP Client"""
        return self._clients.get(name)

    def __enter__(self):
        self.connect_all(verbose=False)
        return self

    def __exit__(self, *args):
        self.disconnect_all()
