#!/usr/bin/env python3
"""
骨科导航 MCP Server 入口

用法:
    python3 main_mcp.py                    # 启动 MCP Server（stdio 模式）
    python3 main_mcp.py --test             # 测试 MCP Server 通信
    python3 main_mcp.py --discover         # 从配置加载并发现工具
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_server():
    """启动 MCP Server"""
    from src.mcp_server import run_mcp_server
    run_mcp_server()
    return 0


def test_mcp_communication():
    """
    测试 MCP Server — 通过子进程启动 server，发送工具发现和调用请求。
    """
    import subprocess

    print("=" * 60)
    print("🔬 MCP Server 通信测试")
    print("=" * 60)

    # 启动 MCP Server 子进程
    server_cmd = [sys.executable, "-m", "src.mcp_server"]
    proc = subprocess.Popen(
        server_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=os.path.dirname(os.path.abspath(__file__)),
        text=True,
        bufsize=1,
    )

    def send(msg: dict) -> dict:
        """发送消息并接收响应"""
        line = json.dumps(msg, ensure_ascii=False) + "\n"
        proc.stdin.write(line)
        proc.stdin.flush()
        resp_line = proc.stdout.readline()
        return json.loads(resp_line.strip())

    try:
        # 1. initialize
        print("\n1️⃣  Initialize...")
        resp = send({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "1.0"},
            },
        })
        assert "result" in resp, f"initialize 失败: {resp}"
        server_info = resp["result"].get("serverInfo", {})
        print(f"   ✅ Server: {server_info.get('name')} v{server_info.get('version')}")

        # 2. tools/list
        print("\n2️⃣  List tools...")
        resp = send({
            "jsonrpc": "2.0", "id": 2, "method": "tools/list",
        })
        assert "result" in resp, f"tools/list 失败: {resp}"
        tools = resp["result"].get("tools", [])
        print(f"   ✅ 发现 {len(tools)} 个工具:")
        for t in tools:
            name = t["name"]
            input_schema = t.get("inputSchema", {})
            props = list(input_schema.get("properties", {}).keys())
            req = input_schema.get("required", [])
            prop_str = f" 参数: {props}" if props else "  无参数"
            req_str = f" 必填: {req}" if req else ""
            print(f"      🔧 {name}{prop_str}{req_str}")

        # 3. tools/call — 测试 HTO 概述
        print("\n3️⃣  Call: get_hto_surgery_overview...")
        resp = send({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "get_hto_surgery_overview", "arguments": {}},
        })
        assert "result" in resp, f"tools/call 失败: {resp}"
        content = resp["result"].get("content", [])
        text = content[0].get("text", "")[:100] if content else ""
        print(f"   ✅ 返回结果 (前100字符): {text}...")

        # 4. tools/call — 测试骨折分型
        print("\n4️⃣  Call: get_bone_fracture_info('股骨颈骨折')...")
        resp = send({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {
                "name": "get_bone_fracture_info",
                "arguments": {"fracture_type": "股骨颈骨折"},
            },
        })
        assert "result" in resp, f"tools/call 失败: {resp}"
        content = resp["result"].get("content", [])
        text = content[0].get("text", "")[:100] if content else ""
        print(f"   ✅ 返回结果: {text}...")

        print("\n" + "=" * 60)
        print("🎉 所有 MCP 通信测试通过！")
        print("=" * 60)

    finally:
        proc.terminate()
        proc.wait(timeout=5)

    return 0


def discover_tools():
    """从配置加载所有 MCP Server 并发现工具"""
    from src.mcp_client import MCPToolRegistry
    import json as _json

    config_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "mcp_servers_config.json"
    )

    if not os.path.exists(config_path):
        print(f"❌ 未找到配置文件: {config_path}")
        return 1

    with open(config_path, "r") as f:
        config = _json.load(f)

    registry = MCPToolRegistry()
    for server in config.get("servers", []):
        if server.get("enabled", True):
            registry.register_server(
                server["name"],
                server["command"],
            )

    connected = registry.connect_all(verbose=True)
    if not connected:
        print("❌ 没有 MCP Server 连接成功")
        return 1

    tools = registry.get_all_langchain_tools(verbose=True)
    print(f"\n📦 共获取 {len(tools)} 个 LangChain 工具")
    for t in tools:
        print(f"  🔧 {t.name}: {t.description[:60]}...")

    registry.disconnect_all()
    print("\n✅ 工具发现完成")
    return 0


def main():
    import sys as _sys
    args = _sys.argv[1:]

    if "--test" in args:
        return test_mcp_communication()
    elif "--discover" in args:
        return discover_tools()
    else:
        return run_server()


if __name__ == "__main__":
    sys.exit(main())
