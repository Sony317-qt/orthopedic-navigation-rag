#!/usr/bin/env python3
"""
骨科导航助手 - 功能测试脚本
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils_orthopedic import load_env_file, validate_api_keys, print_answer
from src.agent_orthopedic import get_agent


# 加载环境变量
load_env_file()

# 验证 API Key
if not validate_api_keys():
    exit(1)

# 初始化 Agent
print("正在初始化骨科导航助手...")
agent = get_agent(rebuild_rag=True)
print("初始化完成！\n")

# 测试用例
test_cases = [
    # 知识库测试 - 架构相关问题
    {
        "name": "知识库测试 - 系统架构",
        "question": "HTO导航系统的整体架构是什么样的？",
        "description": "测试知识库检索架构设计文档"
    },
    {
        "name": "知识库测试 - 相机模块",
        "question": "CameraDevice的状态机设计是怎样的？",
        "description": "测试知识库检索相机模块文档"
    },
    {
        "name": "知识库测试 - 开发进度",
        "question": "目前项目的开发进度到哪一步了？",
        "description": "测试知识库检索开发文档"
    },
    
    # 工具调用测试
    {
        "name": "工具测试 - HKA角计算",
        "question": "股骨机械轴与冠状面夹角为85度，胫骨机械轴与冠状面夹角为87度，计算HKA角",
        "description": "测试 calculate_hka_angle 工具"
    },
    {
        "name": "工具测试 - 骨折分型",
        "question": "股骨颈骨折的Garden分型有哪些？",
        "description": "测试 get_bone_fracture_info 工具"
    },
    {
        "name": "工具测试 - HTO手术概述",
        "question": "HTO手术的完整流程是怎样的？",
        "description": "测试 get_hto_surgery_overview 工具"
    },
    
    # 混合测试
    {
        "name": "混合测试 - 综合查询",
        "question": "NDI相机怎么连接？如果连接失败怎么办？",
        "description": "测试知识库检索 + 工具混合调用"
    }
]

# 运行测试
print("=" * 80)
print("开始运行骨科导航助手测试用例")
print("=" * 80)
print()

for i, test_case in enumerate(test_cases, 1):
    print(f"【测试 {i}/{len(test_cases)}】{test_case['name']}")
    print(f"描述：{test_case['description']}")
    print(f"问题：{test_case['question']}")
    print()
    
    answer = agent.query(test_case['question'])
    
    print_answer(answer)
    print()

print("=" * 80)
print("所有测试完成！")
print("=" * 80)
