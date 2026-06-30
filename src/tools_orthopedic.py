"""
骨科导航工具模块 - 定义 Agent 可调用的骨科专业工具
"""
from typing import Optional
from langchain.tools import tool
import math


@tool # 定义一个工具，用于计算 HKA 角，装饰器语法，将普通函数转换为Agent可以调用的工具。
#可以自动生成工具描述
#可以自动验证输入参数的类型
#可以让Agent根据输入参数自动调用该工具
def calculate_hka_angle(hip_angle: float, knee_angle: float) -> str:
    """
    计算 HKA（髋-膝-踝）角
    
    术前 HKA = 180° - (股骨机械轴与胫骨机械轴在冠状面上的投影夹角)
    
    Args:
        hip_angle: 股骨机械轴与冠状面夹角（度）
        knee_angle: 胫骨机械轴与冠状面夹角（度）
    
    Returns:
        HKA 角计算结果
    """
    hka = 180.0 - abs(hip_angle - knee_angle)
    
    interpretation = ""
    if hka > 185:
        interpretation = "膝内翻（膝内翻畸形）"
    elif hka < 175:
        interpretation = "膝外翻（膝外翻畸形）"
    else:
        interpretation = "正常范围"
    
    return f"HKA 角: {hka:.2f}°\n临床意义: {interpretation}"


@tool
def calculate_force_line_intersection(ha_start: list, ha_end: list, lm_start: list, lm_end: list) -> str:
    """
    计算下肢力线(HA)与胫骨平台线(LM)的交点位置和百分比
    
    Args:
        ha_start: 下肢力线起点 [x, y]，即 Hip_centre 投影
        ha_end: 下肢力线终点 [x, y]，即 ankle_centre 投影
        lm_start: 胫骨平台线起点 [x, y]，即 L 点
        lm_end: 胫骨平台线终点 [x, y]，即 M 点
    
    Returns:
        交点位置和百分比
    """
    # 解直线交点
    x1, y1 = ha_start
    x2, y2 = ha_end
    x3, y3 = lm_start
    x4, y4 = lm_end
    
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-10:
        return "错误：两直线平行，无交点"
    
    # 交点坐标
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    
    # 计算在 LM 线上的百分比
    lm_dx = x4 - x3
    lm_dy = y4 - y3
    t = 0
    if abs(lm_dx) > abs(lm_dy):
        if abs(lm_dx) > 1e-10:
            t = (px - x3) / lm_dx
    else:
        if abs(lm_dy) > 1e-10:
            t = (py - y3) / lm_dy
    
    percentage = t * 100
    
    # 状态判断
    status = ""
    color = ""
    if 50 <= percentage <= 55:
        status = "最优位置"
        color = "绿色 🟢"
    elif 55 < percentage <= 60:
        status = "次优位置"
        color = "蓝色 🔵"
    elif 60 < percentage <= 65:
        status = "危险位置"
        color = "红色 🔴"
    elif percentage < 50:
        status = "偏向外侧"
        color = "黄色 🟡"
    else:
        status = "严重偏离"
        color = "红色 🔴"
    
    return f"""下肢力线(HA)与胫骨平台线(LM)交点计算结果：

📍 交点坐标: ({px:.2f}, {py:.2f})
📊 交点位置: 距 L 点 {percentage:.2f}%（从 L 到 M 方向）
🎯 状态评估: {status} ({color})

临床参考：
- 50%-55%：✅ 最优位置（绿色）
- 55%-60%：⚠️ 次优位置（蓝色）
- 60%-65%：❌ 危险位置（红色）"""


@tool
def get_bone_fracture_info(fracture_type: str) -> str:
    """
    查询特定骨折类型的基本信息（模拟数据，用于参考）
    
    Args:
        fracture_type: 骨折类型名称，如 "股骨颈骨折"、"胫骨平台骨折"、"踝关节骨折"
    
    Returns:
        骨折基本信息
    """
    info = {
        "股骨颈骨折": """股骨颈骨折基本分型：
┌──────────────┬──────────────────────────────┐
│  分型系统     │  说明                         │
├──────────────┼──────────────────────────────┤
│ Garden I型   │ 不完全骨折，嵌插型             │
│ Garden II型  │ 完全骨折，无移位              │
│ Garden III型 │ 完全骨折，部分移位            │
│ Garden IV型  │ 完全骨折，完全移位            │
└──────────────┴──────────────────────────────┘

治疗方案选择：
- 无移位（Garden I-II）：空心钉内固定
- 移位型（Garden III-IV）：人工髋关节置换（>65岁）
- 年轻患者：闭合复位空心钉内固定""",
        
        "胫骨平台骨折": """胫骨平台骨折 Schatzker 分型：
┌──────────────┬──────────────────────────────┐
│  分型         │  描述                         │
├──────────────┼──────────────────────────────┤
│ I型          │ 外侧平台劈裂                 │
│ II型         │ 外侧平台劈裂+塌陷            │
│ III型        │ 外侧平台中央塌陷             │
│ IV型         │ 内侧平台骨折                 │
│ V型          │ 双髁骨折                     │
│ VI型         │ 平台骨折+干骺端分离          │
└──────────────┴──────────────────────────────┘

手术要点：恢复关节面平整、力线矫正、坚强内固定""",
        
        "踝关节骨折": """踝关节骨折 Lauge-Hansen 分型：
┌──────────────────┬──────────────────────────┐
│  分型             │  损伤机制                 │
├──────────────────┼──────────────────────────┤
│ 旋后-内收型      │ 旋后位内收力             │
│ 旋后-外旋型      │ 旋后位外旋力（最常见）   │
│ 旋前-外展型      │ 旋前位外展力             │
│ 旋前-外旋型      │ 旋前位外旋力             │
└──────────────────┴──────────────────────────┘

AO/OTA 分型：A型（单踝）、B型（双踝）、C型（三踝）"""
    }
    
    return info.get(fracture_type, f"暂无「{fracture_type}」的详细分型数据。请查询知识库文档获取更完整的信息。")


@tool
def get_ndi_camera_setup_guide() -> str:
    """
    获取 NDI Polaris 光学追踪相机的连接与配置指南
    """
    return """NDI Polaris 光学追踪相机配置指南：

1️⃣ 网络配置
   - IP 地址：169.254.x.x（自动IP）
   - 子网掩码：255.255.0.0
   - 主机名：根据实际设备设置（如 "NDI-Polaris"）

2️⃣ ROM 文件配置
   - 工具 ROM 文件放在 resources/rom_files/ 目录
   - 每个工具对应一个 .rom 文件
   - 在 ToolManager 中注册工具时关联 ROM 文件

3️⃣ 连接流程
   1. 确保 NDI 设备电源已开启
   2. 将设备连接到同一网络（直连或交换机）
   3. 启动导航软件，自动检测设备
   4. 如未自动连接，手动配置 IP 后重试

4️⃣ 常见问题
   - 连接失败：检查网络配置和防火墙
   - 数据不稳定：检查 Marker 是否遮挡或反光
   - 精度下降：重新标定相机"""


@tool
def get_hto_surgery_overview() -> str:
    """
    获取 HTO（高位胫骨截骨）手术概述信息
    """
    return """HTO（高位胫骨截骨）手术导航系统概述：

📋 手术目标
   修正下肢力线，使下肢力线穿过胫骨平台内侧缘与外侧缘连线的中点

🦴 关键解剖点
   - Hip_centre（髋中心）：股骨中心点，下肢力线上端基准
   - ankle_centre（踝中心）：踝关节中心，下肢力线下端基准
   - Tibia_centre（胫骨中心）：胫骨核心矫正点位

🔧 手术步骤
   Step 1️⃣：截骨（胫骨平台下方 3-5cm）
   Step 2️⃣：安装 TP_marker（骨针固定于胫骨近端）
   Step 3️⃣：安装 TD_marker（抱踝装置固定于脚踝）
   Step 4️⃣：摇腿采集数据 → 计算 Hip_centre
   Step 5️⃣：拍摄 X 光正位片 → 选点（L、M）
   Step 6️⃣：截骨撑开 → 实时导航力线

📐 力线评估标准
   - 50%-55% 绿色 ✅ 最优位置
   - 55%-60% 蓝色 ⚠️ 次优位置
   - 60%-65% 红色 ❌ 危险位置

🛠️ 涉及硬件
   - NDI Polaris 光学定位相机
   - TP_marker（胫骨近端定位阵列）
   - TD_marker（踝关节定位阵列）
   - C 臂 X 光机"""


@tool
def web_search(query: str) -> str:
    """
    联网搜索实时信息，用于补充知识库之外的最新骨科资讯、文献、临床指南等。
    当用户问及最新进展、2025/2026 趋势、实时数据时使用。

    Args:
        query: 搜索查询语句
    """
    import urllib.parse, urllib.request, re
    try:
        encoded = urllib.parse.quote(query)
        url = f"https://html.duckduckgo.com/html/?q={encoded}"
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
        })
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        snippets = re.findall(
            r'<a[^>]*class="result__a"[^>]*>(.*?)</a>.*?<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
            html, re.DOTALL
        )
        if not snippets:
            return "未找到相关搜索结果"
        results = []
        for i, (title, snippet) in enumerate(snippets[:5]):
            title_clean = re.sub(r'<[^>]+>', '', title).strip()
            snippet_clean = re.sub(r'<[^>]+>', '', snippet).strip()
            results.append(f"{i+1}. {title_clean}\n   {snippet_clean}")
        return "\n\n".join(results)
    except Exception as e:
        return f"联网搜索失败: {e}"
