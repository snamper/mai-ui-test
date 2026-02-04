"""
MAI-UI FastAPI 测试服务
用于测试 Ollama 部署的 MAI-UI 2B 模型

启动方式: uvicorn mai_ui_server:app --host 0.0.0.0 --port 8080 --reload
"""

import base64
import json
import re
from io import BytesIO
from typing import Any, Dict, Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel

# ============ 配置 ============
OLLAMA_URL = "http://192.168.3.130:11434"  # Ollama 服务地址
MODEL_NAME = "Maternion/mai-ui:2b"  # 模型名称
SCALE_FACTOR = 999  # 坐标缩放因子

# ============ FastAPI 应用 ============
app = FastAPI(
    title="MAI-UI API",
    description="""
## MAI-UI 元素定位服务

基于视觉语言模型的 GUI 元素定位 API。

### 功能
- 🎯 **元素检测**: 根据描述定位 UI 元素
- 📍 **坐标转换**: 返回归一化坐标 (0-999)
- 🔧 **多模型支持**: 支持 2B/8B 模型切换

### 文档
- [Swagger UI](/docs) - 交互式 API 文档
- [ReDoc](/redoc) - API 参考文档
    """,
    version="1.1.0",
    contact={
        "name": "MAI-UI Test Platform",
    },
    openapi_tags=[
        {"name": "检测", "description": "元素检测相关接口"},
        {"name": "系统", "description": "健康检查和模型验证"},
        {"name": "资源", "description": "示例图片等资源"},
    ]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============ 系统提示词 ============
GROUNDING_SYSTEM_PROMPT = """
You are a GUI grounding agent. 
## Task
Given a screenshot and the user's grounding instruction. Your task is to accurately locate a UI element based on the user's instructions.
First, you should carefully examine the screenshot and analyze the user's instructions, translate the user's instruction into a effective reasoning process, and then provide the final coordinate.
## Output Format
Return a json object with a reasoning process in <grounding_think></grounding_think> tags, a [x,y] format coordinate within <answer></answer> XML tags:
<grounding_think>...</grounding_think>
<answer>
{"coordinate": [x,y]}
</answer>
""".strip()


# ============ 数据模型 ============
class GroundingRequest(BaseModel):
    instruction: str
    image_base64: str


class GroundingResponse(BaseModel):
    success: bool
    thinking: Optional[str] = None
    coordinate: Optional[list] = None
    raw_response: Optional[str] = None
    error: Optional[str] = None


# ============ 工具函数 ============
def pil_to_base64(image: Image.Image) -> str:
    """将 PIL 图像转换为 base64 字符串"""
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def parse_grounding_response(text: str) -> Dict[str, Any]:
    """解析模型输出，提取思考过程和坐标"""
    text = text.strip()
    result = {
        "thinking": None,
        "coordinate": None,
    }

    # 提取思考内容
    think_pattern = r"<grounding_think>(.*?)</grounding_think>"
    think_match = re.search(think_pattern, text, re.DOTALL)
    if think_match:
        result["thinking"] = think_match.group(1).strip()

    # 提取答案内容
    answer_pattern = r"<answer>(.*?)</answer>"
    answer_match = re.search(answer_pattern, text, re.DOTALL)
    if answer_match:
        answer_text = answer_match.group(1).strip()
        try:
            answer_json = json.loads(answer_text)
            coordinates = answer_json.get("coordinate", [])
            if len(coordinates) == 2:
                # 将坐标从 SCALE_FACTOR 范围归一化到 [0, 1]
                point_x = coordinates[0] / SCALE_FACTOR
                point_y = coordinates[1] / SCALE_FACTOR
                result["coordinate"] = [point_x, point_y]
                result["coordinate_raw"] = coordinates
        except json.JSONDecodeError as e:
            result["error"] = f"JSON 解析错误: {e}"

    return result


async def call_ollama(instruction: str, image_base64: str) -> str:
    """调用 Ollama API"""
    # 使用 generate API (更可靠)
    prompt = f"""{GROUNDING_SYSTEM_PROMPT}

User instruction: {instruction}
"""
    
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "images": [image_base64],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "top_p": 1.0,
            "num_predict": 2048
        }
    }
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{OLLAMA_URL}/api/generate",
            json=payload
        )
        response.raise_for_status()
        result = response.json()
        return result.get("response", "")


# ============ API 端点 ============
@app.get("/", response_class=HTMLResponse)
async def root():
    """返回优化后的测试页面"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>MAI-UI 2B 测试平台</title>
        <meta charset="utf-8">
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body { 
                font-family: 'Segoe UI', Arial, sans-serif; 
                background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
                min-height: 100vh;
                color: #e0e0e0;
            }
            .header {
                background: rgba(0,0,0,0.3);
                padding: 15px 30px;
                display: flex;
                justify-content: space-between;
                align-items: center;
                border-bottom: 1px solid rgba(255,255,255,0.1);
            }
            .header h1 { font-size: 24px; color: #00d9ff; }
            .header .status { 
                padding: 8px 16px; 
                background: #28a745; 
                border-radius: 20px; 
                font-size: 12px;
            }
            .header-right {
                display: flex;
                align-items: center;
                gap: 15px;
            }
            .lang-btn {
                padding: 8px 16px;
                background: rgba(0,217,255,0.2);
                border: 1px solid #00d9ff;
                border-radius: 20px;
                color: #00d9ff;
                cursor: pointer;
                font-size: 12px;
                transition: all 0.3s;
            }
            .lang-btn:hover {
                background: rgba(0,217,255,0.4);
            }
            .container {
                display: flex;
                height: calc(100vh - 70px);
            }
            /* 左侧面板 - 场景选择 */
            .left-panel {
                width: 280px;
                background: rgba(0,0,0,0.2);
                padding: 20px;
                border-right: 1px solid rgba(255,255,255,0.1);
                overflow-y: auto;
            }
            .panel-title {
                font-size: 14px;
                color: #888;
                margin-bottom: 15px;
                text-transform: uppercase;
                letter-spacing: 1px;
            }
            .scenario-card {
                background: rgba(255,255,255,0.05);
                border: 1px solid rgba(255,255,255,0.1);
                border-radius: 10px;
                padding: 15px;
                margin-bottom: 12px;
                cursor: pointer;
                transition: all 0.3s;
            }
            .scenario-card:hover, .scenario-card.active {
                background: rgba(0,217,255,0.1);
                border-color: #00d9ff;
            }
            .scenario-card h3 { font-size: 14px; margin-bottom: 5px; color: #fff; }
            .scenario-card p { font-size: 12px; color: #888; }
            .panel-subtitle {
                font-size: 12px;
                color: #00d9ff;
                margin: 15px 0 10px 0;
                padding-left: 5px;
                border-left: 3px solid #00d9ff;
            }
            /* 中间面板 - 图片和输入 */
            .middle-panel {
                flex: 1;
                padding: 20px;
                display: flex;
                flex-direction: column;
            }
            .image-container {
                flex: 1;
                background: rgba(0,0,0,0.3);
                border-radius: 10px;
                display: flex;
                align-items: center;
                justify-content: center;
                position: relative;
                overflow: hidden;
                min-height: 400px;
            }
            #previewCanvas {
                max-width: 100%;
                max-height: 100%;
            }
            .upload-hint {
                color: #666;
                text-align: center;
            }
            .input-area {
                margin-top: 15px;
                display: flex;
                gap: 10px;
            }
            .input-area input {
                flex: 1;
                padding: 15px;
                border: 1px solid rgba(255,255,255,0.2);
                border-radius: 8px;
                background: rgba(0,0,0,0.3);
                color: #fff;
                font-size: 14px;
            }
            .input-area button {
                padding: 15px 30px;
                background: linear-gradient(135deg, #00d9ff, #0099cc);
                border: none;
                border-radius: 8px;
                color: #fff;
                font-weight: bold;
                cursor: pointer;
                transition: transform 0.2s;
            }
            .input-area button:hover { transform: scale(1.05); }
            .input-area button:disabled { 
                background: #444; 
                cursor: not-allowed;
                transform: none;
            }
            .image-info {
                display: flex;
                gap: 15px;
                padding: 10px 15px;
                background: rgba(0,0,0,0.3);
                border-radius: 6px;
                font-size: 12px;
                color: #888;
                margin-top: 10px;
            }
            .image-info span { display: flex; align-items: center; gap: 5px; }
            .image-container.dragover {
                border: 2px dashed #00d9ff;
                background: rgba(0,217,255,0.1);
            }
            .screen-settings {
                display: flex;
                align-items: center;
                gap: 10px;
                padding: 10px 15px;
                background: rgba(0,0,0,0.3);
                border-radius: 6px;
                font-size: 12px;
                color: #888;
                margin-top: 8px;
            }
            .screen-settings select {
                padding: 5px 10px;
                background: rgba(255,255,255,0.1);
                border: 1px solid rgba(255,255,255,0.2);
                border-radius: 4px;
                color: #fff;
                font-size: 12px;
            }
            .screen-settings input {
                padding: 5px;
                background: rgba(255,255,255,0.1);
                border: 1px solid rgba(255,255,255,0.2);
                border-radius: 4px;
                color: #fff;
                font-size: 12px;
            }
            .toolbar {
                display: flex;
                gap: 10px;
                margin-bottom: 10px;
            }
            .toolbar button {
                padding: 8px 16px;
                background: rgba(255,255,255,0.1);
                border: 1px solid rgba(255,255,255,0.2);
                border-radius: 5px;
                color: #fff;
                cursor: pointer;
                font-size: 12px;
            }
            .toolbar button:hover { background: rgba(255,255,255,0.2); }
            /* 右侧面板 - 结果 */
            .right-panel {
                width: 400px;
                background: rgba(0,0,0,0.2);
                padding: 20px;
                border-left: 1px solid rgba(255,255,255,0.1);
                overflow-y: auto;
            }
            .result-section {
                margin-bottom: 20px;
            }
            .result-section h3 {
                font-size: 12px;
                color: #888;
                margin-bottom: 10px;
                text-transform: uppercase;
            }
            .json-output {
                background: #0d1117;
                border-radius: 8px;
                padding: 15px;
                font-family: 'Consolas', monospace;
                font-size: 12px;
                white-space: pre-wrap;
                word-break: break-all;
                max-height: 300px;
                overflow-y: auto;
                border: 1px solid rgba(255,255,255,0.1);
            }
            .json-key { color: #79c0ff; }
            .json-string { color: #a5d6ff; }
            .json-number { color: #56d364; }
            .coordinate-list {
                display: flex;
                flex-direction: column;
                gap: 8px;
            }
            .coord-item {
                background: rgba(40,167,69,0.2);
                border: 1px solid #28a745;
                border-radius: 8px;
                padding: 10px;
                font-family: monospace;
            }
            .coord-item .label { font-size: 12px; color: #888; }
            .coord-item .value { font-size: 16px; color: #28a745; font-weight: bold; }
            .loading {
                display: flex;
                align-items: center;
                gap: 10px;
                color: #00d9ff;
            }
            .spinner {
                width: 20px;
                height: 20px;
                border: 2px solid rgba(0,217,255,0.3);
                border-top-color: #00d9ff;
                border-radius: 50%;
                animation: spin 1s linear infinite;
            }
            @keyframes spin { to { transform: rotate(360deg); } }
            /* 提示词指南样式 */
            .guide-section {
                margin-top: 20px;
                border: 1px solid rgba(255,255,255,0.1);
                border-radius: 8px;
                overflow: hidden;
            }
            .guide-header {
                background: rgba(0,217,255,0.1);
                padding: 12px 15px;
                cursor: pointer;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }
            .guide-header h3 { margin: 0; font-size: 14px; color: #00d9ff; }
            .guide-header span { font-size: 12px; color: #888; }
            .guide-content {
                padding: 15px;
                background: rgba(0,0,0,0.2);
            }
            .guide-category {
                margin-bottom: 15px;
            }
            .guide-category h4 {
                font-size: 13px;
                color: #fff;
                margin-bottom: 8px;
            }
            .guide-format {
                margin-bottom: 8px;
            }
            .guide-format code {
                background: rgba(0,217,255,0.1);
                padding: 5px 10px;
                border-radius: 4px;
                font-size: 12px;
                color: #00d9ff;
            }
            .guide-examples {
                display: flex;
                flex-wrap: wrap;
                gap: 6px;
            }
            .example {
                background: rgba(255,255,255,0.05);
                border: 1px solid rgba(255,255,255,0.1);
                padding: 4px 10px;
                border-radius: 15px;
                font-size: 11px;
                color: #ccc;
                cursor: pointer;
                transition: all 0.2s;
            }
            .example:hover {
                background: rgba(0,217,255,0.2);
                border-color: #00d9ff;
                color: #fff;
            }
            .guide-note {
                margin-top: 15px;
                padding: 10px;
                background: rgba(255,204,0,0.1);
                border-radius: 6px;
                font-size: 12px;
            }
            .guide-note ul {
                margin: 8px 0 0 20px;
                padding: 0;
            }
            .guide-note li {
                margin: 4px 0;
                color: #aaa;
            }
            /* 图片放大模态框 */
            .modal {
                display: none;
                position: fixed;
                z-index: 1000;
                left: 0;
                top: 0;
                width: 100%;
                height: 100%;
                background-color: rgba(0,0,0,0.9);
                cursor: zoom-out;
            }
            .modal-content {
                display: block;
                max-width: 90%;
                max-height: 90%;
                margin: auto;
                position: absolute;
                top: 50%;
                left: 50%;
                transform: translate(-50%, -50%);
            }
            .modal-close {
                position: absolute;
                top: 20px;
                right: 35px;
                color: #fff;
                font-size: 40px;
                cursor: pointer;
            }
            .param-hint {
                font-size: 10px;
                color: #666;
                margin-left: 5px;
            }
        </style>
    </head>
    <body>
        <!-- 图片放大模态框 -->
        <div id="imageModal" class="modal" onclick="closeModal()">
            <span class="modal-close">&times;</span>
            <img class="modal-content" id="modalImage">
        </div>
        
        <div class="header">
            <h1>🎯 MAI-UI 2B 测试平台</h1>
            <div class="header-right">
                <a href="/docs" class="lang-btn" style="text-decoration:none;" target="_blank">📡 API</a>
                <a href="/guide" class="lang-btn" style="text-decoration:none;">📖 指南</a>
                <button class="lang-btn" id="langBtn" onclick="toggleLanguage()">🇨🇳 中文</button>
                <div class="status" id="statusBadge">● 就绪</div>
            </div>
        </div>
        
        <div class="container">
            <!-- 左侧 - 场景选择 -->
            <div class="left-panel">
                <div class="panel-title">📋 测试场景</div>
                
                <!-- 场景卡片容器 -->
                <div id="scenarioContainer"></div>
                
                <div class="panel-subtitle" style="margin-top: 20px;">📌 自定义</div>
                <div class="scenario-card" data-prompt="" data-image="">
                    <h3>✏️ 自定义指令</h3>
                    <p>上传图片，输入任意指令</p>
                </div>
            </div>
            
            <!-- 中间 - 图片和输入 -->
            <div class="middle-panel">
                <div class="toolbar">
                    <button onclick="document.getElementById('imageInput').click()">📁 上传图片</button>
                    <select id="sampleSelect" onchange="loadSampleFromSelect()" style="padding:8px;border-radius:4px;border:1px solid #444;background:#2a2a2a;color:#fff;">
                        <option value="">📷 选择案例...</option>
                        <option value="figure1">📱 手机桌面</option>
                        <option value="figure2">⚙️ 系统设置</option>
                        <option value="figure3">🌐 网络设置</option>
                        <option value="figure4">📶 WiFi关闭</option>
                        <option value="figure5">📶 WiFi开启</option>
                    </select>
                    <button onclick="clearCanvas()">🗑️ 清空</button>
                    <input type="file" id="imageInput" accept="image/*" style="display:none;">
                </div>
                
                <div class="image-container" id="imageContainer">
                    <canvas id="previewCanvas" onclick="if(currentImage) openModal(this.toDataURL())" style="cursor:zoom-in;"></canvas>
                    <div class="upload-hint" id="uploadHint">
                        <p style="font-size:48px;">📷</p>
                        <p>拖拽图片到此处</p>
                        <p style="margin-top:10px;font-size:12px;">或点击上方按钮上传</p>
                    </div>
                </div>
                
                <!-- 图片信息 -->
                <div class="image-info" id="imageInfo">
                    <span>📐 等待上传...</span>
                </div>
                
                <!-- 屏幕规格设置 -->
                <div class="screen-settings">
                    <label>📱 目标屏幕:</label>
                    <select id="screenPreset" onchange="updateScreenSize()">
                        <option value="auto">自动 (使用图片尺寸)</option>
                        <option value="1080x2400">1080×2400 (主流安卓)</option>
                        <option value="1080x1920">1080×1920 (16:9)</option>
                        <option value="1170x2532">1170×2532 (iPhone 12/13/14)</option>
                        <option value="1284x2778">1284×2778 (iPhone Pro Max)</option>
                        <option value="1440x3200">1440×3200 (高端安卓)</option>
                        <option value="750x1334">750×1334 (iPhone 8)</option>
                        <option value="custom">自定义...</option>
                    </select>
                    <input type="number" id="customW" placeholder="宽" style="display:none;width:60px;">
                    <span id="customX" style="display:none;">×</span>
                    <input type="number" id="customH" placeholder="高" style="display:none;width:60px;">
                    <span id="realScreenInfo" style="color:#00d9ff;">→ 自动</span>
                </div>
                
                <div class="input-area">
                    <input type="text" id="promptInput" placeholder="输入定位指令，如: 找到设置按钮，返回 [x1,y1,x2,y2]">
                    <button id="submitBtn" onclick="submitRequest()">🚀 检测</button>
                </div>
            </div>
            
            <!-- 右侧 - 结果 -->
            <div class="right-panel">
                <!-- 模型设置 -->
                <div class="screen-settings" style="margin-bottom:10px;">
                    <label>🤖 模型:</label>
                    <select id="modelSelect" style="flex:1;">
                        <option value="2b" selected>MAI-UI 2B (快速)</option>
                        <option value="8b">MAI-UI 8B (精准)</option>
                    </select>
                    <button onclick="toggleAdvanced()" style="background:transparent;border:1px solid #555;padding:5px 10px;border-radius:4px;color:#888;cursor:pointer;">⚙️ 高级</button>
                </div>
                
                <!-- 高级设置 (默认隐藏) -->
                <div class="screen-settings" id="advancedSettings" style="display:none;flex-wrap:wrap;margin-bottom:5px;">
                    <label>🔗 URL:</label>
                    <input type="text" id="ollamaUrl" placeholder="留空使用默认" style="width:180px;padding:5px 8px;">
                    <button onclick="checkConnection()" style="background:#28a745;border:none;padding:5px 8px;border-radius:4px;color:#fff;cursor:pointer;font-size:11px;">测试</button>
                    <span id="connectionStatus" style="font-size:11px;"></span>
                </div>
                <div class="screen-settings" id="paramSettings" style="display:none;flex-wrap:wrap;margin-bottom:10px;">
                    <label title="最大生成 token 数">📝 长度:</label>
                    <input type="number" id="numPredict" value="2048" min="256" max="8192" style="width:60px;padding:5px;">
                    
                    <label title="生成的随机性，0=确定性" style="margin-left:10px;">🎲 温度:</label>
                    <input type="number" id="temperature" value="0" min="0" max="2" step="0.1" style="width:50px;padding:5px;">
                    
                    <label title="采样范围，1.0=全部" style="margin-left:10px;">📊 TopP:</label>
                    <input type="number" id="topP" value="1.0" min="0" max="1" step="0.1" style="width:50px;padding:5px;">
                </div>
                
                <div class="panel-title">📊 检测结果</div>
                
                <div class="result-section">
                    <h3>坐标信息</h3>
                    <div class="coordinate-list" id="coordList">
                        <p style="color:#666;">等待检测...</p>
                    </div>
                </div>
                
                <div class="result-section">
                    <h3>JSON 响应</h3>
                    <div class="json-output" id="jsonOutput">等待检测结果...</div>
                </div>
                
                <div class="result-section">
                    <h3>原始输出</h3>
                    <div class="json-output" id="rawOutput" style="max-height:150px;">-</div>
                </div>
                
                <!-- 提示词指南 -->
                <div class="guide-section">
                    <div class="guide-header" onclick="toggleGuide()">
                        <h3>📖 提示词指南</h3>
                        <span id="guideToggle">▼ 展开</span>
                    </div>
                    <div class="guide-content" id="guideContent" style="display:none;">
                        <div class="guide-category">
                            <h4>📍 单元素定位 (返回 bbox)</h4>
                            <div class="guide-format">
                                <code>找到 {元素}，返回 [x1,y1,x2,y2]</code>
                            </div>
                            <div class="guide-examples">
                                <span class="example" onclick="useExample(this)">找到邮件图标，返回 [x1,y1,x2,y2]</span>
                                <span class="example" onclick="useExample(this)">定位设置按钮，返回边界框 [x1,y1,x2,y2]</span>
                                <span class="example" onclick="useExample(this)">找到搜索框，返回坐标 [x1,y1,x2,y2]</span>
                                <span class="example" onclick="useExample(this)">Find the email icon, return [x1,y1,x2,y2]</span>
                            </div>
                        </div>
                        
                        <div class="guide-category">
                            <h4>👆 点击操作 (返回中心点)</h4>
                            <div class="guide-format">
                                <code>点击 {元素}</code>
                            </div>
                            <div class="guide-examples">
                                <span class="example" onclick="useExample(this)">点击设置按钮</span>
                                <span class="example" onclick="useExample(this)">点击搜索图标</span>
                                <span class="example" onclick="useExample(this)">点击返回按钮</span>
                                <span class="example" onclick="useExample(this)">Click the settings button</span>
                            </div>
                        </div>
                        
                        <div class="guide-category">
                            <h4>📋 多元素检测</h4>
                            <div class="guide-format">
                                <code>列出所有 {元素类型} 及其坐标</code>
                            </div>
                            <div class="guide-examples">
                                <span class="example" onclick="useExample(this)">列出所有 UI 元素及其坐标 [x1,y1,x2,y2]</span>
                                <span class="example" onclick="useExample(this)">检测所有图标，返回坐标列表</span>
                                <span class="example" onclick="useExample(this)">找出所有按钮的位置</span>
                                <span class="example" onclick="useExample(this)">List all buttons with their coordinates</span>
                            </div>
                        </div>
                        
                        <div class="guide-category">
                            <h4>🔲 区域检测</h4>
                            <div class="guide-format">
                                <code>定位 {区域} 的所有 {元素}</code>
                            </div>
                            <div class="guide-examples">
                                <span class="example" onclick="useExample(this)">定位底部导航栏的所有图标，返回坐标</span>
                                <span class="example" onclick="useExample(this)">检测顶部工具栏的所有按钮</span>
                                <span class="example" onclick="useExample(this)">找出侧边栏的所有菜单项</span>
                            </div>
                        </div>
                        
                        <div class="guide-category">
                            <h4>📝 文本检测</h4>
                            <div class="guide-examples">
                                <span class="example" onclick="useExample(this)">检测所有文本元素，返回边界框</span>
                                <span class="example" onclick="useExample(this)">找到包含"设置"文字的元素</span>
                                <span class="example" onclick="useExample(this)">Detect all text elements</span>
                            </div>
                        </div>
                        
                        <div class="guide-note">
                            <strong>💡 提示：</strong>
                            <ul>
                                <li>坐标范围：0-999，需按比例换算为实际像素</li>
                                <li>[x,y] = 点坐标，[x1,y1,x2,y2] = 边界框</li>
                                <li>中英文均支持，效果相似</li>
                                <li>点击示例可直接使用</li>
                            </ul>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        
        <script>
            let currentImage = null;
            let currentImageB64 = null;
            let currentLang = 'zh'; // 默认中文
            const canvas = document.getElementById('previewCanvas');
            const ctx = canvas.getContext('2d');
            
            // 目标屏幕尺寸 (用于坐标转换)
            let targetScreenW = 0; // 0 表示自动使用图片尺寸
            let targetScreenH = 0;
            
            // 获取目标屏幕尺寸
            function getTargetScreen() {
                if (targetScreenW > 0 && targetScreenH > 0) {
                    return { w: targetScreenW, h: targetScreenH };
                }
                // 自动模式：使用图片尺寸
                if (currentImage) {
                    return { w: currentImage.width, h: currentImage.height };
                }
                return { w: 1080, h: 2400 }; // 默认值
            }
            
            // 更新屏幕尺寸设置
            function updateScreenSize() {
                const preset = document.getElementById('screenPreset').value;
                const customW = document.getElementById('customW');
                const customH = document.getElementById('customH');
                const customX = document.getElementById('customX');
                const info = document.getElementById('realScreenInfo');
                
                if (preset === 'custom') {
                    customW.style.display = 'inline';
                    customX.style.display = 'inline';
                    customH.style.display = 'inline';
                    targetScreenW = parseInt(customW.value) || 0;
                    targetScreenH = parseInt(customH.value) || 0;
                    info.textContent = targetScreenW && targetScreenH ? 
                        `→ ${targetScreenW}×${targetScreenH}` : '→ 请输入';
                } else if (preset === 'auto') {
                    customW.style.display = 'none';
                    customX.style.display = 'none';
                    customH.style.display = 'none';
                    targetScreenW = 0;
                    targetScreenH = 0;
                    const screen = getTargetScreen();
                    info.textContent = `→ 自动 (${screen.w}×${screen.h})`;
                } else {
                    customW.style.display = 'none';
                    customX.style.display = 'none';
                    customH.style.display = 'none';
                    const [w, h] = preset.split('x').map(Number);
                    targetScreenW = w;
                    targetScreenH = h;
                    info.textContent = `→ ${w}×${h}`;
                }
            }
            
            // 切换高级设置显示
            function toggleAdvanced() {
                const el1 = document.getElementById('advancedSettings');
                const el2 = document.getElementById('paramSettings');
                const show = el1.style.display === 'none';
                el1.style.display = show ? 'flex' : 'none';
                el2.style.display = show ? 'flex' : 'none';
            }
            
            // 图片放大
            function openModal(imageSrc) {
                const modal = document.getElementById('imageModal');
                const modalImg = document.getElementById('modalImage');
                modal.style.display = 'block';
                modalImg.src = imageSrc;
            }
            function closeModal() {
                document.getElementById('imageModal').style.display = 'none';
            }
            
            // 测试连接
            async function checkConnection() {
                const url = document.getElementById('ollamaUrl').value.trim();
                const model = document.getElementById('modelSelect').value;
                const status = document.getElementById('connectionStatus');
                
                status.textContent = '检测中...';
                status.style.color = '#ffc107';
                
                try {
                    const formData = new FormData();
                    formData.append('model', model);
                    if (url) formData.append('ollama_url', url);
                    
                    const resp = await fetch('/api/check-model?' + new URLSearchParams({
                        model: model,
                        ...(url && { ollama_url: url })
                    }), { method: 'POST' });
                    const data = await resp.json();
                    
                    if (data.model_available) {
                        status.textContent = '✓ ' + data.message;
                        status.style.color = '#28a745';
                    } else if (data.url_reachable) {
                        status.textContent = '⚠ ' + data.message;
                        status.style.color = '#ffc107';
                    } else {
                        status.textContent = '✗ ' + data.message;
                        status.style.color = '#dc3545';
                    }
                } catch(e) {
                    status.textContent = '✗ 检测失败';
                    status.style.color = '#dc3545';
                }
            }
            
            // 场景数据 - 中英双语，只保留测试验证有效的提示词
            const scenarios = {
                zh: [
                    // ⭐ 简单 - 单元素定位 (已验证)
                    { icon: '⚙️', title: '定位设置图标', desc: '⭐ 简单 | 1.1s', prompt: '找到设置图标，返回 [x1,y1,x2,y2]', image: 'figure2' },
                    { icon: '📧', title: '定位邮件图标', desc: '⭐ 简单 | 1.2s', prompt: '找到邮件图标，返回 [x1,y1,x2,y2]', image: 'figure2' },
                    { icon: '🔍', title: '定位搜索按钮', desc: '⭐ 简单 | 1.2s', prompt: '找到搜索按钮，返回 [x1,y1,x2,y2]', image: 'figure2' },
                    
                    // ⭐⭐ 中等 - 位置描述定位 (已验证)
                    { icon: '🏠', title: '底部导航主页', desc: '⭐⭐ 中等 | 1.4s', prompt: '定位底部导航栏中的主页按钮，返回边界框', image: 'figure2' },
                    { icon: '⋮', title: '右上角更多按钮', desc: '⭐⭐ 中等 | 1.2s', prompt: '找到右上角的更多按钮，返回 [x1,y1,x2,y2]', image: 'figure2' },
                    { icon: '🔔', title: '通知铃铛图标', desc: '⭐⭐ 中等 | 1.2s', prompt: '找到通知或铃铛图标，返回 [x1,y1,x2,y2]', image: 'figure2' },
                    
                    // ⭐⭐⭐ 进阶 - 区域检测 (已验证)
                    { icon: '🔽', title: '底部导航栏图标', desc: '⭐⭐⭐ 进阶 | 1.2s', prompt: '定位底部导航栏的所有图标，返回坐标列表', image: 'figure2' },
                    { icon: '🔼', title: '顶部工具栏按钮', desc: '⭐⭐⭐ 进阶 | 1.4s', prompt: '检测顶部工具栏的所有按钮，返回边界框', image: 'figure2' },
                    { icon: '🖱️', title: '可点击图标', desc: '⭐⭐⭐ 进阶 | 1.1s', prompt: '找出所有可点击的图标，返回 [x1,y1,x2,y2]', image: 'figure2' },
                    
                    // ⭐⭐⭐⭐ 复杂 - 多元素检测 (已验证)
                    { icon: '📱', title: '所有UI元素', desc: '⭐⭐⭐⭐ 复杂 | 4.8s', prompt: '列出所有 UI 元素及其坐标 [x1,y1,x2,y2]', image: 'figure2' },
                    { icon: '🖼️', title: '所有图标', desc: '⭐⭐⭐⭐ 复杂 | 3.1s', prompt: '检测所有图标元素，返回边界框列表', image: 'figure2' },
                    { icon: '🔘', title: '所有按钮', desc: '⭐⭐⭐⭐ 复杂 | 2.5s', prompt: '找出所有按钮的位置，返回 [x1,y1,x2,y2]', image: 'figure2' },
                    
                    // ⭐⭐⭐⭐⭐ 高级 - 文本检测 (已验证)
                    { icon: '📝', title: '所有文本元素', desc: '⭐⭐⭐⭐⭐ 高级 | 5.7s', prompt: '检测所有文本元素，返回边界框', image: 'figure2' },
                    { icon: '🔤', title: '包含设置的元素', desc: '⭐⭐⭐⭐⭐ 高级 | 1.3s', prompt: '找到包含设置文字的元素，返回坐标', image: 'figure2' },
                    { icon: '📊', title: '列表项元素', desc: '⭐⭐⭐⭐⭐ 高级 | 2.0s', prompt: '检测所有列表项元素，返回 [x1,y1,x2,y2]', image: 'figure2' },
                ],
                en: [
                    // ⭐ Easy - Single element (verified)
                    { icon: '⚙️', title: 'Settings Icon', desc: '⭐ Easy | 1.2s', prompt: 'Find the settings icon, return [x1,y1,x2,y2]', image: 'figure2' },
                    { icon: '🔍', title: 'Search Button', desc: '⭐ Easy | 1.2s', prompt: 'Find the search button, return [x1,y1,x2,y2]', image: 'figure2' },
                    { icon: '🔍', title: 'Click Search', desc: '⭐ Easy | 1.0s', prompt: 'Click the search icon', image: 'figure2' },
                    
                    // ⭐⭐ Medium - Position based (verified)
                    { icon: '🏠', title: 'Home in Navbar', desc: '⭐⭐ Medium | 1.3s', prompt: 'Find home button in bottom navbar, return [x1,y1,x2,y2]', image: 'figure2' },
                    { icon: '⋮', title: 'More Button', desc: '⭐⭐ Medium | 1.2s', prompt: 'Find more options button, return [x1,y1,x2,y2]', image: 'figure2' },
                    { icon: '📧', title: 'Email Icon', desc: '⭐⭐ Medium | 1.2s', prompt: 'Locate email icon, return [x1,y1,x2,y2]', image: 'figure2' },
                    
                    // ⭐⭐⭐ Advanced - Region (verified)
                    { icon: '🔼', title: 'Toolbar Buttons', desc: '⭐⭐⭐ Advanced | 1.3s', prompt: 'Detect all buttons in the toolbar, return bboxes', image: 'figure2' },
                    { icon: '🖱️', title: 'Clickable Icons', desc: '⭐⭐⭐ Advanced | 1.2s', prompt: 'Find all clickable icons, return [x1,y1,x2,y2]', image: 'figure2' },
                    { icon: '🔽', title: 'Bottom Icons', desc: '⭐⭐⭐ Advanced | 1.3s', prompt: 'Find all icons at bottom, return [x1,y1,x2,y2]', image: 'figure2' },
                    
                    // ⭐⭐⭐⭐ Complex - Multi-element (verified)
                    { icon: '📱', title: 'All UI Elements', desc: '⭐⭐⭐⭐ Complex | 1.2s', prompt: 'List all UI elements with their [x1,y1,x2,y2] coordinates', image: 'figure2' },
                    { icon: '🖼️', title: 'All Icons', desc: '⭐⭐⭐⭐ Complex | 2.3s', prompt: 'Detect all icon elements and return bounding boxes', image: 'figure2' },
                    { icon: '🔘', title: 'All Buttons', desc: '⭐⭐⭐⭐ Complex | 2.0s', prompt: 'Find all buttons, return [x1,y1,x2,y2]', image: 'figure2' },
                    
                    // ⭐⭐⭐⭐⭐ Expert - Text (verified)
                    { icon: '📝', title: 'Text Elements', desc: '⭐⭐⭐⭐⭐ Expert | 5.5s', prompt: 'Detect all text elements, return bounding boxes', image: 'figure2' },
                    { icon: '🔤', title: 'Settings Text', desc: '⭐⭐⭐⭐⭐ Expert | 1.3s', prompt: 'Find element with Settings text, return [x1,y1,x2,y2]', image: 'figure2' },
                    { icon: '📋', title: 'List Items', desc: '⭐⭐⭐⭐⭐ Expert | 2.0s', prompt: 'Find all list items, return [x1,y1,x2,y2]', image: 'figure2' },
                ]
            };
            
            // 渲染场景卡片
            function renderScenarios() {
                const container = document.getElementById('scenarioContainer');
                const items = scenarios[currentLang];
                container.innerHTML = items.map((s, i) => `
                    <div class="scenario-card${i===0?' active':''}" data-prompt="${s.prompt}" data-image="${s.image}">
                        <h3>${s.icon} ${s.title}</h3>
                        <p>${s.desc}</p>
                    </div>
                `).join('');
                
                // 重新绑定点击事件
                bindScenarioClicks();
                
                // 设置默认提示词
                if (items.length > 0) {
                    document.getElementById('promptInput').value = items[0].prompt;
                }
            }
            
            // 语言切换
            function toggleLanguage() {
                currentLang = currentLang === 'zh' ? 'en' : 'zh';
                const btn = document.getElementById('langBtn');
                btn.textContent = currentLang === 'zh' ? '🇨🇳 中文' : '🇬🇧 EN';
                renderScenarios();
            }
            
            // 提示指南展开/折叠
            function toggleGuide() {
                const content = document.getElementById('guideContent');
                const toggle = document.getElementById('guideToggle');
                if (content.style.display === 'none') {
                    content.style.display = 'block';
                    toggle.textContent = '▲ 收起';
                } else {
                    content.style.display = 'none';
                    toggle.textContent = '▼ 展开';
                }
            }
            
            // 使用示例
            function useExample(el) {
                document.getElementById('promptInput').value = el.textContent;
            }
            
            // 绑定场景卡片点击
            function bindScenarioClicks() {
                document.querySelectorAll('.scenario-card').forEach(card => {
                    card.addEventListener('click', function() {
                        document.querySelectorAll('.scenario-card').forEach(c => c.classList.remove('active'));
                        this.classList.add('active');
                        
                        const prompt = this.dataset.prompt;
                        const image = this.dataset.image;
                        
                        if (prompt) document.getElementById('promptInput').value = prompt;
                        if (image) loadSampleImage(image);
                        
                        // 重置结果面板
                        resetResults();
                    });
                });
            }
            
            // 场景卡片点击
            document.querySelectorAll('.scenario-card').forEach(card => {
                card.addEventListener('click', function() {
                    document.querySelectorAll('.scenario-card').forEach(c => c.classList.remove('active'));
                    this.classList.add('active');
                    
                    const prompt = this.dataset.prompt;
                    const image = this.dataset.image;
                    
                    if (prompt) document.getElementById('promptInput').value = prompt;
                    if (image) loadSampleImage(image);
                    
                    // 重置结果面板
                    resetResults();
                });
            });
            
            // 重置结果面板
            function resetResults() {
                document.getElementById('coordList').innerHTML = '<div style="color:#888;">点击检测按钮后显示结果...</div>';
                document.getElementById('jsonOutput').textContent = '{}';
                document.getElementById('rawOutput').textContent = '-';
                // 重绘图片（清除标记）
                if (currentImage) {
                    ctx.clearRect(0, 0, canvas.width, canvas.height);
                    ctx.drawImage(currentImage, 0, 0);
                }
            }
            
            // 每张案例图片的默认提示词
            const samplePrompts = {
                figure1: '找到 Chrome 浏览器图标，返回 [x1,y1,x2,y2]',
                figure2: '找到 Network & internet 设置项，返回 [x1,y1,x2,y2]',
                figure3: '找到 Airplane mode 开关，返回 [x1,y1,x2,y2]',
                figure4: '找到 Wi-Fi 开关按钮，返回 [x1,y1,x2,y2]',
                figure5: '找到 Add network 按钮，返回 [x1,y1,x2,y2]'
            };
            
            // 从下拉选择加载示例
            async function loadSampleFromSelect() {
                const select = document.getElementById('sampleSelect');
                const name = select.value;
                if (!name) return;
                
                await loadSampleImage(name);
                
                // 设置对应的默认提示词
                if (samplePrompts[name]) {
                    document.getElementById('promptInput').value = samplePrompts[name];
                }
            }
            
            // 加载示例图片
            async function loadSampleImage(name) {
                try {
                    const resp = await fetch(`/api/sample/${name}`);
                    const data = await resp.json();
                    if (data.image_base64) {
                        loadImageFromBase64(data.image_base64);
                    }
                } catch(e) {
                    console.error('加载示例失败:', e);
                }
            }
            
            // 从 base64 加载图片
            function loadImageFromBase64(b64) {
                currentImageB64 = b64;
                const img = new Image();
                img.onload = function() {
                    currentImage = img;
                    canvas.width = img.width;
                    canvas.height = img.height;
                    ctx.drawImage(img, 0, 0);
                    document.getElementById('uploadHint').style.display = 'none';
                    canvas.style.display = 'block';
                    
                    // 显示图片信息
                    const fileSizeKB = Math.round(b64.length * 0.75 / 1024);
                    const screen = getTargetScreen();
                    document.getElementById('imageInfo').innerHTML = `
                        <span>📐 图片: ${img.width} × ${img.height} px</span>
                        <span>📦 ${fileSizeKB} KB</span>
                        <span>🎯 目标: ${screen.w} × ${screen.h} px</span>
                    `;
                    
                    // 更新屏幕规格显示
                    updateScreenSize();
                };
                img.src = 'data:image/png;base64,' + b64;
            }
            
            // 文件上传
            document.getElementById('imageInput').addEventListener('change', function(e) {
                const file = e.target.files[0];
                if (file) {
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        const b64 = e.target.result.split(',')[1];
                        loadImageFromBase64(b64);
                    };
                    reader.readAsDataURL(file);
                }
            });
            
            // 清空画布
            function clearCanvas() {
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                currentImage = null;
                currentImageB64 = null;
                document.getElementById('uploadHint').style.display = 'block';
                canvas.style.display = 'none';
            }
            
            // 提交请求
            async function submitRequest() {
                if (!currentImageB64) {
                    alert('请先上传或加载图片');
                    return;
                }
                
                const prompt = document.getElementById('promptInput').value;
                if (!prompt) {
                    alert('请输入检测指令');
                    return;
                }
                
                const btn = document.getElementById('submitBtn');
                const coordList = document.getElementById('coordList');
                const jsonOutput = document.getElementById('jsonOutput');
                const rawOutput = document.getElementById('rawOutput');
                
                btn.disabled = true;
                btn.innerHTML = '<span class="spinner"></span> 检测中...';
                coordList.innerHTML = '<div class="loading"><div class="spinner"></div>正在分析图片...</div>';
                
                const startTime = performance.now();
                
                try {
                    // 获取模型和 URL 设置
                    const model = document.getElementById('modelSelect').value;
                    const ollamaUrl = document.getElementById('ollamaUrl').value.trim();
                    
                    // 获取自定义参数
                    const numPredict = parseInt(document.getElementById('numPredict').value) || 2048;
                    const temperature = parseFloat(document.getElementById('temperature').value) || 0;
                    const topP = parseFloat(document.getElementById('topP').value) || 1.0;
                    
                    const requestBody = {
                        prompt: prompt,
                        image_base64: currentImageB64,
                        model: model,
                        num_predict: numPredict,
                        temperature: temperature,
                        top_p: topP
                    };
                    if (ollamaUrl) requestBody.ollama_url = ollamaUrl;
                    
                    const resp = await fetch('/api/detect', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify(requestBody)
                    });
                    
                    const data = await resp.json();
                    const endTime = performance.now();
                    const processTime = ((endTime - startTime) / 1000).toFixed(2);
                    
                    // 显示原始输出
                    rawOutput.textContent = data.raw_response || '-';
                    
                    // 获取目标屏幕尺寸用于坐标转换
                    const screen = getTargetScreen();
                    const scaleX = screen.w / 999;
                    const scaleY = screen.h / 999;
                    
                    // 解析并显示坐标
                    if (data.error) {
                        // 后端返回错误
                        coordList.innerHTML = `
                            <div style="color:#888;margin-bottom:10px;">
                                ⏱️ 处理时间: <strong>${processTime}s</strong>
                            </div>
                            <p style="color:#ff6b6b;">❌ ${data.error}</p>
                        `;
                    } else if (data.boxes && data.boxes.length > 0) {
                        coordList.innerHTML = `
                            <div style="color:#28a745;margin-bottom:10px;">
                                ⏱️ 处理时间: <strong>${processTime}s</strong> | 
                                检测到 <strong>${data.boxes.length}</strong> 个元素
                                ${data.model_used ? `<span style="color:#888;font-size:11px;"> (${data.model_used.split('/').pop()})</span>` : ''}
                            </div>
                        ` + data.boxes.map((box, i) => {
                            const bbox = box.bbox;
                            let realCoords = '';
                            if (bbox.length === 4) {
                                const rx1 = Math.round(bbox[0] * scaleX);
                                const ry1 = Math.round(bbox[1] * scaleY);
                                const rx2 = Math.round(bbox[2] * scaleX);
                                const ry2 = Math.round(bbox[3] * scaleY);
                                realCoords = `<div style="color:#888;font-size:11px;">→ 真实: [${rx1}, ${ry1}, ${rx2}, ${ry2}] px</div>`;
                            } else if (bbox.length === 2) {
                                const rx = Math.round(bbox[0] * scaleX);
                                const ry = Math.round(bbox[1] * scaleY);
                                realCoords = `<div style="color:#888;font-size:11px;">→ 真实: [${rx}, ${ry}] px</div>`;
                            }
                            return `
                            <div class="coord-item">
                                <div class="label">${box.label || '元素 ' + (i+1)}</div>
                                <div class="value">[${bbox.join(', ')}]</div>
                                ${realCoords}
                            </div>
                        `}).join('');
                        
                        // 在图片上绘制标记
                        drawBoxes(data.boxes);
                    } else {
                        coordList.innerHTML = `
                            <div style="color:#888;margin-bottom:10px;">
                                ⏱️ 处理时间: <strong>${processTime}s</strong>
                            </div>
                            <p style="color:#ff6b6b;">未检测到元素</p>
                        `;
                    }
                    
                    // 格式化 JSON 输出，添加处理时间
                    data.process_time = processTime + 's';
                    jsonOutput.innerHTML = syntaxHighlight(JSON.stringify(data, null, 2));
                    
                } catch(e) {
                    coordList.innerHTML = `<p style="color:#ff6b6b;">错误: ${e.message}</p>`;
                }
                
                btn.disabled = false;
                btn.innerHTML = '🚀 检测';
            }
            
            // 绘制边界框
            function drawBoxes(boxes) {
                if (!currentImage) return;
                
                // 重绘原图
                ctx.drawImage(currentImage, 0, 0);
                
                const scaleX = currentImage.width / 999;
                const scaleY = currentImage.height / 999;
                
                const colors = ['#00ff00', '#ff6b6b', '#00d9ff', '#ffcc00', '#ff00ff', '#00ffcc'];
                
                boxes.forEach((box, i) => {
                    const bbox = box.bbox;
                    const color = colors[i % colors.length];
                    
                    let x1, y1, x2, y2;
                    if (bbox.length === 4) {
                        [x1, y1, x2, y2] = bbox.map((v, idx) => v * (idx % 2 === 0 ? scaleX : scaleY));
                    } else if (bbox.length === 2) {
                        // 单点坐标，画圆
                        const cx = bbox[0] * scaleX;
                        const cy = bbox[1] * scaleY;
                        ctx.beginPath();
                        ctx.arc(cx, cy, 15, 0, 2 * Math.PI);
                        ctx.strokeStyle = color;
                        ctx.lineWidth = 3;
                        ctx.stroke();
                        ctx.fillStyle = color + '40';
                        ctx.fill();
                        return;
                    }
                    
                    // 绘制边界框
                    ctx.strokeStyle = color;
                    ctx.lineWidth = 3;
                    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                    
                    // 绘制标签背景
                    const label = box.label || '元素 ' + (i+1);
                    ctx.font = '14px Arial';
                    const textWidth = ctx.measureText(label).width;
                    ctx.fillStyle = color;
                    ctx.fillRect(x1, y1 - 22, textWidth + 10, 22);
                    
                    // 绘制标签文字
                    ctx.fillStyle = '#000';
                    ctx.fillText(label, x1 + 5, y1 - 6);
                });
            }
            
            // JSON 语法高亮
            function syntaxHighlight(json) {
                return json.replace(/("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g, function (match) {
                    let cls = 'json-number';
                    if (/^"/.test(match)) {
                        if (/:$/.test(match)) {
                            cls = 'json-key';
                        } else {
                            cls = 'json-string';
                        }
                    }
                    return '<span class="' + cls + '">' + match + '</span>';
                });
            }
            
            // 页面加载时初始化
            window.onload = function() {
                // 渲染场景卡片
                renderScenarios();
                
                // 加载示例图片
                loadSampleImage('figure2');
                
                // 设置拖拽上传
                setupDragDrop();
            };
            
            // 拖拽上传设置
            function setupDragDrop() {
                const container = document.getElementById('imageContainer');
                
                container.addEventListener('dragover', function(e) {
                    e.preventDefault();
                    container.classList.add('dragover');
                });
                
                container.addEventListener('dragleave', function(e) {
                    e.preventDefault();
                    container.classList.remove('dragover');
                });
                
                container.addEventListener('drop', function(e) {
                    e.preventDefault();
                    container.classList.remove('dragover');
                    
                    const files = e.dataTransfer.files;
                    if (files.length > 0 && files[0].type.startsWith('image/')) {
                        const reader = new FileReader();
                        reader.onload = function(e) {
                            const b64 = e.target.result.split(',')[1];
                            loadImageFromBase64(b64);
                        };
                        reader.readAsDataURL(files[0]);
                    }
                });
                
                // 点击也触发上传
                container.addEventListener('click', function() {
                    if (!currentImage) {
                        document.getElementById('imageInput').click();
                    }
                });
                
                // 自定义尺寸输入监听
                document.getElementById('customW').addEventListener('input', updateScreenSize);
                document.getElementById('customH').addEventListener('input', updateScreenSize);
                
                // 检测模型可用性
                checkModelAvailability();
            };
            
            // 检测模型可用性并更新 UI
            async function checkModelAvailability() {
                const select = document.getElementById('modelSelect');
                const opt2b = select.querySelector('option[value="2b"]');
                const opt8b = select.querySelector('option[value="8b"]');
                
                try {
                    const resp = await fetch('/api/health');
                    const data = await resp.json();
                    
                    if (data.status === 'ok') {
                        // 更新 2B 选项
                        if (data.mai_2b) {
                            opt2b.textContent = 'MAI-UI 2B (快速) ✓';
                            opt2b.disabled = false;
                        } else {
                            opt2b.textContent = 'MAI-UI 2B (未安装)';
                            opt2b.disabled = true;
                        }
                        
                        // 更新 8B 选项
                        if (data.mai_8b) {
                            opt8b.textContent = 'MAI-UI 8B (精准) ✓';
                            opt8b.disabled = false;
                        } else {
                            opt8b.textContent = 'MAI-UI 8B (未安装)';
                            opt8b.disabled = true;
                        }
                        
                        // 如果当前选择不可用，切换到可用的
                        if (select.value === '2b' && !data.mai_2b && data.mai_8b) {
                            select.value = '8b';
                        } else if (select.value === '8b' && !data.mai_8b && data.mai_2b) {
                            select.value = '2b';
                        }
                        
                        // 显示可用模型列表
                        if (data.models && data.models.length > 0) {
                            console.log('可用 MAI-UI 模型:', data.models);
                        }
                    }
                } catch(e) {
                    console.warn('模型检测失败:', e);
                }
            }
        </script>
    </body>
    </html>
    """


@app.get("/guide", response_class=HTMLResponse)
async def prompt_guide():
    """
    提示词指南页面 - 完整展示所有提示词格式和案例
    """
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>MAI-UI 提示词指南</title>
        <meta charset="utf-8">
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { 
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                background: linear-gradient(135deg, #1a1a2e, #16213e);
                color: #fff;
                min-height: 100vh;
                padding: 30px;
            }
            .container { max-width: 1200px; margin: 0 auto; }
            .header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 30px;
                padding-bottom: 20px;
                border-bottom: 1px solid rgba(255,255,255,0.1);
            }
            .header h1 { color: #00d9ff; }
            .header a {
                color: #00d9ff;
                text-decoration: none;
                padding: 10px 20px;
                border: 1px solid #00d9ff;
                border-radius: 20px;
            }
            .header a:hover { background: rgba(0,217,255,0.2); }
            
            .section {
                background: rgba(255,255,255,0.05);
                border-radius: 12px;
                padding: 25px;
                margin-bottom: 25px;
            }
            .section h2 {
                color: #00d9ff;
                margin-bottom: 20px;
                font-size: 20px;
            }
            .section h3 {
                color: #fff;
                margin: 20px 0 10px 0;
                font-size: 16px;
            }
            
            .format-box {
                background: rgba(0,217,255,0.1);
                border: 1px solid rgba(0,217,255,0.3);
                border-radius: 8px;
                padding: 15px;
                margin: 10px 0;
                font-family: monospace;
                font-size: 14px;
            }
            
            .examples {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
                gap: 15px;
                margin-top: 15px;
            }
            .example-card {
                background: rgba(255,255,255,0.03);
                border: 1px solid rgba(255,255,255,0.1);
                border-radius: 8px;
                padding: 15px;
            }
            .example-card .difficulty {
                font-size: 12px;
                color: #888;
                margin-bottom: 8px;
            }
            .example-card .prompt {
                color: #28a745;
                font-family: monospace;
                font-size: 13px;
                word-break: break-word;
            }
            .example-card .desc {
                color: #888;
                font-size: 12px;
                margin-top: 8px;
            }
            
            .note-box {
                background: rgba(255,204,0,0.1);
                border: 1px solid rgba(255,204,0,0.3);
                border-radius: 8px;
                padding: 15px;
                margin-top: 20px;
            }
            .note-box h4 { color: #ffcc00; margin-bottom: 10px; }
            .note-box ul { margin-left: 20px; }
            .note-box li { margin: 5px 0; color: #ccc; }
            
            table {
                width: 100%;
                border-collapse: collapse;
                margin: 15px 0;
            }
            th, td {
                border: 1px solid rgba(255,255,255,0.1);
                padding: 12px;
                text-align: left;
            }
            th { background: rgba(0,217,255,0.1); color: #00d9ff; }
            td { color: #ccc; }
            
            .lang-tabs {
                display: flex;
                gap: 10px;
                margin-bottom: 20px;
            }
            .lang-tab {
                padding: 10px 25px;
                border: 1px solid rgba(255,255,255,0.2);
                border-radius: 20px;
                cursor: pointer;
                transition: all 0.3s;
            }
            .lang-tab.active {
                background: #00d9ff;
                color: #000;
                border-color: #00d9ff;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>📖 MAI-UI 提示词指南</h1>
                <a href="/">← 返回测试平台</a>
            </div>
            
            <div class="lang-tabs">
                <div class="lang-tab active" onclick="showLang('zh')">🇨🇳 中文</div>
                <div class="lang-tab" onclick="showLang('en')">🇬🇧 English</div>
            </div>
            
            <!-- 中文指南 -->
            <div id="zh-content">
                <div class="section">
                    <h2>📍 单元素定位 (返回边界框)</h2>
                    <div class="format-box">
                        找到 {元素描述}，返回 [x1,y1,x2,y2]
                    </div>
                    <div class="examples">
                        <div class="example-card">
                            <div class="difficulty">⭐ 简单</div>
                            <div class="prompt">找到邮件图标，返回 [x1,y1,x2,y2]</div>
                            <div class="desc">定位单个明显的图标元素</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐ 简单</div>
                            <div class="prompt">找到搜索按钮，返回边界框 [x1,y1,x2,y2]</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐ 中等</div>
                            <div class="prompt">定位设置图标，返回 [x1,y1,x2,y2]</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐ 中等</div>
                            <div class="prompt">找到主页或首页按钮，返回 [x1,y1,x2,y2]</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐ 进阶</div>
                            <div class="prompt">定位右上角的更多选项按钮，返回坐标</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>👆 点击操作 (返回中心点)</h2>
                    <div class="format-box">
                        点击 {元素描述}
                    </div>
                    <div class="examples">
                        <div class="example-card">
                            <div class="difficulty">⭐ 简单</div>
                            <div class="prompt">点击设置按钮</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐ 简单</div>
                            <div class="prompt">点击返回按钮</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐ 简单</div>
                            <div class="prompt">点击搜索图标</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐ 中等</div>
                            <div class="prompt">点击底部导航栏的主页图标</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>🔲 区域检测 (返回多个元素)</h2>
                    <div class="format-box">
                        定位 {区域} 的所有 {元素类型}，返回坐标列表
                    </div>
                    <div class="examples">
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐ 进阶</div>
                            <div class="prompt">定位底部导航栏的所有图标，返回坐标列表</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐ 进阶</div>
                            <div class="prompt">检测顶部工具栏的所有按钮，返回边界框</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐ 进阶</div>
                            <div class="prompt">找出侧边栏的所有菜单项，返回坐标</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>📱 多元素检测</h2>
                    <div class="format-box">
                        列出所有 {元素类型} 及其坐标 [x1,y1,x2,y2]
                    </div>
                    <div class="examples">
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐⭐ 复杂</div>
                            <div class="prompt">列出所有 UI 元素及其坐标 [x1,y1,x2,y2]</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐⭐ 复杂</div>
                            <div class="prompt">检测所有图标元素，返回边界框列表</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐⭐ 复杂</div>
                            <div class="prompt">找出所有按钮的位置，返回 [x1,y1,x2,y2]</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>📝 文本检测</h2>
                    <div class="examples">
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐⭐⭐ 高级</div>
                            <div class="prompt">检测所有文本元素，返回边界框</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐⭐⭐ 高级</div>
                            <div class="prompt">找到包含"设置"文字的元素，返回坐标</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐⭐⭐ 高级</div>
                            <div class="prompt">定位所有输入框和文本框，返回边界框</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>📐 坐标说明</h2>
                    <table>
                        <tr>
                            <th>格式</th>
                            <th>说明</th>
                            <th>转换公式</th>
                        </tr>
                        <tr>
                            <td>[x, y]</td>
                            <td>点击位置 (中心点)</td>
                            <td>实际X = x ÷ 999 × 图片宽度</td>
                        </tr>
                        <tr>
                            <td>[x1, y1, x2, y2]</td>
                            <td>边界框 (左上角, 右下角)</td>
                            <td>实际Y = y ÷ 999 × 图片高度</td>
                        </tr>
                    </table>
                    
                    <div class="note-box">
                        <h4>💡 使用提示</h4>
                        <ul>
                            <li>坐标范围: 0-999，需按图片尺寸比例换算为实际像素</li>
                            <li>测试平台会自动计算并显示真实像素坐标</li>
                            <li>明确指定返回格式可提高准确性</li>
                            <li>描述越具体，定位越准确 (如"右上角的设置按钮")</li>
                            <li>中英文提示词效果相近，可根据习惯选择</li>
                        </ul>
                    </div>
                </div>
            </div>
            
            <!-- English Guide -->
            <div id="en-content" style="display:none;">
                <div class="section">
                    <h2>📍 Single Element Location (Return Bounding Box)</h2>
                    <div class="format-box">
                        Find the {element}, return [x1,y1,x2,y2]
                    </div>
                    <div class="examples">
                        <div class="example-card">
                            <div class="difficulty">⭐ Easy</div>
                            <div class="prompt">Find the email icon, return [x1,y1,x2,y2]</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐ Medium</div>
                            <div class="prompt">Locate the settings icon, return [x1,y1,x2,y2]</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐ Medium</div>
                            <div class="prompt">Find the home button, return [x1,y1,x2,y2]</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>👆 Click Operations (Return Center Point)</h2>
                    <div class="format-box">
                        Click the {element}
                    </div>
                    <div class="examples">
                        <div class="example-card">
                            <div class="difficulty">⭐ Easy</div>
                            <div class="prompt">Click the settings button</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐ Easy</div>
                            <div class="prompt">Click the back button</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐ Easy</div>
                            <div class="prompt">Click the search icon</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>🔲 Region Detection (Multiple Elements)</h2>
                    <div class="format-box">
                        Return bounding boxes for ALL {elements} in the {region}
                    </div>
                    <div class="examples">
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐ Advanced</div>
                            <div class="prompt">Return bounding boxes for ALL icons on the bottom navigation bar</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐ Advanced</div>
                            <div class="prompt">Detect all buttons in the top toolbar, return bboxes</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>📱 Multi-Element Detection</h2>
                    <div class="format-box">
                        List all {element type} with their [x1,y1,x2,y2] coordinates
                    </div>
                    <div class="examples">
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐⭐ Complex</div>
                            <div class="prompt">List all UI elements with their [x1,y1,x2,y2] coordinates</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐⭐ Complex</div>
                            <div class="prompt">Detect all icon elements and return bounding boxes</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>📝 Text Detection</h2>
                    <div class="examples">
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐⭐⭐ Expert</div>
                            <div class="prompt">Detect all text elements and return their bounding boxes</div>
                        </div>
                        <div class="example-card">
                            <div class="difficulty">⭐⭐⭐⭐⭐ Expert</div>
                            <div class="prompt">Find elements containing "Settings" text, return coords</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>📐 Coordinate Reference</h2>
                    <table>
                        <tr>
                            <th>Format</th>
                            <th>Description</th>
                            <th>Conversion</th>
                        </tr>
                        <tr>
                            <td>[x, y]</td>
                            <td>Click position (center point)</td>
                            <td>Actual X = x ÷ 999 × Image Width</td>
                        </tr>
                        <tr>
                            <td>[x1, y1, x2, y2]</td>
                            <td>Bounding box (top-left, bottom-right)</td>
                            <td>Actual Y = y ÷ 999 × Image Height</td>
                        </tr>
                    </table>
                    
                    <div class="note-box">
                        <h4>💡 Tips</h4>
                        <ul>
                            <li>Coordinate range: 0-999, scale to actual pixels using image dimensions</li>
                            <li>Test platform auto-calculates and shows real pixel coordinates</li>
                            <li>Specifying return format improves accuracy</li>
                            <li>More specific descriptions yield better results</li>
                            <li>Chinese and English prompts work equally well</li>
                        </ul>
                    </div>
                </div>
            </div>
        </div>
        
        <script>
            function showLang(lang) {
                document.querySelectorAll('.lang-tab').forEach(t => t.classList.remove('active'));
                event.target.classList.add('active');
                
                document.getElementById('zh-content').style.display = lang === 'zh' ? 'block' : 'none';
                document.getElementById('en-content').style.display = lang === 'en' ? 'block' : 'none';
            }
        </script>
    </body>
    </html>
    """


@app.post("/api/grounding", response_model=GroundingResponse)
async def grounding(request: GroundingRequest):
    """
    GUI 元素定位 API
    
    - **instruction**: 定位指令，如 "点击设置按钮"
    - **image_base64**: 截图的 base64 编码
    """
    try:
        # 调用 Ollama
        raw_response = await call_ollama(
            instruction=request.instruction,
            image_base64=request.image_base64
        )
        
        # 解析响应
        parsed = parse_grounding_response(raw_response)
        
        if parsed["coordinate"]:
            return GroundingResponse(
                success=True,
                thinking=parsed.get("thinking"),
                coordinate=parsed["coordinate"],
                coordinate_raw=parsed.get("coordinate_raw"),
                raw_response=raw_response
            )
        else:
            return GroundingResponse(
                success=False,
                error="无法解析坐标",
                raw_response=raw_response,
                thinking=parsed.get("thinking")
            )
            
    except httpx.HTTPError as e:
        raise HTTPException(status_code=500, detail=f"Ollama 请求失败: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理错误: {str(e)}")


@app.post("/api/grounding/upload")
async def grounding_upload(
    instruction: str = Form(...),
    image: UploadFile = File(...)
):
    """
    通过表单上传图片进行 GUI 元素定位
    """
    try:
        # 读取并转换图片
        image_data = await image.read()
        pil_image = Image.open(BytesIO(image_data))
        
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        
        image_base64 = pil_to_base64(pil_image)
        
        # 调用 Ollama
        raw_response = await call_ollama(
            instruction=instruction,
            image_base64=image_base64
        )
        
        # 解析响应
        parsed = parse_grounding_response(raw_response)
        
        return {
            "success": parsed["coordinate"] is not None,
            "thinking": parsed.get("thinking"),
            "coordinate": parsed.get("coordinate"),
            "coordinate_raw": parsed.get("coordinate_raw"),
            "raw_response": raw_response,
            "image_size": pil_image.size
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sample/{name}")
async def get_sample_image(name: str):
    """获取示例图片的 base64"""
    import os
    
    # 示例图片路径 (已移动到根目录)
    sample_dir = os.path.join(os.path.dirname(__file__), "resources", "example_img")
    image_path = os.path.join(sample_dir, f"{name}.png")
    
    if not os.path.exists(image_path):
        raise HTTPException(status_code=404, detail=f"示例图片 {name} 不存在")
    
    with open(image_path, "rb") as f:
        image_data = f.read()
    
    return {
        "name": name,
        "image_base64": base64.b64encode(image_data).decode("utf-8")
    }


class DetectRequest(BaseModel):
    prompt: str
    image_base64: str
    ollama_url: Optional[str] = None  # 可选的自定义 Ollama URL
    model: Optional[str] = None  # 可选的模型名称 (2b/8b)
    # 可配置参数
    num_predict: Optional[int] = 2048  # 最大生成 token 数
    temperature: Optional[float] = 0.0  # 生成随机性 (0=确定性)
    top_p: Optional[float] = 1.0  # 采样范围 (1.0=全部)


# 模型映射
MODEL_MAPPING = {
    "2b": "Maternion/mai-ui:2b",
    "8b": "Maternion/mai-ui:8b", 
}


def parse_boxes_from_response(text: str) -> list:
    """从模型响应中解析边界框列表"""
    boxes = []
    text = text.strip()
    
    # 尝试解析 JSON 数组格式
    # 格式1: [{"bbox_2d": [x1,y1,x2,y2], "label": "..."}]
    try:
        json_match = re.search(r'\[[\s\S]*\]', text)
        if json_match:
            json_text = json_match.group(0)
            parsed = json.loads(json_text)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict):
                        bbox = item.get("bbox_2d") or item.get("bbox") or item.get("coordinate")
                        label = item.get("label", "")
                        if bbox:
                            boxes.append({"bbox": bbox, "label": label})
                    elif isinstance(item, list):
                        # 直接是坐标数组
                        boxes.append({"bbox": item, "label": f"元素 {len(boxes)+1}"})
                if boxes:
                    return boxes
    except:
        pass
    
    # 尝试解析单个坐标格式: [x1,y1,x2,y2] 或 [x,y]
    try:
        coord_match = re.search(r'\[(\d+)\s*,\s*(\d+)(?:\s*,\s*(\d+)\s*,\s*(\d+))?\]', text)
        if coord_match:
            coords = [int(x) for x in coord_match.groups() if x is not None]
            boxes.append({"bbox": coords, "label": "目标元素"})
            return boxes
    except:
        pass
    
    # 尝试解析 <answer> 标签格式
    answer_match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if answer_match:
        answer_text = answer_match.group(1).strip()
        try:
            answer_json = json.loads(answer_text)
            coord = answer_json.get("coordinate", [])
            if coord:
                boxes.append({"bbox": coord, "label": "目标元素"})
                return boxes
        except:
            pass
    
    return boxes


@app.post("/api/detect")
async def detect_elements(request: DetectRequest):
    """
    多元素检测 API
    支持返回多个边界框
    """
    try:
        # 确定使用的 Ollama URL 和模型
        ollama_url = request.ollama_url.rstrip('/') if request.ollama_url else OLLAMA_URL
        
        # 模型选择: 支持 "2b", "8b" 或完整模型名
        if request.model:
            model_key = request.model.lower()
            model_name = MODEL_MAPPING.get(model_key, request.model)
        else:
            model_name = MODEL_NAME  # 默认 2B
        
        # 请求参数 (使用用户自定义值)
        payload = {
            "model": model_name,
            "prompt": request.prompt,
            "images": [request.image_base64],
            "stream": False,
            "options": {
                "temperature": request.temperature or 0.0,
                "top_p": request.top_p or 1.0,
                "num_predict": request.num_predict or 2048,
                "num_ctx": 2048,
                "repeat_penalty": 1.0,
            }
        }
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{ollama_url}/api/generate",
                json=payload
            )
            response.raise_for_status()
            result = response.json()
            raw_response = result.get("response", "")
        
        # 解析边界框
        boxes = parse_boxes_from_response(raw_response)
        
        return {
            "success": len(boxes) > 0,
            "boxes": boxes,
            "count": len(boxes),
            "raw_response": raw_response,
            "model_used": model_name
        }
        
    except httpx.ConnectError as e:
        return {
            "success": False,
            "boxes": [],
            "count": 0,
            "raw_response": "",
            "error": f"无法连接 Ollama 服务: {ollama_url}"
        }
    except httpx.HTTPStatusError as e:
        error_msg = f"模型请求失败 (HTTP {e.response.status_code})"
        if e.response.status_code == 404:
            error_msg = f"模型 '{model_name}' 未找到，请确认已安装"
        return {
            "success": False,
            "boxes": [],
            "count": 0,
            "raw_response": "",
            "error": error_msg
        }
    except Exception as e:
        return {
            "success": False,
            "boxes": [],
            "count": 0,
            "raw_response": "",
            "error": f"处理错误: {str(e)}"
        }


@app.get("/api/health")
async def health():
    """健康检查 - 2秒超时，只返回 mai-ui 相关模型"""
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.get(f"{OLLAMA_URL}/api/tags")
            models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            
            # 只返回 mai-ui 相关的模型
            mai_models = [m for m in model_names if "mai-ui" in m.lower()]
            
            # 检查 MAI-UI 模型是否可用
            mai_2b_available = any("mai-ui:2b" in m.lower() or "mai-ui-2b" in m.lower() for m in model_names)
            mai_8b_available = any("mai-ui:8b" in m.lower() or "mai-ui-8b" in m.lower() for m in model_names)
            
            return {
                "status": "ok",
                "mai_2b": mai_2b_available,
                "mai_8b": mai_8b_available,
                "models": mai_models
            }
    except httpx.TimeoutException:
        return {
            "status": "timeout",
            "error": "连接超时 (2s)"
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }


@app.post("/api/check-model")
async def check_model(ollama_url: str = None, model: str = "2b"):
    """验证指定的 Ollama URL 和模型是否可用 - 2秒超时"""
    url = ollama_url.rstrip('/') if ollama_url else OLLAMA_URL
    model_name = MODEL_MAPPING.get(model.lower(), model)
    
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            # 检查服务是否可达
            response = await client.get(f"{url}/api/tags")
            response.raise_for_status()
            
            models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            
            # 只返回 mai-ui 相关模型
            mai_models = [m for m in model_names if "mai-ui" in m.lower()]
            
            # 检查模型是否存在
            model_available = any(model_name.lower() in m.lower() for m in model_names)
            
            return {
                "success": True,
                "url_reachable": True,
                "model_available": model_available,
                "model_name": model_name,
                "models": mai_models,
                "message": "模型可用" if model_available else f"模型 '{model_name}' 未安装"
            }
    except httpx.ConnectError:
        return {
            "success": False,
            "url_reachable": False,
            "model_available": False,
            "model_name": model_name,
            "message": f"无法连接到 {url}"
        }
    except Exception as e:
        return {
            "success": False,
            "url_reachable": False,
            "model_available": False,
            "model_name": model_name,
            "message": f"检查失败: {str(e)}"
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
