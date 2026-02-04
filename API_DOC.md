# MAI-UI API 文档

MAI-UI 元素定位服务 API 接口文档

## 基础信息

| 项目 | 说明 |
|------|------|
| 服务地址 | `http://localhost:8080` |
| 交互文档 | `http://localhost:8080/docs` (Swagger UI) |
| 替代文档 | `http://localhost:8080/redoc` (ReDoc) |

---

## API 接口

### 1. 元素检测 (核心接口)

**POST** `/api/detect`

检测图片中的 UI 元素位置，返回归一化坐标。

#### 请求参数

```json
{
  "prompt": "找到搜索按钮，返回 [x1,y1,x2,y2]",
  "image_base64": "iVBORw0KGgoAAAANSUhEUg...",
  "model": "2b",
  "ollama_url": null,
  "num_predict": 2048,
  "temperature": 0.0,
  "top_p": 1.0
}
```

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `prompt` | string | ✅ | - | 检测指令 |
| `image_base64` | string | ✅ | - | 图片 Base64 编码 (无前缀) |
| `model` | string | ❌ | `2b` | 模型选择: `2b` 或 `8b` |
| `ollama_url` | string | ❌ | 系统默认 | 自定义 Ollama 服务地址 |
| `num_predict` | int | ❌ | `2048` | 最大生成 token 数 (256-8192) |
| `temperature` | float | ❌ | `0.0` | 生成随机性 (0=确定性, 越高越随机) |
| `top_p` | float | ❌ | `1.0` | 采样范围 (0-1, 1.0=全部候选词) |

#### 成功响应

```json
{
  "success": true,
  "boxes": [
    {
      "bbox": [150, 200, 250, 280],
      "label": "搜索按钮"
    }
  ],
  "count": 1,
  "raw_response": "[150, 200, 250, 280]",
  "model_used": "Maternion/mai-ui:2b"
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `success` | boolean | 是否检测成功 |
| `boxes` | array | 检测到的边界框列表 |
| `boxes[].bbox` | array | 归一化坐标 [x1, y1, x2, y2] (0-999) |
| `boxes[].label` | string | 元素标签 |
| `count` | integer | 检测到的元素数量 |
| `raw_response` | string | 模型原始输出 |
| `model_used` | string | 使用的模型名称 |

#### 错误响应

```json
{
  "success": false,
  "boxes": [],
  "count": 0,
  "raw_response": "",
  "error": "无法连接 Ollama 服务: http://192.168.3.130:11434"
}
```

---

### 2. 健康检查

**GET** `/api/health`

检查服务状态和可用模型（2秒超时）。

#### 响应示例

```json
{
  "status": "ok",
  "mai_2b": true,
  "mai_8b": false,
  "models": ["maternion/mai-ui:2b"]
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `status` | string | 状态: `ok`, `timeout`, `error` |
| `mai_2b` | boolean | MAI-UI 2B 是否可用 |
| `mai_8b` | boolean | MAI-UI 8B 是否可用 |
| `models` | array | 可用的 MAI-UI 模型列表 |

---

### 3. 模型验证

**POST** `/api/check-model`

验证指定的 Ollama URL 和模型是否可用（2秒超时）。

#### 请求参数 (Query)

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `ollama_url` | string | ❌ | Ollama 服务地址 |
| `model` | string | ❌ | 模型: `2b` 或 `8b`，默认 `2b` |

#### 响应示例

```json
{
  "success": true,
  "url_reachable": true,
  "model_available": true,
  "model_name": "Maternion/mai-ui:2b",
  "models": ["maternion/mai-ui:2b"],
  "message": "模型可用"
}
```

---

### 4. 获取示例图片

**GET** `/api/sample/{image_name}`

获取内置的示例图片。

#### 路径参数

| 参数 | 说明 |
|------|------|
| `image_name` | 图片名称: `figure1`, `figure2`, `figure3` |

#### 响应示例

```json
{
  "image_base64": "iVBORw0KGgoAAAANSUhEUg..."
}
```

---

## 坐标系统

MAI-UI 返回的坐标是 **归一化坐标**，范围 0-999。

### 转换公式

```python
真实_x = 归一化_x / 999 * 图片宽度
真实_y = 归一化_y / 999 * 图片高度
```

### 示例

```python
# 归一化坐标: [500, 600, 700, 800]
# 目标屏幕: 1080 x 2400

x1 = 500 / 999 * 1080  # ≈ 541
y1 = 600 / 999 * 2400  # ≈ 1441
x2 = 700 / 999 * 1080  # ≈ 757
y2 = 800 / 999 * 2400  # ≈ 1922

# 真实坐标: [541, 1441, 757, 1922]
```

---

## 调用示例

### Python

```python
import base64
import httpx

# 读取图片
with open("screenshot.png", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

# 调用 API
response = httpx.post(
    "http://localhost:8080/api/detect",
    json={
        "prompt": "找到设置按钮，返回 [x1,y1,x2,y2]",
        "image_base64": image_b64,
        "model": "2b"
    },
    timeout=60.0
)

data = response.json()
if data["success"]:
    for box in data["boxes"]:
        print(f"元素: {box['label']}, 坐标: {box['bbox']}")
```

### cURL

```bash
# Base64 编码图片
IMAGE_B64=$(base64 -i screenshot.png)

# 调用检测 API
curl -X POST "http://localhost:8080/api/detect" \
  -H "Content-Type: application/json" \
  -d "{
    \"prompt\": \"找到设置按钮，返回 [x1,y1,x2,y2]\",
    \"image_base64\": \"$IMAGE_B64\",
    \"model\": \"2b\"
  }"
```

### JavaScript

```javascript
async function detectElement(imageFile, prompt) {
  const reader = new FileReader();
  const base64 = await new Promise(resolve => {
    reader.onload = e => resolve(e.target.result.split(',')[1]);
    reader.readAsDataURL(imageFile);
  });

  const response = await fetch('/api/detect', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt: prompt,
      image_base64: base64,
      model: '2b'
    })
  });

  return response.json();
}
```

---

## 错误码

| 状态 | 说明 |
|------|------|
| 200 | 请求成功 |
| 422 | 参数验证失败 |
| 500 | 服务器错误 |

---

## 提示词最佳实践

### ✅ 推荐格式

```
找到{元素描述}，返回 [x1,y1,x2,y2]
```

### 示例

| 场景 | 提示词 |
|------|--------|
| 单元素 | `找到设置图标，返回 [x1,y1,x2,y2]` |
| 位置描述 | `找到右上角的更多按钮，返回 [x1,y1,x2,y2]` |
| 多元素 | `定位底部导航栏的所有图标，返回坐标列表` |
| 文本定位 | `找到包含"立即购买"的按钮，返回边界框` |

### ⚠️ 注意事项

- 明确指定返回格式 `[x1,y1,x2,y2]`
- 元素描述要具体
- 中文提示词效果更佳
