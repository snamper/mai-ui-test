# MAI-UI 2B Docker 部署指南

## � 快速启动（一键部署）

### 方式一：Ollama + MAI-UI 2B（推荐）

```bash
# Ollama 服务
docker run -d --restart unless-stopped \
  --platform linux/amd64 \
  --gpus '"device=1"' \
  --shm-size=8g \
  --add-host=host.docker.internal:host-gateway \
  -p 11434:11434 \
  -e OLLAMA_HOST=0.0.0.0:11434 \
  -e OLLAMA_ORIGINS="*" \
  -e HTTP_PROXY=http://host.docker.internal:7890 \
  -e HTTPS_PROXY=http://host.docker.internal:7890 \
  -e NO_PROXY=localhost,127.0.0.1,.local \
  -v $HOME/ollama_data:/root/.ollama \
  --name mai-ui-ollama \
  ollama/ollama:latest

# 等待服务启动后下载模型
sleep 10
docker exec -it mai-ui-ollama ollama pull maternion/mai-ui:2b

# 验证
curl http://localhost:11434/api/tags
```

### 方式二：vLLM + MAI-UI 2B（高性能）

```bash
docker run -d --restart unless-stopped \
  --platform linux/amd64 \
  --gpus '"device=1"' \
  --shm-size=8g \
  --add-host=host.docker.internal:host-gateway \
  -p 18000:8000 \
  -e HTTP_PROXY=http://host.docker.internal:7890 \
  -e HTTPS_PROXY=http://host.docker.internal:7890 \
  -e NO_PROXY=localhost,127.0.0.1,.local \
  -e HF_TOKEN="your_hf_token_here" \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -v $HOME/hf_cache:/root/.cache/huggingface \
  --name mai-ui-2b \
  vllm/vllm-openai:latest \
  --model Tongyi-MAI/MAI-UI-2B \
  --served-model-name MAI-UI-2B \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9

# 验证 (等待模型加载完成)
curl http://localhost:18000/health
curl http://localhost:18000/v1/models
```

---

## �📖 项目简介

**MAI-UI** 是由阿里巴巴通义 MAI 团队开发的基础 GUI 智能体模型系列，包含 2B、8B、32B 和 235B 等多个版本。MAI-UI 2B 是专为**端侧部署**优化的轻量级版本，适合在资源有限的环境中运行。

### 核心能力

- 🎯 **GUI 元素定位 (Grounding)**: 精准定位 UI 界面元素
- 🧭 **移动端导航 (Navigation)**: 自主完成手机操作任务
- 🔧 **工具调用增强**: 支持 MCP 工具调用
- ☁️ **设备-云协同**: 根据任务状态智能路由执行

### 相关链接

- **GitHub 仓库**: https://github.com/Tongyi-MAI/MAI-UI
- **HuggingFace 模型**: https://huggingface.co/Tongyi-MAI/MAI-UI-2B
- **技术报告**: https://arxiv.org/abs/2512.22047
- **官方网站**: https://tongyi-mai.github.io/MAI-UI-blog/

---

## 🐳 Docker 部署方案

### 方案一：使用 vLLM 官方镜像部署 (推荐)

#### 1. 系统要求

| 配置项 | 最低要求               | 推荐配置               |
| ------ | ---------------------- | ---------------------- |
| GPU    | NVIDIA GPU (4GB+ 显存) | RTX 3060 (12GB) 或更高 |
| CUDA   | 11.8+                  | 12.1+                  |
| 内存   | 8GB                    | 16GB+                  |
| 磁盘   | 10GB (模型缓存)        | 20GB+                  |

#### 2. 创建 Docker Compose 配置

创建 `docker-compose.yml` 文件：

```yaml
version: "3.8"

services:
  mai-ui-2b:
    image: vllm/vllm-openai:latest
    container_name: mai-ui-2b
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
      - HUGGING_FACE_HUB_TOKEN=${HF_TOKEN:-}
    ports:
      - "8000:8000"
    volumes:
      - ./models:/root/.cache/huggingface
    command: >
      --model Tongyi-MAI/MAI-UI-2B
      --served-model-name MAI-UI-2B
      --host 0.0.0.0
      --port 8000
      --tensor-parallel-size 1
      --trust-remote-code
      --max-model-len 4096
      --gpu-memory-utilization 0.9
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 60s

volumes:
  models:
```

#### 3. 启动服务

```bash
# 创建模型缓存目录
mkdir -p ./models

# 启动服务 (首次会自动下载模型，需要等待)
docker-compose up -d

# 查看日志
docker-compose logs -f mai-ui-2b
```

#### 4. 验证部署

```bash
# 检查服务状态
curl http://localhost:8000/health

# 查看可用模型
curl http://localhost:8000/v1/models

# 测试推理 (需要发送图片 base64)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MAI-UI-2B",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "请描述这个界面"},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,<你的图片base64>"}}
        ]
      }
    ],
    "max_tokens": 512
  }'
```

---

### 方案二：自定义 Dockerfile 部署

如果需要更多定制化，可以使用自定义镜像。

#### 1. 创建 Dockerfile

```dockerfile
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/*

# 升级 pip
RUN pip3 install --upgrade pip

# 安装 vLLM 和依赖
RUN pip3 install vllm>=0.11.0 transformers>=4.57.0

# 设置工作目录
WORKDIR /app

# 预下载模型 (可选，也可以在运行时下载)
# RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Tongyi-MAI/MAI-UI-2B')"

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["python3", "-m", "vllm.entrypoints.openai.api_server", \
     "--model", "Tongyi-MAI/MAI-UI-2B", \
     "--served-model-name", "MAI-UI-2B", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--tensor-parallel-size", "1", \
     "--trust-remote-code"]
```

#### 2. 构建和运行

```bash
# 构建镜像
docker build -t mai-ui-2b:latest .

# 运行容器
docker run -d \
  --name mai-ui-2b \
  --gpus all \
  -p 8000:8000 \
  -v $(pwd)/models:/root/.cache/huggingface \
  mai-ui-2b:latest
```

---

### 方案三：带完整应用的部署

如果需要同时部署 MAI-UI 的 cookbook 示例应用：

```yaml
version: "3.8"

services:
  # vLLM API 服务
  mai-ui-api:
    image: vllm/vllm-openai:latest
    container_name: mai-ui-api
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
    ports:
      - "8000:8000"
    volumes:
      - ./models:/root/.cache/huggingface
    command: >
      --model Tongyi-MAI/MAI-UI-2B
      --served-model-name MAI-UI-2B
      --host 0.0.0.0
      --port 8000
      --tensor-parallel-size 1
      --trust-remote-code
      --max-model-len 4096
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped

  # Jupyter Notebook 服务 (用于运行 cookbook)
  mai-ui-notebook:
    image: python:3.10-slim
    container_name: mai-ui-notebook
    depends_on:
      - mai-ui-api
    ports:
      - "8888:8888"
    volumes:
      - ./mai-ui-repo:/app
      - ./notebooks:/notebooks
    working_dir: /app
    command: >
      bash -c "
        pip install jupyter notebook -q &&
        pip install -r requirements.txt -q &&
        jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token='' --NotebookApp.password=''
      "
    restart: unless-stopped

volumes:
  models:
```

---

## ⚙️ 配置参数说明

### vLLM 主要参数

| 参数                       | 说明                      | 默认值   | 备注                     |
| -------------------------- | ------------------------- | -------- | ------------------------ |
| `--model`                  | 模型路径或 HuggingFace ID | -        | 必填                     |
| `--served-model-name`      | API 中使用的模型名称      | 模型名   | 建议设置                 |
| `--tensor-parallel-size`   | 张量并行 GPU 数量         | 1        | 多 GPU 时调整            |
| `--max-model-len`          | 最大上下文长度            | 模型默认 | 可根据显存调整           |
| `--gpu-memory-utilization` | GPU 显存利用率            | 0.9      | 0.0-1.0                  |
| `--trust-remote-code`      | 允许执行远程代码          | false    | MAI-UI 必须开启          |
| `--quantization`           | 量化方式                  | -        | awq, gptq, squeezellm 等 |

### 显存优化配置

对于显存较小的 GPU，可以使用以下配置：

```yaml
command: >
  --model Tongyi-MAI/MAI-UI-2B
  --served-model-name MAI-UI-2B
  --host 0.0.0.0
  --port 8000
  --tensor-parallel-size 1
  --trust-remote-code
  --max-model-len 2048
  --gpu-memory-utilization 0.85
  --enforce-eager
  --disable-log-requests
```

---

## 🔧 常见问题排查

### 1. 模型下载失败

```bash
# 设置 HuggingFace 镜像 (国内用户)
export HF_ENDPOINT=https://hf-mirror.com

# 或在 docker-compose.yml 中添加
environment:
  - HF_ENDPOINT=https://hf-mirror.com
```

### 2. GPU 未识别

```bash
# 检查 NVIDIA 驱动
nvidia-smi

# 检查 Docker GPU 支持
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

### 3. 显存不足 (OOM)

```bash
# 1. 减少最大上下文长度
--max-model-len 2048

# 2. 降低显存利用率
--gpu-memory-utilization 0.8

# 3. 启用量化 (如果模型支持)
--quantization awq
```

### 4. 服务启动慢

首次启动需要下载模型 (~5GB)，请耐心等待。可以查看日志监控进度：

```bash
docker-compose logs -f mai-ui-2b
```

---

## 📊 API 使用示例

### Python 客户端

```python
from openai import OpenAI
import base64

# 初始化客户端
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed"  # vLLM 不需要 API key
)

# 读取图片并转换为 base64
def image_to_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

# 调用 MAI-UI 进行 GUI 元素定位
response = client.chat.completions.create(
    model="MAI-UI-2B",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "点击设置按钮"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_to_base64('screenshot.png')}"
                    }
                }
            ]
        }
    ],
    max_tokens=512,
    temperature=0.0
)

print(response.choices[0].message.content)
```

### cURL 测试

```bash
# 健康检查
curl http://localhost:8000/health

# 模型列表
curl http://localhost:8000/v1/models

# Chat 接口测试
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MAI-UI-2B",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 100
  }'
```

---

## 📁 项目结构建议

```
mai-ui-docker/
├── docker-compose.yml          # Docker Compose 配置
├── Dockerfile                  # 自定义镜像 (可选)
├── .env                        # 环境变量 (HF_TOKEN 等)
├── models/                     # 模型缓存目录
├── mai-ui-repo/                # MAI-UI 源码 (可选)
│   └── cookbook/               # 示例 Notebook
└── README.md                   # 部署说明
```

---

## 📝 快速启动脚本

创建 `start.sh`:

```bash
#!/bin/bash

set -e

echo "🚀 启动 MAI-UI 2B 服务..."

# 创建必要目录
mkdir -p ./models

# 检查 Docker
if ! command -v docker &> /dev/null; then
    echo "❌ 请先安装 Docker"
    exit 1
fi

# 检查 NVIDIA Docker 支持
if ! docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi &> /dev/null; then
    echo "❌ GPU 支持检查失败，请确保已安装 NVIDIA Container Toolkit"
    exit 1
fi

echo "✅ GPU 支持检查通过"

# 启动服务
docker-compose up -d

echo "⏳ 等待服务启动..."
sleep 10

# 检查健康状态
for i in {1..30}; do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo "✅ MAI-UI 2B 服务已就绪！"
        echo "📍 API 地址: http://localhost:8000/v1"
        echo "📍 健康检查: http://localhost:8000/health"
        exit 0
    fi
    echo "⏳ 等待中... ($i/30)"
    sleep 10
done

echo "❌ 服务启动超时，请检查日志: docker-compose logs -f"
exit 1
```

```bash
chmod +x start.sh
./start.sh
```

---

## 📄 许可证

MAI-UI 采用 Apache 2.0 许可证开源。

---

**更新时间**: 2026-02-03

**维护者**: [阿沃的 AI 项目]
