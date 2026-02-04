# MAI-UI 2B Ollama 服务器部署指南

## 📖 概述

本指南介绍如何在已安装 Ollama 的服务器上部署 **MAI-UI 2B** GUI 智能体模型。

---

## 🖥️ 服务器要求

### 硬件要求

| 配置项 | 最低要求 | 推荐配置 |
|--------|----------|----------|
| **GPU** | NVIDIA GPU (8GB+ 显存) | RTX 3090/4090 (24GB) |
| **内存** | 16GB | 32GB+ |
| **磁盘** | 10GB 可用空间 | 20GB+ SSD |
| **CUDA** | 11.8+ | 12.1+ |

### 显存需求估算 (MAI-UI 2B)

| 精度 | 模型权重 | KV Cache | 总计估算 |
|------|----------|----------|----------|
| FP16 | ~4GB | 2-4GB | **6-8GB** |
| INT8 | ~2GB | 2-4GB | **4-6GB** |
| INT4 | ~1GB | 2-4GB | **3-5GB** |

---

## 🚀 快速部署步骤

### 步骤 1: 确认 Ollama 已安装并运行

```bash
# 检查 Ollama 版本
ollama --version

# 确认 Ollama 服务运行中
ollama list

# 如果服务未运行，启动服务
ollama serve &
```

### 步骤 2: 下载 MAI-UI 2B 模型

```bash
# 方式一：使用社区转换版本（推荐，更快）
ollama pull maternion/mai-ui:2b

# 查看已下载的模型
ollama list
```

### 步骤 3: 验证模型

```bash
# 简单测试
ollama run maternion/mai-ui:2b "Hello, describe this interface"

# 查看模型信息
ollama show maternion/mai-ui:2b
```

---

## ⚙️ 配置 API 服务

### 启动 API 服务

Ollama 默认在 `localhost:11434` 提供 API 服务：

```bash
# 前台运行
ollama serve

# 后台运行
nohup ollama serve > /var/log/ollama.log 2>&1 &

# 使用 systemd (Linux)
sudo systemctl start ollama
sudo systemctl enable ollama  # 开机自启
```

### 修改监听地址（远程访问）

如果需要从其他机器访问，需要修改监听地址：

```bash
# 方式一：环境变量
export OLLAMA_HOST=0.0.0.0:11434
ollama serve

# 方式二：修改 systemd 配置 (Linux)
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/override.conf << EOF
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
EOF

sudo systemctl daemon-reload
sudo systemctl restart ollama
```

### 配置跨域访问 (CORS)

```bash
export OLLAMA_ORIGINS="*"
# 或限制特定域名
export OLLAMA_ORIGINS="http://localhost:3000,https://your-frontend.com"
```

---

## 🔧 API 使用示例

### 健康检查

```bash
curl http://localhost:11434/api/tags
```

### 文本对话

```bash
curl http://localhost:11434/api/generate \
  -d '{
    "model": "maternion/mai-ui:2b",
    "prompt": "你好，请介绍一下自己",
    "stream": false
  }'
```

### 多模态请求（带图片）

MAI-UI 是视觉语言模型，支持图片输入：

```bash
# 图片需要转换为 base64
IMAGE_B64=$(base64 -i screenshot.png | tr -d '\n')

curl http://localhost:11434/api/generate \
  -d "{
    \"model\": \"maternion/mai-ui:2b\",
    \"prompt\": \"请点击设置按钮\",
    \"images\": [\"$IMAGE_B64\"],
    \"stream\": false
  }"
```

### Python 客户端

```python
import ollama
import base64

# 初始化客户端（如果是远程服务器）
# import os
# os.environ['OLLAMA_HOST'] = 'http://your-server:11434'

# 读取图片
def image_to_base64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode()

# GUI 元素定位
response = ollama.generate(
    model='maternion/mai-ui:2b',
    prompt='点击搜索按钮',
    images=[image_to_base64('screenshot.png')]
)

print(response['response'])
```

### OpenAI 兼容 API

Ollama 提供 OpenAI 兼容的 API 端点：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"  # 任意值即可
)

response = client.chat.completions.create(
    model="maternion/mai-ui:2b",
    messages=[
        {
            "role": "user",
            "content": "Hello, how are you?"
        }
    ]
)
print(response.choices[0].message.content)
```

---

## 🐳 Docker 部署 Ollama + MAI-UI 2B

如果服务器尚未安装 Ollama，可以使用 Docker：

### docker-compose.yml

```yaml
version: '3.8'

services:
  ollama:
    image: ollama/ollama:latest
    container_name: ollama-mai-ui
    ports:
      - "11434:11434"
    volumes:
      - ollama_data:/root/.ollama
    environment:
      - OLLAMA_HOST=0.0.0.0:11434
      - OLLAMA_ORIGINS=*
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped

volumes:
  ollama_data:
```

### 启动并下载模型

```bash
# 启动 Ollama 服务
docker-compose up -d

# 等待服务就绪
sleep 10

# 下载 MAI-UI 2B 模型
docker exec -it ollama-mai-ui ollama pull maternion/mai-ui:2b

# 验证
docker exec -it ollama-mai-ui ollama list
```

---

## 📊 性能调优

### GPU 内存优化

```bash
# 限制 GPU 内存使用
export OLLAMA_GPU_MEMORY=8GB

# 设置最大并发请求数
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NUM_PARALLEL=2
```

### 模型参数调整

创建自定义 Modelfile：

```bash
cat << 'EOF' > Modelfile
FROM maternion/mai-ui:2b

# 设置上下文长度
PARAMETER num_ctx 4096

# 降低温度使输出更确定
PARAMETER temperature 0.0

# 设置 Top-P
PARAMETER top_p 0.9

# 系统提示词（可选）
SYSTEM "你是一个 GUI 智能体，帮助用户定位和操作界面元素。"
EOF

# 创建自定义模型
ollama create mai-ui-custom -f Modelfile

# 使用自定义模型
ollama run mai-ui-custom
```

---

## 🔍 常见问题

### 1. 模型下载失败

```bash
# 检查网络连接
curl -I https://ollama.com

# 使用代理
export HTTPS_PROXY=http://proxy:port
ollama pull maternion/mai-ui:2b
```

### 2. GPU 未识别

```bash
# 检查 NVIDIA 驱动
nvidia-smi

# 检查 CUDA
nvcc --version

# 检查 Ollama GPU 支持
ollama list --verbose
```

### 3. 内存不足

```bash
# 卸载其他模型
ollama rm <other-model>

# 减少上下文长度
# 在 Modelfile 中设置 PARAMETER num_ctx 2048
```

### 4. 远程无法访问

```bash
# 确认监听地址
netstat -tlnp | grep 11434

# 检查防火墙
sudo firewall-cmd --add-port=11434/tcp --permanent
sudo firewall-cmd --reload

# 或使用 ufw
sudo ufw allow 11434/tcp
```

---

## 📋 快速命令参考

```bash
# 模型管理
ollama list                          # 列出所有模型
ollama pull maternion/mai-ui:2b      # 下载模型
ollama rm maternion/mai-ui:2b        # 删除模型
ollama show maternion/mai-ui:2b      # 显示模型信息
ollama cp mai-ui:2b mai-ui-backup    # 复制模型

# 运行模型
ollama run maternion/mai-ui:2b       # 交互式运行
ollama run maternion/mai-ui:2b "prompt" # 单次运行

# 服务管理
ollama serve                         # 启动服务
ollama ps                            # 查看运行中的模型

# API 测试
curl http://localhost:11434/api/tags # 列出模型
curl http://localhost:11434/         # 健康检查
```

---

## 🔗 相关链接

- **Ollama 官网**: https://ollama.com
- **Ollama GitHub**: https://github.com/ollama/ollama
- **MAI-UI GitHub**: https://github.com/Tongyi-MAI/MAI-UI
- **MAI-UI 2B HuggingFace**: https://huggingface.co/Tongyi-MAI/MAI-UI-2B
- **Ollama 模型库**: https://ollama.com/library

---

**更新时间**: 2026-02-03
