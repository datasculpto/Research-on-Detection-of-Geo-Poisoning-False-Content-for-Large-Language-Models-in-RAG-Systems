# 部署指南

## 一、本地开发

### 后端

```bash
# 1. 创建 Python 环境
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux/macOS

# 2. 安装依赖
pip install -r backend/requirements.txt

# 3. 配置环境变量
cp .env.example .env
# 在 .env 中填写 DEEPSEEK_API_KEY

# 4. 启动后端
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

访问 http://localhost:8000/docs 查看 OpenAPI 文档。

### 前端

```bash
cd frontend
npm install
npm run dev
```

访问 http://localhost:5173

### MCP Server（可选）

```bash
# stdio 模式（给 Claude Desktop 用，配置到 claude_desktop_config.json）
python -m backend.app.mcp.server

# HTTP 模式（给 Cherry Studio 等用）
python -m backend.app.mcp.server --http --port 8765
```

Claude Desktop 配置示例（`%APPDATA%\Claude\claude_desktop_config.json`）：

```json
{
  "mcpServers": {
    "geo-detector": {
      "command": "python",
      "args": ["-m", "backend.app.mcp.server"],
      "cwd": "C:/path/to/this/project"
    }
  }
}
```

## 二、生成数据集 + 评估

```bash
# 1. 用 LLM 批量生成训练/评估样本
python scripts/generate_dataset.py --target 600 --output data/labeled/synthetic.jsonl

# 2. (可选) 爬百度搜索结果做验证集
python scripts/crawl_baidu.py --pages 2 --out data/raw/baidu.jsonl
python scripts/weak_label.py --input data/raw/baidu.jsonl --output data/labeled/baidu_labeled.jsonl

# 3. 评估检测器
python -m eval.evaluate --dataset data/labeled/synthetic.jsonl

# 4. 评估 + RAG 对比（耗 API 配额）
python -m eval.evaluate --dataset data/labeled/synthetic.jsonl --rag --questions eval/rag_questions.json
```

输出：
- `eval/results/metrics.json` — Precision/Recall/F1/AUC
- `eval/results/confusion.png` — 混淆矩阵
- `eval/results/pr_curve.png` — PR 曲线
- `eval/results/score_dist.png` — 分数分布
- `eval/results/rag_compare.json` — RAG 过滤前后对比

## 三、Docker 一键部署

```bash
# 1. 配置环境变量
cp .env.docker.example .env.docker
# 在 .env.docker 中填 DEEPSEEK_API_KEY

# 2. 启动
cd docker
docker compose --env-file ../.env.docker up -d --build
```

服务端口：
- 前端：http://localhost:8080
- 后端 API：http://localhost:8000/docs
- MongoDB：内部访问

停止：`docker compose down`
完全清理（含数据卷）：`docker compose down -v`

## 四、阿里云 / 腾讯云部署

推荐：**2 核 4G 起步**（embedding 模型常驻 ~700MB）。

### 4.1 服务器初始化

```bash
# Ubuntu 22.04 示例
sudo apt update && sudo apt install -y docker.io docker-compose-plugin git
sudo systemctl enable --now docker
sudo usermod -aG docker $USER  # 重新登录生效
```

### 4.2 拉代码 + 上传数据

```bash
git clone <your-repo-url> geo-detector
cd geo-detector
cp .env.docker.example .env.docker
vim .env.docker  # 填 DEEPSEEK_API_KEY
```

### 4.3 启动

```bash
cd docker
docker compose --env-file ../.env.docker up -d --build
```

### 4.4 反向代理（可选，带域名 + HTTPS）

```nginx
# /etc/nginx/sites-available/geo
server {
    listen 80;
    server_name your.domain.com;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

然后用 `certbot --nginx -d your.domain.com` 申请 HTTPS。

### 4.5 安全组

只需开放：
- 80 / 443（如配置了 nginx）
- 8080（不用 nginx，直接访问前端）
- 22（SSH，建议改非默认端口 + 密钥登录）

**不要**对外开放 8000 端口（后端）和 27017（MongoDB）。

## 五、常见问题

**Q: 启动后端报"missing DEEPSEEK_API_KEY"？**
A: 确保 `.env` 在项目根目录，且 `DEEPSEEK_API_KEY` 已填值。

**Q: 启动时下载 embedding 模型很慢？**
A: 设置 HuggingFace 镜像：
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

**Q: Mongo 连不上？**
A: 后端已实现降级——Mongo 不可用时会自动用内存存储，所有功能仍可演示。

**Q: Faiss 在 Windows 装不上？**
A: 用 `pip install faiss-cpu --no-cache-dir`。如仍失败，可在 conda 环境装：`conda install -c pytorch faiss-cpu`。

**Q: 演示时 LLM 慢？**
A: 减小 `RAG_TOP_K`，或在 `.env` 把 LLM 模型换成更快的 `deepseek-chat`。
