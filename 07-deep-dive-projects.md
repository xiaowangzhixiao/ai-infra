# 进阶项目实战

> 5 个有递进关系的工程项目，从 SFT 训练到端到端 MLOps 平台

---

## 项目概览

| 项目 | 难度 | 核心技术 | 预计时间 |
|------|------|---------|---------|
| [项目1：LLM SFT 训练流水线](#项目1) | 🟡 | DeepSpeed ZeRO-3, W&B | 1-2 周 |
| [项目2：生产级推理服务](#项目2) | 🟡 | vLLM, Nginx, Prometheus | 1-2 周 |
| [项目3：数据清洗去重管道](#项目3) | 🔴 | datatrove, MinHash, Spark | 2-4 周 |
| [项目4：GPU 任务调度器](#项目4) | 🔴 | Kubernetes CRD, Gang Scheduling | 4-8 周 |
| [项目5：端到端 MLOps 平台 MVP](#项目5) | 🔴 | Argo, MLflow, KServe, GitHub Actions | 4-8 周 |

**建议顺序**：项目 1 → 项目 2 → 项目 3 → 项目 5 → 项目 4（调度器最难，可选）

---

## 项目1：从零构建 LLM SFT 训练流水线 🟡 {#项目1}

### 背景

从原始对话数据到可用的微调模型，包含数据处理、分布式训练、监控和评测的完整链路。

### 技术选型理由

- **DeepSpeed ZeRO-3**：8B 模型在 4×A100 80GB 上正好能用 ZeRO-2，70B 必须 ZeRO-3
- **Gradient Checkpointing**：显存换计算，可以减少约 60% 显存，代价是速度慢 30%
- **W&B**：最适合实验追踪的工具，可视化好，团队协作方便

### 目录结构

```
sft-pipeline/
├── data/
│   ├── raw/                    # 原始数据
│   ├── processed/              # 处理后数据
│   └── prepare_data.py
├── configs/
│   ├── llama3_sft.yaml         # 训练配置
│   └── ds_zero3.json           # DeepSpeed 配置
├── src/
│   ├── dataset.py
│   ├── trainer.py
│   └── utils.py
├── eval/
│   ├── run_mmlu.py
│   └── run_mt_bench.py
├── train.py
└── requirements.txt
```

### 步骤一：数据准备（ShareGPT → ChatML）

```python
# data/prepare_data.py

import json
from pathlib import Path
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer

def sharegpt_to_chatml(sample: dict, system_prompt: str = None) -> str:
    """将 ShareGPT 格式转为 ChatML 格式"""
    system = system_prompt or sample.get("system", "You are a helpful assistant.")
    result = f"<|im_start|>system\n{system}\n<|im_end|>\n"
    
    for turn in sample["conversations"]:
        if turn["from"] == "human":
            role = "user"
        elif turn["from"] in ("gpt", "assistant"):
            role = "assistant"
        else:
            continue  # 跳过 system 等其他角色
        
        result += f"<|im_start|>{role}\n{turn['value']}\n<|im_end|>\n"
    
    return result

def quality_filter(sample: dict) -> bool:
    """过滤低质量样本"""
    convs = sample.get("conversations", [])
    if len(convs) < 2:
        return False
    if convs[0]["from"] != "human":
        return False
    # 过滤回复过短的样本
    for turn in convs:
        if turn["from"] in ("gpt", "assistant"):
            if len(turn["value"].strip()) < 10:
                return False
    return True

def prepare_dataset(
    dataset_name: str = "teknium/OpenHermes-2.5",
    output_dir: str = "./data/processed",
    tokenizer_path: str = "meta-llama/Meta-Llama-3-8B",
    max_length: int = 4096,
    num_proc: int = 16,
):
    """完整数据准备流程"""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    tokenizer.pad_token = tokenizer.eos_token
    
    # 加载数据
    print(f"Loading dataset: {dataset_name}")
    dataset = load_dataset(dataset_name, split="train")
    print(f"Raw size: {len(dataset)}")
    
    # 质量过滤
    dataset = dataset.filter(quality_filter, num_proc=num_proc)
    print(f"After filter: {len(dataset)}")
    
    # 转换格式
    def convert_and_tokenize(examples):
        texts = [sharegpt_to_chatml(s) for s in examples["conversations_formatted"]]
        
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=True,
        )
        
        # 为 SFT 设置 labels（只对 assistant 部分计算 loss）
        labels = []
        for input_ids in tokenized["input_ids"]:
            label = input_ids.copy()
            # 找到所有 assistant token 的起止位置，其余设为 -100（忽略）
            im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
            # ... 具体实现见完整代码
            labels.append(label)
        
        tokenized["labels"] = labels
        return tokenized
    
    # 这里用简化版：直接用 text，训练时所有 token 都计算 loss
    def simple_tokenize(examples):
        texts = []
        for conv in examples["conversations"]:
            # 重建 ShareGPT 格式的字典结构
            sample = {"conversations": conv} if isinstance(conv, list) else conv
            try:
                text = sharegpt_to_chatml(sample)
                texts.append(text)
            except:
                texts.append("")
        
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized
    
    tokenized = dataset.map(
        simple_tokenize,
        batched=True,
        num_proc=num_proc,
        remove_columns=dataset.column_names,
    )
    
    # 过滤空样本
    tokenized = tokenized.filter(lambda x: len(x["input_ids"]) > 10)
    
    # 保存
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    tokenized.save_to_disk(str(output_path))
    print(f"Saved {len(tokenized)} samples to {output_path}")
    
    return tokenized

if __name__ == "__main__":
    prepare_dataset()
```

### 步骤二：DeepSpeed ZeRO-3 配置

```json
// configs/ds_zero3.json
{
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "sub_group_size": 1000000000,
    "reduce_bucket_size": "auto",
    "stage3_prefetch_bucket_size": "auto",
    "stage3_param_persistence_threshold": "auto",
    "stage3_max_live_parameters": 1000000000,
    "stage3_max_reuse_distance": 1000000000,
    "stage3_gather_16bit_weights_on_model_save": true
  },
  "bf16": {
    "enabled": true
  },
  "gradient_clipping": 1.0,
  "train_micro_batch_size_per_gpu": 2,
  "gradient_accumulation_steps": 8,
  "steps_per_print": 50,
  "wall_clock_breakdown": false,
  "zero_allow_untested_optimizer": true
}
```

### 步骤三：主训练脚本

```python
# train.py
import os
import wandb
import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
)

def main():
    # W&B 初始化
    wandb.init(
        project="llm-sft",
        name=os.environ.get("EXPERIMENT_NAME", "llama3-8b-sft"),
        config={
            "model": "meta-llama/Meta-Llama-3-8B",
            "dataset": "openhermes-2.5",
            "max_length": 4096,
            "learning_rate": 2e-5,
        },
    )
    
    # 加载 tokenizer 和模型
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Meta-Llama-3-8B",
        torch_dtype=torch.bfloat16,
        use_cache=False,   # gradient checkpointing 时必须关闭
    )
    
    # 开启 gradient checkpointing（减少显存）
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    
    # 加载处理好的数据
    dataset = load_from_disk("./data/processed")
    dataset = dataset.train_test_split(test_size=0.01, seed=42)
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir="./checkpoints",
        num_train_epochs=3,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,   # 等效 batch_size=16
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        tf32=True,                        # Ampere GPU 加速
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="wandb",
        dataloader_num_workers=8,
        dataloader_pin_memory=True,
        # DeepSpeed
        deepspeed="./configs/ds_zero3.json",
        # 梯度裁剪
        max_grad_norm=1.0,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    
    # 自动恢复 checkpoint
    trainer.train(resume_from_checkpoint=True)
    
    # 保存最终模型
    trainer.save_model("./outputs/final")
    tokenizer.save_pretrained("./outputs/final")
    
    wandb.finish()

if __name__ == "__main__":
    main()
```

### 步骤四：评测脚本

```python
# eval/run_mmlu.py
"""
使用 lm-evaluation-harness 跑 MMLU 评测
"""

import subprocess
import json
import sys

def run_mmlu(model_path: str, output_file: str = "eval_results.json"):
    """运行 MMLU 评测"""
    cmd = [
        "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={model_path},dtype=bfloat16",
        "--tasks", "mmlu",
        "--num_fewshot", "5",
        "--batch_size", "auto:8",
        "--output_path", output_file,
        "--log_samples",
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        sys.exit(1)
    
    # 解析结果
    with open(output_file) as f:
        results = json.load(f)
    
    mmlu_score = results["results"]["mmlu"]["acc,none"]
    print(f"MMLU Score: {mmlu_score:.4f}")
    return mmlu_score

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default="eval_results.json")
    args = parser.parse_args()
    
    score = run_mmlu(args.model, args.output)
    print(f"Final MMLU: {score:.4f}")
```

### 完整启动命令

```bash
# 安装依赖
pip install torch transformers deepspeed wandb datasets accelerate peft lm-eval

# 准备数据（约 30 分钟）
python data/prepare_data.py

# 4 卡训练（约 8-12 小时）
deepspeed --num_gpus=4 train.py

# 评测
pip install lm-eval
python eval/run_mmlu.py --model ./outputs/final

# 或用 lm_eval CLI 直接跑
lm_eval \
    --model hf \
    --model_args pretrained=./outputs/final,dtype=bfloat16 \
    --tasks mmlu,hellaswag,arc_challenge \
    --batch_size auto
```

### 扩展方向

- 接入 **LoRA / QLoRA** 降低显存需求（可在消费级 GPU 上跑）
- 添加 **DPO/RLHF** 对齐流程
- 支持**多轮断点续训**（记录 epoch/step 状态）
- 接入 **lm-evaluation-harness** 更多 benchmark

---

## 项目2：生产级推理服务 🟡 {#项目2}

### 背景

将微调好的模型部署为高可用、可监控的生产推理服务，支持并发请求、限流、多租户。

### 技术选型理由

- **vLLM**：业界最成熟的 LLM 推理框架，PagedAttention 技术大幅提升并发
- **Nginx**：成熟的反向代理，配置简单，least_conn 算法适合 LLM 长尾请求
- **Prometheus + Grafana**：标准可观测性栈

### Docker Compose 完整配置

```yaml
# docker-compose.yml
version: '3.8'

services:
  # vLLM 实例 1
  vllm-0:
    image: vllm/vllm-openai:latest
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=0,1
      - CUDA_VISIBLE_DEVICES=0,1
    volumes:
      - ./models:/models:ro
      - /dev/shm:/dev/shm  # 共享内存，tensor parallel 需要
    command:
      - --model=/models/llama3-8b-sft
      - --tensor-parallel-size=2
      - --max-model-len=8192
      - --port=8000
      - --host=0.0.0.0
      - --max-num-seqs=256
      - --gpu-memory-utilization=0.90
      - --enable-prefix-caching     # 前缀缓存，加速多轮对话
    ports:
      - "8000:8000"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  # vLLM 实例 2
  vllm-1:
    image: vllm/vllm-openai:latest
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=2,3
    volumes:
      - ./models:/models:ro
      - /dev/shm:/dev/shm
    command:
      - --model=/models/llama3-8b-sft
      - --tensor-parallel-size=2
      - --max-model-len=8192
      - --port=8001
      - --host=0.0.0.0
      - --max-num-seqs=256
      - --gpu-memory-utilization=0.90
      - --enable-prefix-caching
    ports:
      - "8001:8001"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8001/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  # Nginx 负载均衡
  nginx:
    image: nginx:alpine
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
    ports:
      - "80:80"
      - "443:443"
    depends_on:
      - vllm-0
      - vllm-1

  # API Key 管理（简单版，用 Redis）
  redis:
    image: redis:7-alpine
    volumes:
      - redis_data:/data
    command: redis-server --appendonly yes

  # API Gateway（限流 + 认证）
  api-gateway:
    build: ./api-gateway
    environment:
      - REDIS_URL=redis://redis:6379
      - VLLM_UPSTREAM=http://nginx:80
    ports:
      - "8080:8080"
    depends_on:
      - redis
      - nginx

  # Prometheus
  prometheus:
    image: prom/prometheus:latest
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
    ports:
      - "9090:9090"

  # Grafana
  grafana:
    image: grafana/grafana:latest
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    volumes:
      - grafana_data:/var/lib/grafana
      - ./grafana/dashboards:/etc/grafana/provisioning/dashboards
    ports:
      - "3000:3000"

volumes:
  redis_data:
  grafana_data:
```

### Nginx 配置

```nginx
# nginx.conf
worker_processes auto;
worker_rlimit_nofile 65535;

events {
    worker_connections 4096;
    use epoll;
}

http {
    # 上游服务器
    upstream vllm_cluster {
        least_conn;  # 最少连接数（LLM 长尾请求必须用这个）
        
        server vllm-0:8000 weight=1 max_fails=3 fail_timeout=30s;
        server vllm-1:8001 weight=1 max_fails=3 fail_timeout=30s;
        
        keepalive 32;
        keepalive_requests 1000;
        keepalive_timeout 60s;
    }

    # 日志格式（包含请求延迟）
    log_format llm_access '$remote_addr - $remote_user [$time_local] '
                           '"$request" $status $body_bytes_sent '
                           '"$http_referer" "$http_user_agent" '
                           'rt=$request_time uct=$upstream_connect_time '
                           'uht=$upstream_header_time urt=$upstream_response_time';

    access_log /var/log/nginx/access.log llm_access;

    server {
        listen 80;
        server_name _;

        # 全局超时（LLM 生成可能很慢）
        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
        proxy_connect_timeout 10s;

        # 转发到 vLLM
        location /v1/ {
            proxy_pass http://vllm_cluster;
            proxy_http_version 1.1;
            proxy_set_header Connection "";
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            
            # 流式输出必须关闭缓冲
            proxy_buffering off;
            proxy_cache off;
            chunked_transfer_encoding on;
        }

        # 健康检查端点
        location /health {
            access_log off;
            return 200 "OK\n";
            add_header Content-Type text/plain;
        }

        # Nginx 状态（供 Prometheus 抓取）
        location /nginx_status {
            stub_status on;
            allow 127.0.0.1;
            deny all;
        }
    }
}
```

### API Gateway（限流 + 多租户）

```python
# api-gateway/main.py
import asyncio
import hashlib
import time
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import httpx
import redis.asyncio as aioredis

app = FastAPI(title="LLM API Gateway")
security = HTTPBearer()

# Redis 连接
redis_client = aioredis.from_url("redis://redis:6379")

VLLM_UPSTREAM = "http://nginx:80"

# API Key → 用户/速率限制 配置
API_KEY_LIMITS = {
    "sk-test-key-001": {"rpm": 60, "tpd": 100_000, "tier": "free"},
    "sk-pro-key-001": {"rpm": 600, "tpd": 1_000_000, "tier": "pro"},
}

async def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """验证 API Key"""
    api_key = credentials.credentials
    if api_key not in API_KEY_LIMITS:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key

async def rate_limit(api_key: str):
    """滑动窗口限流（每分钟请求数）"""
    limits = API_KEY_LIMITS[api_key]
    rpm_limit = limits["rpm"]
    
    # Redis key：api_key:minute:timestamp
    minute_key = f"ratelimit:{api_key}:{int(time.time() / 60)}"
    
    current = await redis_client.incr(minute_key)
    if current == 1:
        await redis_client.expire(minute_key, 120)  # 2 分钟过期
    
    if current > rpm_limit:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded: {rpm_limit} requests/minute",
            headers={"Retry-After": "60"},
        )

@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    api_key: str = Depends(verify_api_key),
):
    """代理到 vLLM，带限流"""
    await rate_limit(api_key)
    
    body = await request.body()
    
    async with httpx.AsyncClient(timeout=300) as client:
        response = await client.post(
            f"{VLLM_UPSTREAM}/v1/chat/completions",
            content=body,
            headers={"Content-Type": "application/json"},
        )
    
    return response.json()

@app.get("/v1/models")
async def list_models(api_key: str = Depends(verify_api_key)):
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(f"{VLLM_UPSTREAM}/v1/models")
    return response.json()
```

### Prometheus 配置

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'vllm'
    static_configs:
      - targets: ['vllm-0:8000', 'vllm-1:8001']
    metrics_path: '/metrics'

  - job_name: 'nginx'
    static_configs:
      - targets: ['nginx-exporter:9113']

  - job_name: 'api-gateway'
    static_configs:
      - targets: ['api-gateway:8080']
    metrics_path: '/metrics'
```

### 压测脚本

```python
# loadtest/locustfile.py
from locust import HttpUser, task, between
import json
import random

PROMPTS = [
    "Explain the difference between CPU and GPU in simple terms.",
    "Write a Python function to sort a list of dictionaries by a key.",
    "What is the capital of France?",
    "Summarize the key principles of distributed systems.",
]

class LLMUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def chat_completion(self):
        self.client.post(
            "/v1/chat/completions",
            json={
                "model": "llama3-8b-sft",
                "messages": [
                    {"role": "user", "content": random.choice(PROMPTS)}
                ],
                "max_tokens": 200,
                "stream": False,
            },
            headers={"Authorization": "Bearer sk-test-key-001"},
        )
```

```bash
# 启动服务
docker-compose up -d

# 等待健康检查通过
sleep 60

# 压测：50 用户，5 用户/秒，持续 120 秒
locust -f loadtest/locustfile.py \
    --headless \
    --host http://localhost:8080 \
    -u 50 -r 5 \
    --run-time 120s \
    --html report.html
```

---

## 项目3：构建数据清洗去重管道 🔴 {#项目3}

### 背景

从原始 Common Crawl WARC 文件构建高质量预训练语料，输出 MosaicML Streaming 格式供训练使用。

### 技术选型理由

- **datatrove**：模块化设计，每个步骤可单独替换，内置分布式支持
- **MinHash**：O(n) 复杂度的近似去重，适合亿级文档
- **MosaicML Streaming**：支持多节点随机访问，训练时无需预先 shuffle

### 完整 Pipeline

```python
# pipeline/cc_pipeline.py

from datatrove.pipeline.readers import WarcReader
from datatrove.pipeline.filters import (
    LanguageFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    C4QualityFilter,
    URLFilter,
)
from datatrove.pipeline.dedup import (
    MinhashDedupSignature,
    MinhashDedupBuckets,
    MinhashDedupFilter,
    MinhashConfig,
)
from datatrove.pipeline.writers import JsonlWriter
from datatrove.pipeline.readers import JsonlReader
from datatrove.executor import LocalPipelineExecutor

MINHASH_CONFIG = MinhashConfig(
    num_buckets=14,
    hashes_per_bucket=8,
    n_grams=5,
)

BASE_DIR = "./output"

# 阶段 1：过滤
filter_executor = LocalPipelineExecutor(
    pipeline=[
        WarcReader(data_folder="./data/warc/"),
        URLFilter(),
        LanguageFilter(languages=("en",), language_threshold=0.65),
        GopherQualityFilter(min_doc_words=50, max_doc_words=100_000),
        GopherRepetitionFilter(),
        C4QualityFilter(),
        JsonlWriter(f"{BASE_DIR}/filtered/"),
    ],
    tasks=32,
    workers=8,
    logging_dir=f"{BASE_DIR}/logs/filter/",
)

# 阶段 2：计算 MinHash 签名
sig_executor = LocalPipelineExecutor(
    pipeline=[
        JsonlReader(f"{BASE_DIR}/filtered/"),
        MinhashDedupSignature(
            output_folder=f"{BASE_DIR}/sigs/",
            config=MINHASH_CONFIG,
        ),
    ],
    tasks=32,
    workers=8,
    logging_dir=f"{BASE_DIR}/logs/sig/",
)

# 阶段 3：MinHash 桶聚合
bucket_executor = LocalPipelineExecutor(
    pipeline=[
        MinhashDedupBuckets(
            data_folder=f"{BASE_DIR}/sigs/",
            output_folder=f"{BASE_DIR}/buckets/",
            config=MINHASH_CONFIG,
        ),
    ],
    tasks=MINHASH_CONFIG.num_buckets,  # 每个桶一个任务
    workers=MINHASH_CONFIG.num_buckets,
    logging_dir=f"{BASE_DIR}/logs/bucket/",
)

# 阶段 4：去重过滤
dedup_executor = LocalPipelineExecutor(
    pipeline=[
        JsonlReader(f"{BASE_DIR}/filtered/"),
        MinhashDedupFilter(data_folder=f"{BASE_DIR}/buckets/"),
        JsonlWriter(f"{BASE_DIR}/deduped/"),
    ],
    tasks=32,
    workers=8,
    logging_dir=f"{BASE_DIR}/logs/dedup/",
)

if __name__ == "__main__":
    import time
    stages = [
        ("filter", filter_executor),
        ("minhash_sig", sig_executor),
        ("minhash_bucket", bucket_executor),
        ("dedup", dedup_executor),
    ]
    
    for name, executor in stages:
        print(f"\n{'='*50}")
        print(f"Stage: {name}")
        t0 = time.time()
        executor.run()
        print(f"Done in {time.time()-t0:.1f}s")
```

### 自定义 MinHash 去重实现

```python
# pipeline/custom_dedup.py
# 当需要更细粒度控制时的手动实现

import hashlib
import struct
import numpy as np
from datasketch import MinHash, MinHashLSH

def get_ngrams(text: str, n: int = 5) -> set[str]:
    """获取 n-gram shingles"""
    words = text.lower().split()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i:i+n]) for i in range(len(words) - n + 1)}

def compute_minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    for shingle in get_ngrams(text):
        m.update(shingle.encode("utf-8"))
    return m

def build_lsh_index(documents: list[dict], num_perm: int = 128, threshold: float = 0.8):
    """构建 LSH 索引"""
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    minhashes = {}
    
    for doc in documents:
        doc_id = doc["id"]
        m = compute_minhash(doc["text"], num_perm)
        minhashes[doc_id] = m
        
        # 检查是否与已有文档重复
        duplicates = lsh.query(m)
        if not duplicates:
            lsh.insert(doc_id, m)
        else:
            # 是重复文档，跳过
            pass
    
    return lsh, minhashes

# 大规模场景：分批处理
def deduplicate_large_corpus(
    input_files: list[str],
    output_dir: str,
    threshold: float = 0.8,
    batch_size: int = 100_000,
):
    """分批处理大规模语料去重"""
    from pathlib import Path
    import json
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    seen_hashes = set()  # 精确哈希
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    doc_count = 0
    kept_count = 0
    
    for input_file in input_files:
        with open(input_file) as f, \
             open(output_path / Path(input_file).name, "w") as out:
            
            for line in f:
                doc = json.loads(line)
                text = doc["text"]
                doc_count += 1
                
                # 1. 精确哈希去重（快速）
                exact_hash = hashlib.md5(" ".join(text.split()).encode()).hexdigest()
                if exact_hash in seen_hashes:
                    continue
                seen_hashes.add(exact_hash)
                
                # 2. MinHash 模糊去重（找相似）
                m = compute_minhash(text)
                duplicates = lsh.query(m)
                if duplicates:
                    continue  # 有相似文档，跳过
                
                # 保留文档
                lsh.insert(str(doc_count), m)
                out.write(json.dumps(doc) + "\n")
                kept_count += 1
    
    dedup_ratio = 1 - kept_count / max(doc_count, 1)
    print(f"Dedup rate: {dedup_ratio:.2%} ({doc_count} → {kept_count})")
    return kept_count
```

### 转换为 MosaicML Streaming 格式

```python
# pipeline/convert_to_mds.py

import json
import numpy as np
from pathlib import Path
from streaming import MDSWriter
from transformers import AutoTokenizer
from concurrent.futures import ProcessPoolExecutor

def convert_jsonl_to_mds(
    input_dir: str,
    output_dir: str,
    tokenizer_path: str = "meta-llama/Meta-Llama-3-8B",
    max_length: int = 4096,
    num_workers: int = 16,
):
    """将 JSONL 格式转换为 MDS 格式"""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    
    columns = {
        "tokens": "ndarray:int32",
        "num_tokens": "int32",
    }
    
    input_files = list(Path(input_dir).glob("*.jsonl"))
    print(f"Found {len(input_files)} input files")
    
    with MDSWriter(out=output_dir, columns=columns, compression="zstd") as writer:
        for input_file in input_files:
            with open(input_file) as f:
                for line in f:
                    doc = json.loads(line)
                    text = doc.get("text", "")
                    
                    if not text.strip():
                        continue
                    
                    # Tokenize
                    tokens = tokenizer.encode(
                        text,
                        truncation=True,
                        max_length=max_length,
                    )
                    tokens.append(tokenizer.eos_token_id)
                    
                    if len(tokens) < 10:
                        continue
                    
                    writer.write({
                        "tokens": np.array(tokens, dtype=np.int32),
                        "num_tokens": np.int32(len(tokens)),
                    })
    
    print(f"Conversion complete: {output_dir}")

if __name__ == "__main__":
    convert_jsonl_to_mds(
        input_dir="./output/deduped/",
        output_dir="./output/mds/",
    )
```

---

## 项目4：简易 GPU 任务调度器 🔴 {#项目4}

### 背景

实现一个基于 Kubernetes 的 GPU 任务调度器，支持 Gang Scheduling（组调度）和优先级抢占，解决多个训练任务争抢 GPU 的问题。

### 核心概念

```
Gang Scheduling：一个训练 job 的所有 worker 必须同时启动
                 否则部分 worker 等待会造成 GPU 浪费

优先级抢占：高优先级任务可以抢占低优先级任务的资源
           被抢占任务需要保存 checkpoint 后释放
```

### CRD 定义

```yaml
# crd/gpu-job.yaml
apiVersion: apiextensions.k8s.io/v1
kind: CustomResourceDefinition
metadata:
  name: gpujobs.scheduling.example.com
spec:
  group: scheduling.example.com
  versions:
    - name: v1alpha1
      served: true
      storage: true
      schema:
        openAPIV3Schema:
          type: object
          properties:
            spec:
              type: object
              properties:
                gpuCount:
                  type: integer
                  description: "Total GPUs needed (must be available simultaneously)"
                priority:
                  type: integer
                  default: 0
                  description: "Higher = more important (0-100)"
                image:
                  type: string
                command:
                  type: array
                  items:
                    type: string
                checkpointDir:
                  type: string
                  description: "Where to save checkpoint on preemption"
            status:
              type: object
              properties:
                phase:
                  type: string
                  enum: [Pending, Running, Preempted, Completed, Failed]
                allocatedNodes:
                  type: array
                  items:
                    type: string
  scope: Namespaced
  names:
    plural: gpujobs
    singular: gpujob
    kind: GpuJob
```

### 调度器核心逻辑

```python
# scheduler/controller.py

import asyncio
import logging
from typing import Optional
from kubernetes import client, config, watch
from kubernetes.client.models import V1Node, V1Pod

logger = logging.getLogger(__name__)

class GpuJobController:
    """GPU Job 调度器 Controller"""
    
    def __init__(self):
        config.load_incluster_config()  # 在 K8s 内部运行
        self.v1 = client.CoreV1Api()
        self.custom = client.CustomObjectsApi()
        self.batch = client.BatchV1Api()
        
        self.GROUP = "scheduling.example.com"
        self.VERSION = "v1alpha1"
        self.PLURAL = "gpujobs"
    
    async def get_available_gpus(self) -> dict[str, int]:
        """获取每个节点的可用 GPU 数量"""
        nodes = self.v1.list_node(
            label_selector="accelerator=nvidia-gpu"
        ).items
        
        available = {}
        for node in nodes:
            # 总 GPU 数
            total_gpus = int(
                node.status.allocatable.get("nvidia.com/gpu", 0)
            )
            
            # 已分配 GPU 数（统计运行中的 pod）
            pods = self.v1.list_pod_for_all_namespaces(
                field_selector=f"spec.nodeName={node.metadata.name},status.phase=Running"
            ).items
            
            allocated = sum(
                int(c.resources.requests.get("nvidia.com/gpu", 0))
                for pod in pods
                for c in pod.spec.containers
                if c.resources.requests
            )
            
            available[node.metadata.name] = total_gpus - allocated
        
        return available
    
    async def try_schedule_job(self, job: dict) -> bool:
        """尝试调度一个 Job（Gang Scheduling）"""
        required_gpus = job["spec"]["gpuCount"]
        
        available = await self.get_available_gpus()
        total_available = sum(available.values())
        
        if total_available < required_gpus:
            logger.info(
                f"Job {job['metadata']['name']} needs {required_gpus} GPUs, "
                f"only {total_available} available"
            )
            return False
        
        # 选择节点（贪心：优先填满单节点，减少跨节点通信）
        allocated_nodes = []
        remaining = required_gpus
        
        for node, avail in sorted(available.items(), key=lambda x: -x[1]):
            if remaining <= 0:
                break
            gpus_on_node = min(avail, remaining)
            allocated_nodes.extend([node] * gpus_on_node)
            remaining -= gpus_on_node
        
        # 创建 Worker Pods
        await self.create_worker_pods(job, allocated_nodes)
        
        # 更新 Job 状态
        await self.update_job_status(
            job,
            phase="Running",
            allocated_nodes=list(set(allocated_nodes)),
        )
        
        return True
    
    async def create_worker_pods(self, job: dict, node_assignments: list[str]):
        """为 Job 创建 Worker Pods"""
        job_name = job["metadata"]["name"]
        namespace = job["metadata"]["namespace"]
        
        # 按节点分组
        from collections import Counter
        node_gpu_counts = Counter(node_assignments)
        
        for worker_id, (node, gpu_count) in enumerate(node_gpu_counts.items()):
            pod = {
                "apiVersion": "v1",
                "kind": "Pod",
                "metadata": {
                    "name": f"{job_name}-worker-{worker_id}",
                    "namespace": namespace,
                    "labels": {
                        "gpujob": job_name,
                        "worker-id": str(worker_id),
                    },
                    "ownerReferences": [{
                        "apiVersion": f"{self.GROUP}/{self.VERSION}",
                        "kind": "GpuJob",
                        "name": job_name,
                        "uid": job["metadata"]["uid"],
                    }],
                },
                "spec": {
                    "nodeName": node,  # 固定节点
                    "restartPolicy": "Never",
                    "containers": [{
                        "name": "worker",
                        "image": job["spec"]["image"],
                        "command": job["spec"]["command"],
                        "env": [
                            {"name": "WORLD_SIZE", "value": str(len(node_assignments))},
                            {"name": "RANK", "value": str(worker_id)},
                            {"name": "MASTER_ADDR", "value": f"{job_name}-worker-0"},
                        ],
                        "resources": {
                            "limits": {"nvidia.com/gpu": str(gpu_count)},
                            "requests": {"nvidia.com/gpu": str(gpu_count)},
                        },
                    }],
                },
            }
            
            self.v1.create_namespaced_pod(namespace=namespace, body=pod)
    
    async def preempt_lower_priority_jobs(self, needed_gpus: int, priority: int):
        """抢占低优先级 Job"""
        running_jobs = self.custom.list_cluster_custom_object(
            group=self.GROUP,
            version=self.VERSION,
            plural=self.PLURAL,
        )
        
        # 找到可以被抢占的 Job（优先级更低）
        preemptible = [
            j for j in running_jobs["items"]
            if j.get("status", {}).get("phase") == "Running"
            and j["spec"].get("priority", 0) < priority
        ]
        
        # 按优先级升序排（先抢最低优先级的）
        preemptible.sort(key=lambda j: j["spec"].get("priority", 0))
        
        freed_gpus = 0
        for job in preemptible:
            if freed_gpus >= needed_gpus:
                break
            
            # 发送 SIGTERM 给 worker pods（让它们保存 checkpoint）
            await self.graceful_preempt(job)
            freed_gpus += job["spec"]["gpuCount"]
    
    async def graceful_preempt(self, job: dict):
        """优雅抢占：发信号 → 等待 checkpoint → 删除 pods"""
        job_name = job["metadata"]["name"]
        namespace = job["metadata"]["namespace"]
        
        logger.info(f"Preempting job: {job_name}")
        
        # 更新状态为 Preempted
        await self.update_job_status(job, phase="Preempted")
        
        # 给 worker pods 发 SIGTERM（让训练脚本保存 checkpoint）
        pods = self.v1.list_namespaced_pod(
            namespace=namespace,
            label_selector=f"gpujob={job_name}",
        ).items
        
        for pod in pods:
            try:
                self.v1.delete_namespaced_pod(
                    name=pod.metadata.name,
                    namespace=namespace,
                    grace_period_seconds=120,  # 给 2 分钟保存 checkpoint
                )
            except Exception as e:
                logger.error(f"Error deleting pod {pod.metadata.name}: {e}")
    
    async def update_job_status(self, job: dict, phase: str, **kwargs):
        """更新 Job 状态"""
        patch = {"status": {"phase": phase, **kwargs}}
        self.custom.patch_namespaced_custom_object_status(
            group=self.GROUP,
            version=self.VERSION,
            namespace=job["metadata"]["namespace"],
            plural=self.PLURAL,
            name=job["metadata"]["name"],
            body=patch,
        )
    
    async def reconcile(self):
        """调度主循环"""
        while True:
            try:
                # 获取所有 Pending 状态的 Job，按优先级排序
                all_jobs = self.custom.list_cluster_custom_object(
                    group=self.GROUP,
                    version=self.VERSION,
                    plural=self.PLURAL,
                )
                
                pending = [
                    j for j in all_jobs["items"]
                    if j.get("status", {}).get("phase", "Pending") == "Pending"
                ]
                pending.sort(key=lambda j: j["spec"].get("priority", 0), reverse=True)
                
                for job in pending:
                    success = await self.try_schedule_job(job)
                    if not success:
                        # 尝试抢占低优先级 Job
                        priority = job["spec"].get("priority", 0)
                        if priority > 0:
                            await self.preempt_lower_priority_jobs(
                                needed_gpus=job["spec"]["gpuCount"],
                                priority=priority,
                            )
            
            except Exception as e:
                logger.error(f"Reconcile error: {e}")
            
            await asyncio.sleep(5)  # 每 5 秒调度一次
```

---

## 项目5：端到端 MLOps 平台 MVP 🔴 {#项目5}

### 架构概览

```
Git Push
    │
    ▼
GitHub Actions (CI/CD)
    │  代码检查 + 配置验证
    ▼
Argo Workflows (流水线编排)
    ├── Step 1: 数据准备（DVC checkout + datatrove filter）
    ├── Step 2: 分布式训练（PyTorchJob）
    ├── Step 3: 自动评测（lm-eval-harness）
    └── Step 4: 条件部署（eval pass → KServe）
    
所有实验指标 ──► MLflow Tracking Server
所有模型版本 ──► MLflow Model Registry
部署状态    ──► KServe InferenceService
集群监控    ──► Prometheus + Grafana
```

### GitHub Actions 触发 Argo Workflow

```yaml
# .github/workflows/ml-pipeline.yml
name: ML Training Pipeline

on:
  push:
    branches: [main]
    paths: ['configs/**', 'data/version.txt', 'src/**']
  workflow_dispatch:
    inputs:
      force_retrain:
        type: boolean
        default: false

jobs:
  trigger-pipeline:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Install Argo CLI
        run: |
          curl -sLO https://github.com/argoproj/argo-workflows/releases/latest/download/argo-linux-amd64.gz
          gunzip argo-linux-amd64.gz && chmod +x argo-linux-amd64
          sudo mv argo-linux-amd64 /usr/local/bin/argo

      - name: Submit Workflow
        env:
          ARGO_SERVER: ${{ secrets.ARGO_SERVER }}
          ARGO_TOKEN: ${{ secrets.ARGO_TOKEN }}
        run: |
          DATASET_VERSION=$(cat data/version.txt)
          GIT_SHA=$(git rev-parse --short HEAD)
          
          argo submit --server $ARGO_SERVER \
            --auth-mode token \
            --token $ARGO_TOKEN \
            argo/training-pipeline.yaml \
            -p git-sha="$GIT_SHA" \
            -p dataset-version="$DATASET_VERSION" \
            -p experiment-name="training-$GIT_SHA" \
            --wait \
            --log
          
          # 获取 workflow 状态
          STATUS=$(argo get @latest --server $ARGO_SERVER --auth-mode token --token $ARGO_TOKEN --output json | jq -r '.status.phase')
          echo "Pipeline status: $STATUS"
          
          if [ "$STATUS" != "Succeeded" ]; then
            echo "Pipeline failed!"
            exit 1
          fi
```

### Argo Workflow 定义

```yaml
# argo/training-pipeline.yaml
apiVersion: argoproj.io/v1alpha1
kind: WorkflowTemplate
metadata:
  name: llm-training-pipeline
  namespace: argo
spec:
  entrypoint: pipeline
  arguments:
    parameters:
      - name: git-sha
      - name: dataset-version
      - name: experiment-name
      - name: model-name
        value: "meta-llama/Meta-Llama-3-8B"

  templates:
    - name: pipeline
      dag:
        tasks:
          - name: prepare-data
            template: data-preparation
            arguments:
              parameters:
                - name: dataset-version
                  value: "{{workflow.parameters.dataset-version}}"

          - name: train
            template: distributed-training
            dependencies: [prepare-data]
            arguments:
              parameters:
                - name: experiment-name
                  value: "{{workflow.parameters.experiment-name}}"
                - name: data-path
                  value: "{{tasks.prepare-data.outputs.parameters.data-path}}"

          - name: evaluate
            template: model-evaluation
            dependencies: [train]
            arguments:
              parameters:
                - name: model-path
                  value: "{{tasks.train.outputs.parameters.model-path}}"

          - name: register
            template: model-registration
            dependencies: [evaluate]
            arguments:
              parameters:
                - name: model-path
                  value: "{{tasks.train.outputs.parameters.model-path}}"
                - name: eval-passed
                  value: "{{tasks.evaluate.outputs.parameters.passed}}"

          - name: deploy
            template: model-deployment
            dependencies: [register]
            when: "{{tasks.evaluate.outputs.parameters.passed}} == true"
            arguments:
              parameters:
                - name: model-version
                  value: "{{tasks.register.outputs.parameters.model-version}}"

    - name: data-preparation
      inputs:
        parameters:
          - name: dataset-version
      container:
        image: myrepo/data-prep:latest
        command: [bash, -c]
        args:
          - |
            # DVC checkout 对应数据版本
            dvc checkout data/v{{inputs.parameters.dataset-version}}
            
            # 运行数据处理
            python pipeline/filter.py \
              --input data/raw/ \
              --output /data/processed/ \
              --workers 32
            
            echo "/data/processed" > /tmp/data-path.txt
        resources:
          requests:
            memory: "32Gi"
            cpu: "32"
        volumeMounts:
          - name: data-volume
            mountPath: /data
      outputs:
        parameters:
          - name: data-path
            valueFrom:
              path: /tmp/data-path.txt

    - name: distributed-training
      inputs:
        parameters:
          - name: experiment-name
          - name: data-path
      resource:
        action: create
        successCondition: status.conditions.1.type == Complete
        failureCondition: status.conditions.1.type == Failed
        manifest: |
          apiVersion: kubeflow.org/v1
          kind: PyTorchJob
          metadata:
            name: train-{{workflow.name}}
            namespace: kubeflow
          spec:
            pytorchReplicaSpecs:
              Master:
                replicas: 1
                template:
                  spec:
                    containers:
                      - name: pytorch
                        image: myrepo/trainer:latest
                        command:
                          - deepspeed
                          - --num_gpus=8
                          - train.py
                          - --experiment={{inputs.parameters.experiment-name}}
                          - --data-path={{inputs.parameters.data-path}}
                          - --output-dir=/checkpoints/{{workflow.name}}
                        resources:
                          limits:
                            nvidia.com/gpu: "8"
              Worker:
                replicas: 3
                template:
                  spec:
                    containers:
                      - name: pytorch
                        image: myrepo/trainer:latest
                        resources:
                          limits:
                            nvidia.com/gpu: "8"
      outputs:
        parameters:
          - name: model-path
            valueFrom:
              jqFilter: '"/checkpoints/{{workflow.name}}/best"'

    - name: model-evaluation
      inputs:
        parameters:
          - name: model-path
      container:
        image: myrepo/evaluator:latest
        command: [python, eval/run_benchmarks.py]
        args:
          - "--model={{inputs.parameters.model-path}}"
          - "--benchmarks=mmlu,hellaswag,arc_challenge"
          - "--min-mmlu=0.70"
          - "--output=/tmp/eval_results.json"
        resources:
          limits:
            nvidia.com/gpu: "1"
      outputs:
        parameters:
          - name: passed
            valueFrom:
              path: /tmp/eval_passed.txt

    - name: model-registration
      inputs:
        parameters:
          - name: model-path
          - name: eval-passed
      container:
        image: myrepo/mlflow-client:latest
        command: [python, scripts/register_model.py]
        args:
          - "--model-path={{inputs.parameters.model-path}}"
          - "--eval-passed={{inputs.parameters.eval-passed}}"
          - "--mlflow-uri=http://mlflow-server:5000"
        env:
          - name: MLFLOW_TRACKING_URI
            value: "http://mlflow-server:5000"
      outputs:
        parameters:
          - name: model-version
            valueFrom:
              path: /tmp/model_version.txt

    - name: model-deployment
      inputs:
        parameters:
          - name: model-version
      resource:
        action: apply
        manifest: |
          apiVersion: serving.kserve.io/v1beta1
          kind: InferenceService
          metadata:
            name: llm-production
            namespace: default
            annotations:
              serving.kserve.io/enable-prometheus-scraping: "true"
          spec:
            predictor:
              minReplicas: 2
              maxReplicas: 8
              model:
                modelFormat:
                  name: pytorch
                runtime: vllm-runtime
                storageUri: "s3://models/version-{{inputs.parameters.model-version}}/"
```

### 部署整个平台

```bash
# 1. 安装基础设施
# Argo Workflows
kubectl create namespace argo
kubectl apply -n argo -f https://github.com/argoproj/argo-workflows/releases/latest/download/install.yaml

# MLflow
helm repo add community-charts https://community-charts.github.io/helm-charts
helm install mlflow community-charts/mlflow \
  --set backendStore.postgres.enabled=true \
  --set artifactRoot.s3.enabled=true \
  --set artifactRoot.s3.bucket=my-mlflow-bucket

# KServe
kubectl apply -f https://github.com/kserve/kserve/releases/latest/download/kserve.yaml

# 2. 部署 Argo Workflow Template
kubectl apply -f argo/training-pipeline.yaml

# 3. 配置 GitHub Secrets
# ARGO_SERVER, ARGO_TOKEN, AWS credentials 等

# 4. 手动触发第一次运行
argo submit argo/training-pipeline.yaml \
  -p git-sha=v1.0.0 \
  -p dataset-version=1 \
  -p experiment-name=first-run \
  --watch

# 5. 查看 MLflow UI
kubectl port-forward svc/mlflow 5000:5000
open http://localhost:5000

# 6. 查看 KServe 部署状态
kubectl get inferenceservice llm-production
```

---

## 扩展方向汇总

| 项目 | 近期扩展 | 远期扩展 |
|------|---------|---------|
| **SFT 训练** | 加 DPO/RLHF | 多模态支持 |
| **推理服务** | 模型量化（AWQ/GPTQ） | 投机解码 |
| **数据管道** | 多语言支持 | 数据质量自动评分 |
| **调度器** | NUMA-aware 调度 | 弹性训练 |
| **MLOps** | A/B 测试框架 | 在线评测（shadow mode） |
