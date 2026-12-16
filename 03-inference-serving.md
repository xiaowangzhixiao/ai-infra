# 推理服务架构

> 从 vLLM 原理到生产级部署，从单机到多机集群

---

## 🗺️ 推理服务技术栈全景

```
用户请求
    ↓
API Gateway（限流、鉴权、路由）
    ↓
Load Balancer（Nginx / Envoy）
    ↓
Inference Server（vLLM / TensorRT-LLM / Triton）
    ├── Request Scheduler（连续 batching）
    ├── KV Cache Manager（PagedAttention）
    └── Model Executor（GPU 计算）
```

---

## 一、vLLM 架构深度解析

### vLLM 是什么 🟢

vLLM 是目前最主流的开源 LLM 推理框架，核心创新是 **PagedAttention**，解决了 KV cache 内存碎片化问题，大幅提升 GPU 利用率和吞吐量。

- GitHub：https://github.com/vllm-project/vllm
- 文档：https://docs.vllm.ai/
- 特性：兼容 OpenAI API、支持 30+ 模型架构、支持量化

### KV Cache 问题与 PagedAttention 🟡

**问题：传统 KV Cache 的内存浪费**

```
传统方案（静态分配）：
  请求来时，按最大序列长度预分配 KV cache
  
  序列1（实际长 100 token，分配 2048 slots）
  └── 浪费 1948 slots（约 95%!）
  
  内存碎片 + 无法共享前缀 = GPU 利用率低
```

**PagedAttention 解决方案**：

```
类比操作系统虚拟内存管理：

物理 KV 内存块（Block）：固定大小（默认 16 tokens/block）
虚拟块表（Block Table）：记录每个序列的逻辑块→物理块映射

序列1: [块0] → [块5]  (物理位置不连续，但逻辑上连续)
序列2: [块1] → [块3] → [块7]
共享前缀: [块0] 同时被多个序列共享（Copy-on-Write）

优势：
  - 接近零内存碎片（浪费 < 4%）
  - 支持前缀 KV cache 共享
  - 动态分配，支持可变长序列
  - GPU 利用率提升 2-24x
```

### Continuous Batching（连续批处理）🟡

```
传统 Static Batching：
  等批次中所有请求都完成 → 一起处理下一批
  问题：一个慢请求拖累整个批次

Continuous Batching（Iteration-level batching）：
  每个 iteration 后，检查哪些请求完成了
  完成的请求立即从批次中移除，新请求立即加入
  
  时间 → → → →
  Req1: [t][t][t][t][t]<EOS>
  Req2:    [t][t][t][t][t][t][t]<EOS>
  Req3:             [t][t]<EOS>
  Req4:                   [t][t][t][t]<EOS>
  
  始终保持 GPU 满负荷运行 → 吞吐量大幅提升
```

### vLLM 调度器架构 🔴

```
Scheduler 核心逻辑：
  1. 维护三个请求队列：
     - waiting: 等待 prefill 的新请求
     - running: 正在生成 token 的请求
     - swapped: 被换出到 CPU 的请求（内存不足时）
     
  2. 每个 iteration：
     a. 从 waiting 队列选择可 prefill 的请求
     b. 为 running 队列的请求分配 KV cache blocks
     c. 如果 GPU 内存不足，将部分请求 swap 到 CPU
     d. 执行一个 forward pass
     e. 处理完成的请求，释放 KV cache
```

---

## 二、vLLM 部署实践

### 单机部署 🟢

```bash
# 安装
pip install vllm

# 最简单的启动方式（OpenAI 兼容 API）
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --host 0.0.0.0 \
    --port 8000

# 测试
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "messages": [{"role": "user", "content": "Hello!"}]
    }'
```

**常用配置参数详解**：
```bash
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --host 0.0.0.0 \
    --port 8000 \
    
    # 并行配置
    --tensor-parallel-size 4 \      # 张量并行（单机多卡）
    --pipeline-parallel-size 2 \    # 流水线并行（多机）
    
    # 内存配置
    --gpu-memory-utilization 0.90 \ # GPU 显存使用比例（0.1 留给激活值）
    --max-model-len 32768 \         # 最大上下文长度
    --max-num-seqs 256 \            # 最大并发请求数
    
    # 量化
    --quantization awq \            # AWQ 量化
    --dtype bfloat16 \
    
    # 性能优化
    --enable-prefix-caching \       # 开启前缀 KV cache 共享
    --enable-chunked-prefill \      # 分块 prefill（降低 prefill 延迟）
    --max-num-batched-tokens 8192 \ # 每批次最大 token 数
    
    # 服务配置
    --served-model-name llama-70b \ # 对外暴露的模型名
    --api-key your-secret-key       # API 鉴权
```

### 多机部署（tensor parallel across nodes）🔴

```bash
# 方式1：Ray 集群（推荐）
# 先启动 Ray
# 节点1（head）
ray start --head --port=6379

# 节点2（worker）
ray start --address='<head-node-ip>:6379'

# 启动 vLLM（自动利用 Ray 集群）
vllm serve meta-llama/Llama-3.1-405B-Instruct \
    --tensor-parallel-size 16 \   # 2 台机器，每台 8 GPU
    --distributed-executor-backend ray

# 方式2：LMI（SageMaker 风格）
# 或使用 vLLM 的 multinode launcher
vllm serve meta-llama/Llama-3.1-405B-Instruct \
    --tensor-parallel-size 16 \
    --pipeline-parallel-size 1
```

### Docker 部署 🟢

```dockerfile
# Dockerfile
FROM vllm/vllm-openai:latest

ENV MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
ENV TENSOR_PARALLEL_SIZE=1
ENV GPU_MEMORY_UTILIZATION=0.90

EXPOSE 8000

CMD vllm serve $MODEL_NAME \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size $TENSOR_PARALLEL_SIZE \
    --gpu-memory-utilization $GPU_MEMORY_UTILIZATION
```

```bash
# 运行 Docker 容器
docker run --gpus all \
    -p 8000:8000 \
    -v /models:/models \
    -e MODEL_NAME=/models/llama-3.1-8b \
    -e TENSOR_PARALLEL_SIZE=1 \
    my-vllm-server
```

### Kubernetes 部署 🟡

```yaml
# vllm-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-llama-70b
spec:
  replicas: 2  # 2 个推理实例
  selector:
    matchLabels:
      app: vllm-server
  template:
    metadata:
      labels:
        app: vllm-server
    spec:
      containers:
      - name: vllm
        image: vllm/vllm-openai:v0.6.0
        command:
          - vllm
          - serve
          - meta-llama/Llama-3.1-70B-Instruct
          - --tensor-parallel-size=4
          - --gpu-memory-utilization=0.90
          - --max-model-len=32768
          - --host=0.0.0.0
          - --port=8000
        resources:
          limits:
            nvidia.com/gpu: 4
          requests:
            nvidia.com/gpu: 4
            memory: "160Gi"
            cpu: "16"
        ports:
        - containerPort: 8000
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 120
          periodSeconds: 10
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 180
          periodSeconds: 30
        volumeMounts:
        - name: model-storage
          mountPath: /models
        env:
        - name: HF_HOME
          value: /models
      volumes:
      - name: model-storage
        persistentVolumeClaim:
          claimName: model-pvc
      nodeSelector:
        nvidia.com/gpu.product: "NVIDIA-H100-80GB"
---
apiVersion: v1
kind: Service
metadata:
  name: vllm-service
spec:
  selector:
    app: vllm-server
  ports:
  - port: 80
    targetPort: 8000
  type: LoadBalancer
```

---

## 三、TensorRT-LLM

### TensorRT-LLM 与 vLLM 对比 🟡

| 维度 | vLLM | TensorRT-LLM |
|------|------|--------------|
| **开发商** | UC Berkeley / 社区 | NVIDIA |
| **优化方式** | Python 为主，动态图 | 静态编译，CUDA 深度优化 |
| **模型支持** | 广泛（30+ 架构） | NVIDIA 生态，需要 engine 构建 |
| **上手难度** | 🟢 简单 | 🔴 复杂 |
| **峰值性能** | 🟡 较好 | 🔴 最高（H100 上） |
| **灵活性** | 高 | 低（编译后固定） |
| **适用场景** | 通用生产部署 | NVIDIA 专有环境，极致性能 |

### TensorRT-LLM 构建流程 🔴

```bash
# 1. 安装
pip install tensorrt-llm

# 2. 将 HuggingFace 权重转换为 TensorRT-LLM 格式
python3 examples/llama/convert_checkpoint.py \
    --model_dir ./llama-3.1-70b \
    --output_dir ./trt-llm-weights/llama-70b \
    --dtype bfloat16 \
    --tp_size 4 \
    --pp_size 1

# 3. 构建 TensorRT Engine（耗时较长，30分钟-数小时）
trtllm-build \
    --checkpoint_dir ./trt-llm-weights/llama-70b \
    --output_dir ./trt-llm-engines/llama-70b \
    --gemm_plugin bfloat16 \
    --max_batch_size 32 \
    --max_input_len 4096 \
    --max_output_len 2048 \
    --tp_size 4 \
    --workers 4

# 4. 运行推理
python3 run.py \
    --engine_dir ./trt-llm-engines/llama-70b \
    --tokenizer_dir ./llama-3.1-70b \
    --max_output_len 200 \
    --input_text "What is the capital of France?"
```

---

## 四、推理优化技术

### 量化 🟡

```bash
# AWQ 量化（推荐，精度损失小）
pip install autoawq

python -c "
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

model = AutoAWQForCausalLM.from_pretrained('meta-llama/Llama-3.1-8B-Instruct')
tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B-Instruct')

quant_config = {
    'zero_point': True,
    'q_group_size': 128,
    'w_bit': 4,        # 4-bit 权重量化
    'version': 'GEMM'
}
model.quantize(tokenizer, quant_config=quant_config)
model.save_quantized('llama-3.1-8b-awq-4bit')
"

# 加载量化模型（vLLM 直接支持）
vllm serve llama-3.1-8b-awq-4bit --quantization awq

# GPTQ 量化
pip install auto-gptq
# 或直接使用 HuggingFace 上的已量化模型
vllm serve TheBloke/Llama-2-70B-GPTQ --quantization gptq

# FP8 量化（需要 H100）
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --quantization fp8 \
    --dtype bfloat16
```

**各量化方案显存占用**（以 70B 模型为例）：
```
BF16 原始：  70B × 2 bytes = 140 GB（需要 2x A100 80G）
INT8：       70B × 1 byte  = 70 GB（需要 1x A100 80G）
AWQ 4-bit：  70B × 0.5 bytes = 35 GB（1x A100 80G 有余）
GPTQ 4-bit： 约同 AWQ，精度略有差异
FP8：        70B × 1 byte  = 70 GB，H100 原生支持
```

### Speculative Decoding（推测解码）🔴

```bash
# 使用小模型加速大模型推理（draft model + target model）
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --speculative-model meta-llama/Llama-3.2-1B-Instruct \
    --num-speculative-tokens 5 \  # 每次 draft 5 个 token
    --speculative-draft-tensor-parallel-size 1

# 原理：
# 1. 小模型（1B）快速生成 k 个候选 token
# 2. 大模型（70B）一次 forward 验证这 k 个 token
# 3. 如果小模型预测正确，接受全部；否则回滚
# 效果：相同质量下，吞吐量提升 2-3x（对长生成任务）
```

### KV Cache 高级优化 🔴

```bash
# 前缀 KV Cache 共享（对相同系统 prompt 的请求）
vllm serve ... --enable-prefix-caching

# 分块 prefill（控制 prefill 阶段对 decode 的影响）
vllm serve ... \
    --enable-chunked-prefill \
    --max-num-batched-tokens 512  # 每步最多 512 tokens 做 prefill

# Disaggregated prefill（P/D 分离，高级）
# Prefill 节点专门处理长上下文
# Decode 节点专门做 token 生成
```

---

## 五、服务化架构设计

### 生产级推理服务架构 🔴

```
                    ┌─────────────────┐
                    │   API Gateway    │
                    │ (限流/鉴权/路由) │
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              ↓              ↓              ↓
     ┌────────────┐ ┌────────────┐ ┌────────────┐
     │ vLLM       │ │ vLLM       │ │ vLLM       │
     │ Instance 1 │ │ Instance 2 │ │ Instance N │
     │ (4x A100)  │ │ (4x A100)  │ │ (4x A100)  │
     └────────────┘ └────────────┘ └────────────┘
              ↑              ↑              ↑
              └──────────────┼──────────────┘
                             │
                    ┌────────────────┐
                    │ Load Balancer  │
                    │ (Nginx/Envoy)  │
                    └────────────────┘
```

**Nginx 负载均衡配置**：
```nginx
# nginx.conf
upstream vllm_backend {
    least_conn;  # 最小连接数算法（适合长连接推理）
    server vllm-1:8000 weight=1;
    server vllm-2:8000 weight=1;
    server vllm-3:8000 weight=1;
    keepalive 32;
}

server {
    listen 80;
    
    location /v1/ {
        proxy_pass http://vllm_backend;
        proxy_read_timeout 300s;    # LLM 推理可能较慢
        proxy_send_timeout 300s;
        proxy_buffering off;         # 流式输出不缓冲
        
        # 健康检查
        proxy_next_upstream error timeout http_500 http_502 http_503;
    }
}
```

### 多租户设计 🔴

```python
# 基于优先级的请求队列
from vllm import AsyncLLMEngine, SamplingParams
from asyncio import PriorityQueue

class MultiTenantRouter:
    def __init__(self):
        self.queues = {
            "premium": PriorityQueue(),   # 优先处理
            "standard": PriorityQueue(),
            "free": PriorityQueue(),
        }
        self.rate_limits = {
            "premium": 100,  # 100 RPM
            "standard": 20,
            "free": 5,
        }
    
    async def route_request(self, request, tier: str):
        # 速率限制检查
        if not await self.check_rate_limit(request.api_key, tier):
            raise HTTPException(429, "Rate limit exceeded")
        
        # 加入对应优先级队列
        priority = {"premium": 0, "standard": 5, "free": 10}[tier]
        await self.queues[tier].put((priority, request))
```

### SLA 保障与 P99 延迟优化 🔴

```python
# 关键指标定义
METRICS = {
    "TTFT": "Time to First Token（首 token 延迟，影响用户感知）",
    "TPOT": "Time Per Output Token（每个输出 token 的延迟）",
    "E2E": "End-to-End Latency（总延迟）",
    "TPS": "Tokens Per Second（吞吐量）",
}

# SLA 目标（参考值）
SLA_TARGETS = {
    "TTFT_P99": 2000,   # ms，P99 首 token 延迟 < 2s
    "TPOT_P99": 50,     # ms，P99 每 token 延迟 < 50ms
    "Availability": 0.999,  # 99.9% 可用性
}

# 关键调优参数
# 1. max-num-seqs：并发数越高，单请求延迟越高（Batch size 权衡）
# 2. max-num-batched-tokens：批次越大，吞吐越高，延迟越高
# 3. 量化：牺牲少量精度，换取更高并发能力
# 4. Chunked prefill：避免长 prefill 阻塞 decode 请求
```

---

## 六、Triton Inference Server

### 适用场景 🟡

Triton 是 NVIDIA 出品的通用推理服务框架，适合：
- 同时部署多种模型（CV + NLP + 推荐）
- 需要精细控制 pipeline 的场景
- 已有 TensorRT Engine 需要服务化

```bash
# 安装
docker pull nvcr.io/nvidia/tritonserver:24.01-py3

# 模型仓库结构
model_repository/
├── llama-70b/
│   ├── config.pbtxt
│   └── 1/
│       └── model.plan  # TensorRT engine

# 启动 Triton
docker run --gpus all \
    -p 8000:8000 -p 8001:8001 -p 8002:8002 \
    -v /model_repository:/models \
    nvcr.io/nvidia/tritonserver:24.01-py3 \
    tritonserver --model-repository=/models

# config.pbtxt 示例
name: "llama-70b"
platform: "tensorrtllm"
max_batch_size: 128
dynamic_batching {
    preferred_batch_size: [32, 64]
    max_queue_delay_microseconds: 100
}
```

---

## 🔗 官方资源

- vLLM 文档：https://docs.vllm.ai/
- vLLM GitHub：https://github.com/vllm-project/vllm
- TensorRT-LLM GitHub：https://github.com/NVIDIA/TensorRT-LLM
- Triton Inference Server：https://github.com/triton-inference-server/server
- SGLang（新兴替代品）：https://github.com/sgl-project/sglang
