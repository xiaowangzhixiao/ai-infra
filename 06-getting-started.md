# AI Infra 入门路径（工程师视角）

> 从零开始，系统成为 AI Infra 工程师的实战路线图

---

## 🎯 你能学到什么

阅读完本文并完成各阶段任务，你将能够：

- 独立部署和优化 LLM 推理服务
- 用多卡/多机分布式方案训练 7B-70B 级别模型
- 搭建端到端的训练-评测-部署流水线
- 处理工程中的常见坑（OOM、NCCL 报错、显存泄漏等）

---

## 📋 前置技能清单

开始学习前，请确认已掌握以下技能（大约需要 1-2 年后端/Python 工程经验）：

### Python 基础
- [x] Python 类型注解（`typing`、`dataclass`、`Protocol`）
- [x] 异步编程基础（`asyncio`、`await`、`aiohttp`）
- [x] 多进程/多线程（`multiprocessing`、`concurrent.futures`）
- [x] 包管理（`pip`、`conda`、`uv`、`pyproject.toml`）
- [x] 调试工具（`pdb`、`py-spy`、`memory_profiler`）

### Linux & 系统
- [x] Terminal 基础（`tmux`/`screen`、bash 脚本）
- [x] 进程管理（`htop`、`ps`、`nohup`、`systemd`）
- [x] 文件系统（`df`、`du`、软链接、`/proc` 文件系统）
- [x] 网络基础（`ssh`、端口转发、`netstat`、`iperf`）
- [x] GPU 工具：`nvidia-smi`、`nvtop`
- [x] 性能工具：`perf`、`strace`（了解即可）

### 容器 & 编排
- [x] Docker 基础（镜像构建、网络、卷挂载）
- [x] Kubernetes 基础（Pod、Deployment、Service、PVC）
- [x] `kubectl` 常用命令

### 版本控制
- [x] Git 熟练（分支、rebase、cherry-pick、bisect）
- [x] GitHub/GitLab Pull Request 工作流

### 深度学习基础
- [x] 会写一个完整的 PyTorch 训练 loop（不需要推导公式）
- [x] 理解 loss、optimizer、scheduler 的作用
- [x] 能看懂 transformer 结构图（不需要推导 attention）
- [x] HuggingFace `transformers` 基本使用

### CUDA/GPU 基础
- [x] 理解 GPU 内存层级（DRAM/SRAM/寄存器）
- [x] 知道 `CUDA_VISIBLE_DEVICES` 环境变量
- [x] 理解 batch size、sequence length 与显存的关系
- [x] 了解 FP16/BF16 的基本概念（不需要写 CUDA 代码）

> **缺什么补什么**：如果上面 80% 已经会了，就可以开始了。剩余的在实践中会自然学会。

---

## 🟢 第一阶段：打基础（1-2 个月）

**目标**：在单机单卡/多卡上跑通训练和推理，建立直觉

### 环境搭建

```bash
# 1. 检查 CUDA 环境
nvidia-smi  # 查看 GPU 信息、驱动版本
nvcc --version  # CUDA Toolkit 版本

# 如果没有 CUDA：
# Ubuntu 22.04 + CUDA 12.1
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.0-1_all.deb
sudo dpkg -i cuda-keyring_1.0-1_all.deb
sudo apt-get update && sudo apt-get -y install cuda-12-1

# 2. 配置 conda 环境
conda create -n aiinfra python=3.11
conda activate aiinfra

# 3. 安装 PyTorch（选择对应 CUDA 版本）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 验证 CUDA 可用
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"

# 4. Docker GPU 环境（nvidia-container-toolkit）
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker

# 测试 GPU Docker
docker run --rm --gpus all nvcr.io/nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

### 跑通 HuggingFace 单机训练

```bash
pip install transformers datasets accelerate peft

# 快速 fine-tune 示例（完整可运行）
python - <<'EOF'
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer, DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
import torch

model_name = "facebook/opt-125m"  # 小模型，用于测试
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).cuda()

# LoRA 配置（快速测试用）
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8, lora_alpha=32, lora_dropout=0.1,
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# 数据
dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train[:1%]")
def tokenize_fn(examples):
    return tokenizer(examples["text"], truncation=True, max_length=512)
tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

# 训练
args = TrainingArguments(
    output_dir="./test-output",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    fp16=True,
    logging_steps=10,
    save_steps=100,
)
trainer = Trainer(
    model=model, args=args, train_dataset=tokenized,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)
trainer.train()
print("✅ 训练完成！")
EOF
```

### PyTorch DDP 基础

```bash
# 启动多卡 DDP 训练
torchrun --nproc_per_node=4 train.py  # 4 张 GPU

# 关键环境变量（了解即可）
echo $RANK          # 全局进程编号
echo $LOCAL_RANK    # 节点内进程编号（= GPU 编号）
echo $WORLD_SIZE    # 总进程数
```

### 部署第一个 vLLM 服务

```bash
pip install vllm

# 启动 OpenAI 兼容 API 服务
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3-8B \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --port 8000

# 测试
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Meta-Llama-3-8B",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 100
  }'
```

### 必备工具掌握

```bash
# nvidia-smi 常用命令
nvidia-smi                    # 快照
nvidia-smi dmon -s u          # 持续监控利用率
nvidia-smi --query-gpu=memory.used,memory.total --format=csv -l 1

# nvtop（交互式 GPU 监控，类似 htop）
sudo apt install nvtop
nvtop

# torch.profiler（找训练瓶颈）
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
) as prof:
    for i, batch in enumerate(dataloader):
        if i >= 10: break  # 只 profile 前10步
        train_step(batch)

# 输出到 TensorBoard
prof.export_chrome_trace("trace.json")
# 或
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
```

### 🎯 第一阶段推荐项目

**目标**：在单卡上 fine-tune LLaMA-3-8B，用 vLLM 部署

```bash
# 第一步：下载模型（需要 HuggingFace 账号 + 申请 LLaMA 访问权限）
huggingface-cli login
huggingface-cli download meta-llama/Meta-Llama-3-8B --local-dir ./models/llama3-8b

# 第二步：准备 SFT 数据（用公开数据集）
python - <<'EOF'
from datasets import load_dataset
dataset = load_dataset("openhermes")  # 或其他 SFT 数据集
dataset.save_to_disk("./data/sft/")
print(f"数据集大小：{len(dataset['train'])} 条")
EOF

# 第三步：用 axolotl 训练（比手写 Trainer 省事）
pip install axolotl

# 配置文件 config.yml
cat > config.yml << 'YAML'
base_model: ./models/llama3-8b
model_type: LlamaForCausalLM
tokenizer_type: AutoTokenizer
load_in_8bit: false
bf16: true
fp16: false
tf32: false
gradient_checkpointing: true
sequence_len: 4096
datasets:
  - path: openhermes
    type: sharegpt
dataset_prepared_path: last_run_prepared
val_set_size: 0.01
output_dir: ./outputs/llama3-8b-sft
gradient_accumulation_steps: 4
micro_batch_size: 2
num_epochs: 1
optimizer: adamw_bnb_8bit
lr_scheduler: cosine
learning_rate: 2e-5
saves_per_epoch: 3
logging_steps: 10
warmup_steps: 100
YAML

accelerate launch -m axolotl.cli.train config.yml

# 第四步：vLLM 部署微调后的模型
python -m vllm.entrypoints.openai.api_server \
    --model ./outputs/llama3-8b-sft \
    --port 8000
```

---

## 🟡 第二阶段：分布式入门（2-3 个月）

**目标**：掌握多卡分布式训练，搭建生产可用的推理服务

### PyTorch FSDP 多卡训练

```python
# train_fsdp.py
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy, MixedPrecision
from transformers import AutoModelForCausalLM

dist.init_process_group(backend="nccl")
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)

# 加载模型（先在 meta device，节省内存）
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Meta-Llama-3-8B",
    torch_dtype=torch.bfloat16,
)

# FSDP 包装
model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,  # ZeRO-3
    mixed_precision=MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.bfloat16,
    ),
    device_id=local_rank,
)
```

```bash
# 启动 4 卡训练
torchrun --nproc_per_node=4 train_fsdp.py
```

### DeepSpeed ZeRO-2/3 配置

```bash
pip install deepspeed

# ZeRO-2 配置（适合 7B-13B 模型，4卡以上）
cat > ds_zero2.json << 'JSON'
{
  "zero_optimization": {
    "stage": 2,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "sub_group_size": 1e9,
    "allgather_bucket_size": 2e8,
    "reduce_bucket_size": 2e8
  },
  "bf16": {"enabled": true},
  "gradient_clipping": 1.0,
  "train_micro_batch_size_per_gpu": 4,
  "gradient_accumulation_steps": 4,
  "steps_per_print": 100
}
JSON

# ZeRO-3 配置（适合 70B 模型，多机必用）
cat > ds_zero3.json << 'JSON'
{
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "sub_group_size": 1e9,
    "reduce_bucket_size": "auto",
    "stage3_prefetch_bucket_size": "auto",
    "stage3_param_persistence_threshold": "auto",
    "stage3_gather_16bit_weights_on_model_save": true
  },
  "bf16": {"enabled": true},
  "gradient_clipping": 1.0,
  "train_micro_batch_size_per_gpu": 2,
  "gradient_accumulation_steps": 8
}
JSON

# 启动（与 torchrun 类似）
deepspeed --num_gpus=4 train.py --deepspeed ds_zero3.json
```

### 接入 W&B 实验追踪

```bash
pip install wandb
wandb login
```

```python
# 在 TrainingArguments 中一行开启
training_args = TrainingArguments(
    output_dir="./output",
    report_to="wandb",         # 自动上报
    run_name="llama3-8b-v2",
)

# 或手动记录
import wandb
wandb.init(project="my-llm", name="experiment-1")
wandb.log({"train/loss": 1.23, "eval/perplexity": 45.6})
```

### vLLM 生产部署

```nginx
# /etc/nginx/conf.d/vllm.conf
upstream vllm_backends {
    least_conn;  # 最少连接数负载均衡
    server 127.0.0.1:8000 weight=1;
    server 127.0.0.1:8001 weight=1;
    server 127.0.0.1:8002 weight=1;
    keepalive 32;
}

server {
    listen 80;
    server_name api.llm.internal;

    location /v1/ {
        proxy_pass http://vllm_backends;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_set_header Host $host;
        proxy_read_timeout 300s;
        proxy_buffering off;  # 流式输出必须关闭缓冲
    }
}
```

```bash
# 启动多个 vLLM 实例
for port in 8000 8001 8002; do
    python -m vllm.entrypoints.openai.api_server \
        --model ./models/llama3-8b \
        --tensor-parallel-size 2 \
        --port $port &
done
```

### 🎯 第二阶段推荐项目

```bash
# 目标：4 卡 DeepSpeed 训练 + vLLM 多实例服务

# 1. 4 卡 DeepSpeed ZeRO-2 训练 LLaMA-3-8B
deepspeed --num_gpus=4 train.py \
    --model meta-llama/Meta-Llama-3-8B \
    --deepspeed ds_zero2.json \
    --output_dir ./outputs/v2

# 2. 3 实例 vLLM 服务 + Nginx 负载均衡
docker-compose up -d  # 见第七章 Docker Compose 配置

# 3. 压测
pip install locust
locust -f locustfile.py --headless -u 50 -r 5 --run-time 60s
```

---

## 🟡 第三阶段：完整工程（3-6 个月）

**目标**：搭建端到端的 LLM 训练平台

### 完整训练流水线

```bash
# 数据 → 训练 → 评测 → 部署 全流程

# 1. 数据处理（用 datatrove）
python pipeline/build_dataset.py --output ./data/v3/

# 2. 训练
deepspeed --num_gpus=8 train.py \
    --config configs/llama3_sft_v3.yaml \
    --deepspeed configs/ds_zero3.json \
    --output_dir ./checkpoints/v3

# 3. 自动评测（训练结束后自动触发）
python eval/run_benchmarks.py \
    --model ./checkpoints/v3/best/ \
    --benchmarks mmlu lm_eval_harness mt_bench \
    --output ./eval_results/v3.json

# 4. 发布（评测通过才部署）
python scripts/deploy.py \
    --eval_result ./eval_results/v3.json \
    --threshold '{"mmlu": 0.70, "mt_bench": 7.5}' \
    --deploy_env staging
```

### Ray Train 任务编排

```python
# 用 Ray Train 替代 torchrun，获得更好的容错和调度
from ray.train.torch import TorchTrainer
from ray.train import ScalingConfig

trainer = TorchTrainer(
    train_loop_per_worker=train_func,
    scaling_config=ScalingConfig(num_workers=8, use_gpu=True),
)
result = trainer.fit()
```

### Checkpoint 自动管理 + 断点续训

```python
# 自动检测并恢复最新 checkpoint
from transformers import TrainingArguments, Trainer
import os

def find_latest_checkpoint(output_dir: str) -> str | None:
    """找到最新的 checkpoint"""
    checkpoints = [
        d for d in os.listdir(output_dir)
        if d.startswith("checkpoint-") and os.path.isdir(os.path.join(output_dir, d))
    ]
    if not checkpoints:
        return None
    
    # 按 step 数排序
    latest = max(checkpoints, key=lambda x: int(x.split("-")[1]))
    return os.path.join(output_dir, latest)

output_dir = "./checkpoints/v3"
resume_from = find_latest_checkpoint(output_dir)

trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir=output_dir,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=5,
    ),
)

# 断点续训
trainer.train(resume_from_checkpoint=resume_from)
```

### MLflow 实验管理

```python
import mlflow

# 自动记录 HuggingFace 实验
mlflow.set_tracking_uri("http://mlflow-server:5000")
mlflow.set_experiment("llama3-training")

with mlflow.start_run():
    mlflow.log_params({"model": "llama3-8b", "lr": 2e-5})
    
    # 训练...
    
    mlflow.log_metrics({"mmlu": 0.72, "mt_bench": 7.8})
    mlflow.pytorch.log_model(model, "model")
    
    # 注册模型
    mlflow.register_model(f"runs:/{mlflow.active_run().info.run_id}/model", "llama3-sft")
```

### 🎯 第三阶段推荐项目

**目标**：端到端 LLM 训练平台 MVP

```
[GitHub Repo] ──push──► [CI/CD]
                             │
                    ┌────────▼────────┐
                    │  Argo Workflow  │
                    │  ┌───────────┐  │
                    │  │数据处理   │  │
                    │  └─────┬─────┘  │
                    │  ┌─────▼─────┐  │
                    │  │分布式训练 │  │
                    │  └─────┬─────┘  │
                    │  ┌─────▼─────┐  │
                    │  │自动评测   │  │
                    │  └─────┬─────┘  │
                    └────────┼────────┘
                             │ 通过评测
                    ┌────────▼────────┐
                    │  KServe 部署    │
                    └─────────────────┘

所有实验指标 → MLflow
所有训练日志 → Grafana
```

---

## ⚠️ 常见坑与避坑建议

### 显存相关

**坑1：OOM 在 validation 时才出现**
```bash
# 原因：eval batch size 和 train batch size 一样大
# 但 eval 时 attention cache 更多
# 解法：
training_args = TrainingArguments(
    per_device_eval_batch_size=1,  # eval batch 设小一些
    eval_accumulation_steps=16,
)
```

**坑2：gradient_checkpointing 开了但没效果**
```python
# 必须在 PEFT 包装之前开启
model.gradient_checkpointing_enable()
# ❌ 错误：先 get_peft_model 再开 gradient_checkpointing
# ✅ 正确：先开 gradient_checkpointing 再 get_peft_model
```

**坑3：BF16 训练损失为 NaN**
```python
# BF16 精度范围更小，容易溢出
# 解法 1：检查 learning rate 是否太大
# 解法 2：使用 gradient clipping
training_args = TrainingArguments(
    bf16=True,
    max_grad_norm=1.0,  # 梯度裁剪
)
# 解法 3：改用 FP16（更稳定，但需要 loss scaling）
```

### 分布式训练相关

**坑4：NCCL 报错 "Connection timeout"**
```bash
# 原因：多机训练时网络不通，或防火墙拦截
# 调试命令：
NCCL_DEBUG=INFO torchrun train.py 2>&1 | grep NCCL

# 解法：设置正确的网络接口
export NCCL_SOCKET_IFNAME=eth0  # 指定使用哪个网卡
export NCCL_IB_DISABLE=1        # 如果没有 InfiniBand，禁用 IB
```

**坑5：多机训练 rank 0 等待超时**
```bash
# 原因：各节点启动时间不一致
# 解法：增加超时时间
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600  # 默认 120 秒
# 或在代码中
dist.init_process_group(backend="nccl", timeout=timedelta(minutes=10))
```

**坑6：DeepSpeed ZeRO-3 保存 checkpoint 很慢**
```json
// 原因：ZeRO-3 需要 AllGather 所有参数才能保存
// 解法：只在少数步骤保存，或异步保存
{
    "zero_optimization": {
        "stage3_gather_16bit_weights_on_model_save": true
    }
}
// 或用 zero_to_fp32.py 脚本离线合并分片
deepspeed.utils.zero_to_fp32.convert_zero_checkpoint_to_fp32_state_dict(
    checkpoint_dir, output_file
)
```

### 数据加载相关

**坑7：DataLoader 成为训练瓶颈**
```bash
# 现象：GPU 利用率忽高忽低，nvidia-smi 看到大量 idle
# 诊断：
python -c "
import time
from torch.utils.data import DataLoader
start = time.time()
for i, batch in enumerate(dataloader):
    if i == 100: break
print(f'DataLoader 100 steps: {time.time()-start:.2f}s')
"

# 解法：增加 num_workers 和 prefetch_factor
dataloader = DataLoader(
    dataset,
    num_workers=8,
    prefetch_factor=4,
    pin_memory=True,
    persistent_workers=True,
)
```

**坑8：数据集 shuffle 每轮重复**
```python
# 每个 epoch 必须重新设置 seed
from torch.utils.data import DistributedSampler

sampler = DistributedSampler(dataset, shuffle=True)
dataloader = DataLoader(dataset, sampler=sampler)

for epoch in range(num_epochs):
    sampler.set_epoch(epoch)  # ❗ 必须每 epoch 调用
    for batch in dataloader:
        ...
```

### 推理服务相关

**坑9：vLLM 显存不够启动**
```bash
# 解法 1：减小 gpu_memory_utilization
python -m vllm.entrypoints.openai.api_server \
    --model llama3-8b \
    --gpu-memory-utilization 0.85  # 默认 0.90，改小

# 解法 2：减小 max_model_len
    --max-model-len 4096  # 减小最大上下文长度

# 解法 3：int8 量化
    --quantization awq  # 需要先量化模型
```

**坑10：流式输出时 nginx 超时**
```nginx
# 流式 SSE（Server-Sent Events）需要特殊配置
location /v1/chat/completions {
    proxy_pass http://vllm_backends;
    proxy_buffering off;          # 关闭缓冲，立即转发
    proxy_read_timeout 300s;      # 增加读超时
    proxy_send_timeout 300s;
    proxy_cache off;
    chunked_transfer_encoding on;
}
```

**坑11：checkpoint 文件格式不兼容**
```python
# 问题：DeepSpeed ZeRO-3 存的是分片格式，不能直接用
# 解法：转换为标准格式
from deepspeed.utils.zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict

convert_zero_checkpoint_to_fp32_state_dict(
    checkpoint_dir="./checkpoints/step-5000",
    output_file="./model_fp32.bin",
)
```

**坑12：多机训练时 worker 节点看不到 master**
```bash
# 确认 master 地址可达
ping $MASTER_ADDR

# 检查端口开放
nc -zv $MASTER_ADDR $MASTER_PORT

# 标准启动方式（确保环境变量一致）
# 在 master 节点：
torchrun \
    --nproc_per_node=8 \
    --nnodes=4 \
    --node_rank=0 \
    --master_addr=10.0.0.1 \
    --master_port=29500 \
    train.py

# 在 worker 节点：
torchrun \
    --nproc_per_node=8 \
    --nnodes=4 \
    --node_rank=1 \  # 依次改为 2, 3
    --master_addr=10.0.0.1 \
    --master_port=29500 \
    train.py
```

---

## 📅 推荐的每日学习方式

### 关注这些 GitHub Repo 的 commit

```bash
# 高频更新的重要项目，值得每周看 changelog
# vLLM（推理优化前沿）
https://github.com/vllm-project/vllm/commits/main

# DeepSpeed（训练优化）
https://github.com/microsoft/DeepSpeed/commits/master

# PyTorch（官方框架更新）
https://github.com/pytorch/pytorch/releases

# transformers（HuggingFace）
https://github.com/huggingface/transformers/releases

# 技巧：用 GitHub "Watch" → "Custom" → 只订阅 Release，避免噪音
```

### 关注这些 X（Twitter）账号

**AI Infra 工程师：**
- `@karpathy`（Andrej Karpathy，LLM 工程实践权威）
- `@Tim_Dettmers`（bitsandbytes 作者，量化专家）
- `@Horaceho`（PyTorch 性能优化核心贡献者）
- `@cHHillee`（CUDA 内核优化）
- `@voooooogel`（AI 系统架构）

**研究 + 工程兼顾：**
- `@lilianweng`（OpenAI，博客质量极高）
- `@chipro`（Chip Huyen，MLOps 作者）
- `@rasbt`（Sebastian Raschka，LLM 工程实践）

### 周度学习计划

```
周一：看上周 vLLM/DeepSpeed 的 PR（了解最新进展）
周二：读一篇工程向博客/论文（Lilian Weng / Chip Huyen 博客）
周三：动手实验（复现某个新特性或优化）
周四：看 HN / Reddit r/MachineLearning 讨论
周五：整理本周学到的内容，写在笔记或博客里
```

### 推荐的学习材料顺序

1. **先跑起来**：PyTorch 官方 tutorial → transformers 入门
2. **理解分布式**：DeepSpeed 官方文档 → `02-distributed-training.md`
3. **推理优化**：vLLM 论文（Efficient Memory Management for LLM Serving）
4. **数据工程**：FineWeb 博客（HuggingFace 写的，工程视角极佳）
5. **系统设计**：Chip Huyen 的《Designing Machine Learning Systems》

---

## 🗓️ 时间线总结

```
第 1-2 个月（🟢 打基础）
├── 单卡 fine-tune LLaMA-3-8B
├── 部署 vLLM 服务
└── 熟悉 nvidia-smi / nvtop / torch.profiler

第 3-5 个月（🟡 分布式入门）
├── 4 卡 DeepSpeed ZeRO-2/3 训练
├── W&B 实验追踪
├── vLLM 多实例 + Nginx 负载均衡
└── 开始读 vLLM / DeepSpeed 源码

第 6-12 个月（🟡 完整工程）
├── 端到端训练流水线
├── Ray Train / Kubeflow
├── MLflow 模型管理
└── GPU 集群监控（DCGM + Prometheus + Grafana）

12 个月以上（🔴 进阶）
├── 自定义 CUDA 内核
├── 大规模数据管道（100B+ tokens）
├── 推理服务性能调优（< 50ms TTFT）
└── 多租户 GPU 调度系统
```
