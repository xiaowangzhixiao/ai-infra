# 分布式训练工程实践

> 从 DDP 到 3D 并行，从 ZeRO 到容错恢复

---

## 🗺️ 并行策略速查

```
模型 + 数据 → 并行方案选择

模型 < 7B（单卡放得下）→ DDP（数据并行）
模型 7B-70B（单卡放不下）→ ZeRO Stage 2/3 或 FSDP
模型 70B+（多机才够）→ 3D 并行（DP + TP + PP）

通信带宽好（NVLink）→ 张量并行（TP）
通信带宽差（跨机以太网）→ 流水线并行（PP）
```

---

## 一、并行策略详解

### 1. 数据并行（Data Parallelism）🟢

每个 GPU 保存完整模型副本，处理不同数据批次，梯度 AllReduce 同步。

**DDP（DistributedDataParallel）**：
```python
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# 初始化进程组
dist.init_process_group(backend="nccl")
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)

# 模型包装
model = MyModel().cuda()
model = DDP(model, device_ids=[local_rank])

# 训练循环（和单机完全一样）
for batch in dataloader:
    optimizer.zero_grad()
    loss = model(batch)
    loss.backward()  # 自动 AllReduce 梯度
    optimizer.step()

# 启动命令
# torchrun --nproc_per_node=8 train.py
```

**DDP 关键优化**：
```python
# 梯度通信与反向传播重叠（默认开启）
model = DDP(model, bucket_cap_mb=25)  # 调整通信桶大小

# 静态图优化（模型结构固定时使用）
model = DDP(model, static_graph=True)

# 混合精度 + DDP
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
with autocast():
    loss = model(batch)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### 2. ZeRO（Zero Redundancy Optimizer）🟡

ZeRO 将模型状态分片到多个 GPU，大幅降低每卡显存需求。

```
ZeRO Stage 1：分片 optimizer states（Adam 动量、方差）
              显存节省：4x（8卡时）
              
ZeRO Stage 2：分片 optimizer states + gradients
              显存节省：8x（8卡时）
              
ZeRO Stage 3：分片 optimizer states + gradients + parameters
              显存节省：线性扩展（N卡节省 Nx）
              
ZeRO-Infinity：将参数 offload 到 CPU/NVMe
              可训练超大模型（受限于 CPU/NVMe 带宽）
```

**内存计算公式**（以 FP16 + Adam 为例）：
```
不使用 ZeRO：
  每卡显存 = 2Ψ (fp16 参数) + 2Ψ (fp16 梯度) + 12Ψ (fp32 参数+动量+方差)
           = 16Ψ bytes（Ψ = 参数量）

ZeRO-1 (N 卡)：
  每卡显存 = 2Ψ + 2Ψ + 12Ψ/N = 4Ψ + 12Ψ/N bytes
  
ZeRO-3 (N 卡)：
  每卡显存 ≈ 16Ψ/N bytes（理想情况）

例：7B 参数模型，8 卡 A100：
  不使用：16 * 7e9 / 1e9 = 112 GB（每卡！）
  ZeRO-3：112 / 8 = 14 GB（每卡）
```

### 3. FSDP（Fully Sharded Data Parallel）🟡

PyTorch 原生实现，类似 ZeRO Stage 3。

```python
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    MixedPrecision,
    BackwardPrefetch,
    CPUOffload,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
import functools

# 定义自动包装策略（对 Transformer 层分片）
auto_wrap_policy = functools.partial(
    transformer_auto_wrap_policy,
    transformer_layer_cls={LlamaDecoderLayer},
)

# 混合精度配置
mp_policy = MixedPrecision(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.bfloat16,  # 梯度通信精度
    buffer_dtype=torch.bfloat16,
)

# FSDP 包装
model = FSDP(
    model,
    auto_wrap_policy=auto_wrap_policy,
    mixed_precision=mp_policy,
    sharding_strategy=ShardingStrategy.FULL_SHARD,  # ZeRO-3 等效
    # sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,  # ZeRO-2 等效
    backward_prefetch=BackwardPrefetch.BACKWARD_PRE,  # 预取下一层参数
    cpu_offload=CPUOffload(offload_params=False),  # CPU offload（可选）
    device_id=torch.cuda.current_device(),
)

# Checkpoint 保存（FSDP 需要特殊处理）
from torch.distributed.fsdp import FullStateDictConfig, StateDictType
with FSDP.state_dict_type(
    model,
    StateDictType.FULL_STATE_DICT,
    FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
):
    if dist.get_rank() == 0:
        state_dict = model.state_dict()
        torch.save(state_dict, "checkpoint.pt")
```

### 4. 张量并行（Tensor Parallelism）🔴

将单个矩阵运算拆分到多个 GPU 上并行执行，需要自定义模型代码。

```
线性层 Y = XA 的张量并行：
  列并行：A 按列分片到 N 个 GPU → 每卡计算 X * A_i → AllGather 合并
  行并行：A 按行分片到 N 个 GPU → 每卡计算 X_i * A → AllReduce 求和

Transformer 中：
  - Q, K, V 投影：列并行
  - 输出投影：行并行
  - FFN up/gate：列并行
  - FFN down：行并行
```

### 5. 流水线并行（Pipeline Parallelism）🔴

将模型按层分组，分配到不同 GPU，形成流水线。

```
4 GPU 流水线示意（4 个 micro-batch）：

时间  → → → →
GPU0: F0 F1 F2 F3 B3 B2 B1 B0
GPU1:    F0 F1 F2 F3 B3 B2 B1 B0
GPU2:       F0 F1 F2 F3 B3 B2 B1 B0
GPU3:          F0 F1 F2 F3 B3 B2 B1 B0

F = Forward，B = Backward
Pipeline bubble（空泡）= (p-1)/(p-1+m) ≈ 1/m（m = micro-batch 数）
```

### 6. 3D 并行（DP + TP + PP）🔴

大规模训练（100B+）的标配。

```
典型配置：1024 GPU 训练 Llama 3 405B

TP = 8  → 同一机器 8 块 GPU（NVLink 高带宽）
PP = 8  → 8 台机器组成流水线
DP = 16 → 16 组数据并行

总 GPU = TP × PP × DP = 8 × 8 × 16 = 1024
```

---

## 二、DeepSpeed 工程实践

### 安装与基础使用 🟢

```bash
pip install deepspeed

# 测试安装
ds_report

# 检查 CUDA 算子编译
python -c "import deepspeed; deepspeed.ops.op_builder.CPUAdamBuilder().load()"
```

### ZeRO Stage 配置示例 🟡

**Stage 1 配置（适合 3B 以下模型）**：
```json
// ds_config_zero1.json
{
  "train_batch_size": 256,
  "gradient_accumulation_steps": 4,
  "train_micro_batch_size_per_gpu": 8,
  "bf16": {
    "enabled": true
  },
  "zero_optimization": {
    "stage": 1,
    "reduce_bucket_size": 5e8,
    "allgather_bucket_size": 5e8
  },
  "gradient_clipping": 1.0,
  "steps_per_print": 100,
  "wall_clock_breakdown": false
}
```

**Stage 2 配置（适合 7B-30B 模型）**：
```json
// ds_config_zero2.json
{
  "train_batch_size": "auto",
  "gradient_accumulation_steps": "auto",
  "train_micro_batch_size_per_gpu": "auto",
  "bf16": {
    "enabled": true
  },
  "zero_optimization": {
    "stage": 2,
    "allgather_partitions": true,
    "allgather_bucket_size": 2e8,
    "overlap_comm": true,
    "reduce_scatter": true,
    "reduce_bucket_size": 2e8,
    "contiguous_gradients": true
  },
  "gradient_clipping": 1.0
}
```

**Stage 3 配置（适合 30B+ 模型）**：
```json
// ds_config_zero3.json
{
  "bf16": {
    "enabled": true
  },
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "sub_group_size": 1e9,
    "reduce_bucket_size": "auto",
    "stage3_prefetch_bucket_size": "auto",
    "stage3_param_persistence_threshold": "auto",
    "stage3_max_live_parameters": 1e9,
    "stage3_max_reuse_distance": 1e9,
    "stage3_gather_16bit_weights_on_model_save": true
  },
  "gradient_clipping": 1.0
}
```

**ZeRO-Infinity（CPU/NVMe offload）**：
```json
{
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    },
    "offload_param": {
      "device": "nvme",
      "nvme_path": "/local_nvme",
      "pin_memory": true,
      "buffer_count": 5,
      "buffer_size": 1e8
    },
    "overlap_comm": true
  }
}
```

### 启动训练 🟢

```bash
# 单机多卡
deepspeed --num_gpus=8 train.py \
    --deepspeed ds_config_zero2.json

# 多机多卡（通过 hostfile 指定节点）
cat hostfile:
node01 slots=8
node02 slots=8
node03 slots=8
node04 slots=8

deepspeed --hostfile hostfile train.py \
    --deepspeed ds_config_zero3.json

# 通过 torchrun 启动（推荐）
torchrun --nproc_per_node=8 --nnodes=4 \
    --node_rank=0 --master_addr=node01 --master_port=29500 \
    train_with_deepspeed.py
```

---

## 三、Megatron-LM 工程实践

### 安装 🟡

```bash
git clone https://github.com/NVIDIA/Megatron-LM
cd Megatron-LM
pip install -r requirements.txt

# 编译 CUDA 算子（重要！影响性能）
cd megatron/core/fused_kernels
python setup.py build_ext --inplace
```

### 张量并行 + 流水线并行配置 🔴

```bash
# 训练 GPT 模型（张量并行=4，流水线并行=2，数据并行=8）
GPUS_PER_NODE=8
MASTER_ADDR=localhost
MASTER_PORT=29500
NNODES=1
NODE_RANK=0
WORLD_SIZE=$((GPUS_PER_NODE * NNODES))

# 并行参数
TP_SIZE=4      # 张量并行度（单机内，NVLink 连接）
PP_SIZE=2      # 流水线并行度
DP_SIZE=$((WORLD_SIZE / TP_SIZE / PP_SIZE))  # 数据并行度 = 1

torchrun \
  --nproc_per_node $GPUS_PER_NODE \
  --nnodes $NNODES \
  --node_rank $NODE_RANK \
  --master_addr $MASTER_ADDR \
  --master_port $MASTER_PORT \
  pretrain_gpt.py \
  --tensor-model-parallel-size $TP_SIZE \
  --pipeline-model-parallel-size $PP_SIZE \
  --num-layers 32 \
  --hidden-size 4096 \
  --num-attention-heads 32 \
  --seq-length 4096 \
  --max-position-embeddings 4096 \
  --micro-batch-size 2 \
  --global-batch-size 512 \
  --train-iters 500000 \
  --lr 3e-4 \
  --lr-decay-iters 450000 \
  --lr-decay-style cosine \
  --min-lr 3e-5 \
  --weight-decay 0.1 \
  --bf16 \
  --use-flash-attn \
  --recompute-activations \
  --save checkpoints/gpt-7b \
  --save-interval 1000 \
  --load checkpoints/gpt-7b \
  --data-path /data/tokenized/pile_text_document \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model meta-llama/Llama-2-7b-hf
```

---

## 四、Checkpoint 管理

### 保存策略 🟡

```python
class CheckpointManager:
    def __init__(self, save_dir, keep_last=3, save_every=1000):
        self.save_dir = Path(save_dir)
        self.keep_last = keep_last
        self.save_every = save_every
        self.checkpoints = []
    
    def save(self, model, optimizer, scheduler, step, loss):
        if step % self.save_every != 0:
            return
            
        ckpt_path = self.save_dir / f"checkpoint-{step}"
        ckpt_path.mkdir(parents=True, exist_ok=True)
        
        # 保存训练状态
        state = {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss": loss,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(),
            }
        }
        
        torch.save(state, ckpt_path / "training_state.pt")
        
        # 只保留最近 K 个
        self.checkpoints.append(ckpt_path)
        if len(self.checkpoints) > self.keep_last:
            old = self.checkpoints.pop(0)
            shutil.rmtree(old)
            
        # 记录最新 checkpoint 路径
        (self.save_dir / "latest").write_text(str(ckpt_path))
        
    def load_latest(self, model, optimizer, scheduler):
        latest_path = (self.save_dir / "latest").read_text().strip()
        state = torch.load(f"{latest_path}/training_state.pt")
        
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        
        # 恢复随机数状态
        random.setstate(state["rng_state"]["python"])
        np.random.set_state(state["rng_state"]["numpy"])
        torch.set_rng_state(state["rng_state"]["torch"])
        torch.cuda.set_rng_state_all(state["rng_state"]["cuda"])
        
        return state["step"]
```

### 断点续训 🟡

```bash
# 检查是否有 checkpoint，有则继续训练
python train.py \
    --resume_from_checkpoint auto \  # 自动从最新 checkpoint 恢复
    --output_dir ./checkpoints
    
# 或指定具体 checkpoint
python train.py \
    --resume_from_checkpoint ./checkpoints/checkpoint-5000
```

### Checkpoint 格式转换 🟡

```bash
# Megatron-LM 格式 → HuggingFace 格式（用于推理部署）
python tools/checkpoint/convert.py \
    --model-type GPT \
    --loader megatron \
    --saver huggingface \
    --target-tensor-parallel-size 1 \
    --target-pipeline-parallel-size 1 \
    --load-dir /checkpoints/megatron/ \
    --save-dir /models/hf_model/ \
    --tokenizer-model /models/tokenizer/

# DeepSpeed ZeRO → 普通 PyTorch 模型
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
state_dict = get_fp32_state_dict_from_zero_checkpoint(checkpoint_dir)
torch.save(state_dict, "model_fp32.pt")
```

---

## 五、训练容错

### 挂起检测与自动重启 🔴

```python
# 训练挂起检测（NCCL 超时机制）
dist.init_process_group(
    backend="nccl",
    timeout=datetime.timedelta(minutes=30),  # 30 分钟超时
)

# 优雅退出处理（支持 SIGTERM 信号）
import signal

def save_and_exit(signum, frame):
    print(f"Received signal {signum}, saving checkpoint...")
    checkpoint_manager.save_emergency(model, optimizer, step)
    dist.destroy_process_group()
    sys.exit(0)

signal.signal(signal.SIGTERM, save_and_exit)
signal.signal(signal.SIGINT, save_and_exit)
```

**Kubernetes 下的自动重启**：
```yaml
# k8s-training-job.yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: llm-training
spec:
  backoffLimit: 10  # 最多重试 10 次
  template:
    spec:
      restartPolicy: OnFailure  # 失败自动重启
      containers:
      - name: trainer
        env:
        - name: NCCL_ASYNC_ERROR_HANDLING
          value: "1"  # 异步 NCCL 错误处理
        - name: TORCH_NCCL_ASYNC_ERROR_HANDLING
          value: "1"
```

### 节点故障处理 🔴

```python
# 使用 torchrun 的弹性训练（支持节点动态加入/退出）
torchrun \
    --rdzv_backend c10d \
    --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT \
    --rdzv_id $JOB_ID \
    --min-nodes 4 \
    --max-nodes 8 \
    --nproc_per_node 8 \
    train.py

# 代码中处理节点变化
from torch.distributed.elastic.multiprocessing.errors import record

@record  # 记录异常用于诊断
def main():
    ...
```

---

## 六、通信优化

### 梯度压缩 🔴

```python
# PowerSGD：低秩梯度压缩
from torch.distributed.algorithms.ddp_comm_hooks.powerSGD_hook import (
    PowerSGDState, powerSGD_hook
)

state = PowerSGDState(
    process_group=None,
    matrix_approximation_rank=4,  # 压缩秩
    warm_start=True,
    use_error_feedback=True,
)
model.register_comm_hook(state, powerSGD_hook)
```

### 计算与通信重叠 🔴

```python
# DeepSpeed 配置：开启通信与计算重叠
{
  "zero_optimization": {
    "stage": 2,
    "overlap_comm": true,      # AllReduce 与反向传播重叠
    "contiguous_gradients": true
  }
}

# PyTorch DDP：调整通信桶大小影响重叠效率
# 桶越大，通信启动越晚，重叠越好；但延迟也越大
model = DDP(model, bucket_cap_mb=200)  # 默认 25MB，增大可提升重叠
```

---

## 📊 框架选择建议

| 模型规模 | 推荐方案 | 原因 |
|---------|---------|------|
| < 7B，单节点 | PyTorch FSDP / DDP | 简单，无额外依赖 |
| 7B-70B，多节点 | DeepSpeed ZeRO-2/3 | 生态好，HF 集成 |
| 70B+，大规模集群 | Megatron-LM + DeepSpeed | 3D 并行，性能最优 |
| 快速实验/微调 | HuggingFace + FSDP/DeepSpeed | 开发效率高 |

---

## 🔗 官方资源

- PyTorch DDP 文档：https://pytorch.org/docs/stable/notes/ddp.html
- PyTorch FSDP 文档：https://pytorch.org/docs/stable/fsdp.html
- DeepSpeed 文档：https://www.deepspeed.ai/
- Megatron-LM GitHub：https://github.com/NVIDIA/Megatron-LM
- HuggingFace 并行训练指南：https://huggingface.co/docs/transformers/perf_train_gpu_many
- HuggingFace Ultrascale Playbook：https://huggingface.co/spaces/nanotron/ultrascale-playbook
