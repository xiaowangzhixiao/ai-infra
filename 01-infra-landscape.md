# AI Infra 全景图

> 从硬件到平台的完整技术栈解析

---

## 📊 整体架构分层

```
┌─────────────────────────────────────────────────────────────┐
│                    平台/编排层                               │
│         Ray | Kubeflow | MLflow | Weights & Biases          │
├─────────────────────────────────────────────────────────────┤
│                   推理服务层                                 │
│      vLLM | TensorRT-LLM | Triton Inference Server          │
├─────────────────────────────────────────────────────────────┤
│                   训练框架层                                 │
│     PyTorch DDP/FSDP | DeepSpeed | Megatron-LM              │
├─────────────────────────────────────────────────────────────┤
│                  分布式通信层                                │
│            NCCL | MPI | gRPC | RDMA                         │
├─────────────────────────────────────────────────────────────┤
│                   集群调度层                                 │
│          Kubernetes + GPU Operator | Slurm                  │
├─────────────────────────────────────────────────────────────┤
│                     存储层                                   │
│          Lustre | GPFS | NFS | Object Storage (S3)          │
├─────────────────────────────────────────────────────────────┤
│                     硬件层                                   │
│         GPU (H100/A100) | NVLink | InfiniBand/RoCE           │
└─────────────────────────────────────────────────────────────┘
```

---

## 🖥️ 第一层：硬件层

### GPU 架构关键概念

| 硬件要素 | 说明 | 工程意义 |
|---------|------|---------|
| **SM (Streaming Multiprocessor)** | GPU 的计算单元，H100 有 132 个 SM | 并行度的基础单位 |
| **HBM (High Bandwidth Memory)** | 高带宽内存，H100 80GB HBM3 | 决定模型能放多大 |
| **NVLink** | GPU 间高速互联，H100 NVLink 4.0 = 900GB/s 双向 | 单机多卡通信瓶颈 |
| **Tensor Core** | 专门的矩阵运算单元，支持 FP8/BF16/FP16 | 训练/推理算力核心 |
| **CUDA Core** | 通用并行计算单元 | 非矩阵运算的并行计算 |

### 主流 GPU 规格对比 🟢

| GPU | 显存 | HBM 带宽 | NVLink 带宽 | FP16 算力 | 典型用途 |
|-----|------|----------|------------|---------|--------|
| **H100 SXM** | 80GB HBM3 | 3.35 TB/s | 900 GB/s | 1979 TFLOPS | 万亿参数训练 |
| **H100 PCIe** | 80GB HBM2e | 2 TB/s | NVLink 600GB/s | 1513 TFLOPS | 推理/中等训练 |
| **A100 SXM** | 80GB HBM2e | 2 TB/s | 600 GB/s | 312 TFLOPS | 主流训练/推理 |
| **A100 PCIe** | 80GB HBM2e | 1.935 TB/s | 无 | 312 TFLOPS | 中小规模部署 |
| **H200** | 141GB HBM3e | 4.8 TB/s | 900 GB/s | 1979 TFLOPS | 超大模型推理 |
| **RTX 4090** | 24GB GDDR6X | 1 TB/s | 无 | 165.2 TFLOPS | 研发/微调 |

### GPU 互联网络 🟡

**单机内部：NVLink**
```
单机 8x H100 (DGX H100)：
  - NVLink 4.0：每个 GPU 900 GB/s 双向带宽
  - NVSwitch：所有 GPU 之间全互联（All-to-All 高速）
  - PCIe 5.0：用于 CPU-GPU 通信（~128 GB/s）
```

**机器之间：InfiniBand / RoCE**
```
InfiniBand HDR：200 Gb/s per port
InfiniBand NDR：400 Gb/s per port
RoCE v2：基于以太网的 RDMA，成本低但延迟略高

典型配置：
  - 每台机器 8x GPU，每块 GPU 对应 1 个 HCA（Host Channel Adapter）
  - Fat-tree 或 Rail-optimized 网络拓扑
  - RDMA 绕过 CPU，直接 GPU-to-GPU 传输
```

### 官方资源
- NVIDIA H100 白皮书：https://www.nvidia.com/en-us/data-center/h100/
- NVLink 技术文档：https://www.nvidia.com/en-us/data-center/nvlink/

---

## 🎛️ 第二层：集群调度层

### Kubernetes + GPU 调度 🟡

**核心组件**：

```bash
# 安装 NVIDIA GPU Operator（自动管理驱动、device plugin、DCGM）
helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
helm repo update
helm install --wait --generate-name \
     -n gpu-operator --create-namespace \
     nvidia/gpu-operator

# 验证 GPU 节点
kubectl get nodes -o=custom-columns=NAME:.metadata.name,GPU:.status.allocatable."nvidia\.com/gpu"
```

**关键配置：GPU Pod 资源请求**：
```yaml
# k8s-gpu-pod.yaml
apiVersion: v1
kind: Pod
metadata:
  name: gpu-training-job
spec:
  containers:
  - name: trainer
    image: pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel
    resources:
      limits:
        nvidia.com/gpu: 8  # 申请 8 块 GPU
    env:
    - name: NCCL_DEBUG
      value: "INFO"
  # 亲和性：确保调度到同一机器（减少跨机通信）
  affinity:
    podAntiAffinity:
      requiredDuringSchedulingIgnoredDuringExecution:
      - labelSelector:
          matchLabels:
            app: gpu-training
        topologyKey: kubernetes.io/hostname
```

**Gang Scheduling（组调度）** 🔴：
```yaml
# 使用 Volcano 或 Kubeflow 的 JobSet 实现 gang scheduling
# 确保多节点训练任务要么全部启动，要么全部等待
apiVersion: batch.volcano.sh/v1alpha1
kind: Job
metadata:
  name: llm-training
spec:
  minAvailable: 16  # 至少 16 块 GPU 同时可用才启动
  schedulerName: volcano
  tasks:
  - replicas: 2
    name: master
    template:
      spec:
        containers:
        - resources:
            limits:
              nvidia.com/gpu: 8
```

### Slurm 集群管理 🟡

Slurm 是 HPC 领域最主流的调度系统，65% 以上 TOP500 超算使用。

```bash
# 提交 GPU 训练任务
sbatch --nodes=4 --ntasks-per-node=8 --gres=gpu:8 \
       --partition=gpu-preempt --time=48:00:00 \
       train_llm.sh

# 查看作业队列
squeue --me
squeue -p gpu-preempt

# 查看节点状态
sinfo -N -p gpu-preempt

# 作业控制
scancel <job_id>
scontrol hold <job_id>    # 暂停
scontrol release <job_id> # 恢复

# 典型 SLURM 训练脚本
cat train_llm.sh
```
```bash
#!/bin/bash
#SBATCH --job-name=llm-pretrain
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --mem=512G
#SBATCH --partition=gpu
#SBATCH --time=72:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

# 环境设置
module load cuda/12.1 nccl/2.18
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=2

# 启动分布式训练
srun torchrun \
    --nproc_per_node=8 \
    --nnodes=$SLURM_NNODES \
    --node_rank=$SLURM_NODEID \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    train.py --config configs/7b_pretraining.yaml
```

### 优先级队列与抢占 🔴

```
策略设计：
  - 高优先级：在线推理服务（QoS = Guaranteed）
  - 中优先级：SFT/RLHF 微调任务（QoS = Burstable）
  - 低优先级：预训练长跑任务（QoS = BestEffort，支持抢占）

Preemption 机制：
  - 低优先级任务被高优先级任务驱逐时，需要保存 checkpoint
  - 使用 SIGTERM 信号触发优雅退出和 checkpoint 保存
  - 被抢占后自动重新排队（Volcano/Kubeflow 支持）
```

---

## 📡 第三层：分布式通信层

### NCCL（NVIDIA Collective Communications Library）🟡

NCCL 是 GPU 间分布式通信的核心库，支持以下集合通信原语：

```python
# PyTorch 分布式通信原语（底层调用 NCCL）
import torch.distributed as dist

# AllReduce：聚合所有 GPU 的梯度（最常用）
dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

# AllGather：收集所有 GPU 的数据
dist.all_gather(tensor_list, tensor)

# Broadcast：从 rank 0 广播数据到所有 GPU
dist.broadcast(tensor, src=0)

# Reduce：汇聚到指定 rank
dist.reduce(tensor, dst=0, op=dist.ReduceOp.SUM)

# ReduceScatter：先 Reduce 再 Scatter（ZeRO 核心操作）
dist.reduce_scatter(output, input_list)
```

**NCCL 调优关键参数**：
```bash
# 优先使用 NVLink（单机内）
export NCCL_P2P_LEVEL=NVL

# 跨机使用 InfiniBand
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1  # 指定 IB 网卡

# GPU Direct RDMA（绕过 CPU 内存）
export NCCL_NET_GDR_LEVEL=2

# 调试日志
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=GRAPH,INIT
```

---

## 🏋️ 第四层：训练框架层

参见 [02-distributed-training.md](./02-distributed-training.md)

---

## 💾 第五层：存储层

### 高性能文件系统 🟡

| 文件系统 | 类型 | 典型带宽 | 适用场景 |
|---------|------|---------|--------|
| **Lustre** | 并行 HPC 文件系统 | 100s GB/s 聚合 | 大规模训练集群 |
| **GPFS/IBM Spectrum Scale** | 并行文件系统 | 100s GB/s 聚合 | 企业级 HPC |
| **NFS** | 网络文件系统 | 1-10 GB/s | 小规模实验 |
| **S3/OSS** | 对象存储 | 弹性 | 数据湖、checkpoint 备份 |
| **DALI** | GPU 数据加载 | GPU 直接读 | CV 训练数据加载 |

### Checkpoint 存储策略 🟡

```python
# PyTorch 异步 checkpoint（非阻塞保存）
import torch
import torch.distributed.checkpoint as dcp

# 异步保存（不阻塞训练）
async_writer = dcp.FileSystemWriter(
    path="/checkpoints/step_1000",
    sync_files=False,  # 异步写入
)
dcp.async_save(
    state_dict={"model": model, "optimizer": optimizer, "step": step},
    storage_writer=async_writer,
)

# 保存策略：每 N 步保存一次，保留最近 K 个
def should_save_checkpoint(step, save_every=500, keep_last=3):
    return step % save_every == 0
```

---

## 🚀 第六层：推理服务层

参见 [03-inference-serving.md](./03-inference-serving.md)

---

## 🛠️ 第七层：平台/编排层

参见 [05-mlops-platform.md](./05-mlops-platform.md)

---

## 📊 第八层：监控可观测层

### GPU 利用率监控 🟢

```bash
# DCGM（Data Center GPU Manager）- 企业级 GPU 监控
# 安装
apt-get install -y datacenter-gpu-manager

# 启动 DCGM Exporter（输出 Prometheus 指标）
docker run -d --gpus all \
  --rm -p 9400:9400 \
  nvcr.io/nvidia/k8s/dcgm-exporter:3.3.0-3.2.0-ubuntu22.04

# 关键监控指标
DCGM_FI_DEV_GPU_UTIL        # GPU 利用率 (%)
DCGM_FI_DEV_MEM_COPY_UTIL   # 显存带宽利用率
DCGM_FI_DEV_FB_USED         # 显存使用量 (MiB)
DCGM_FI_DEV_POWER_USAGE     # 功耗 (W)
DCGM_FI_DEV_SM_CLOCK        # SM 时钟频率
DCGM_FI_DEV_GPU_TEMP        # 温度 (°C)
```

**Prometheus + Grafana 告警规则示例**：
```yaml
# prometheus-rules.yaml
groups:
- name: gpu-alerts
  rules:
  - alert: GPULowUtilization
    expr: DCGM_FI_DEV_GPU_UTIL < 80
    for: 10m
    annotations:
      summary: "GPU {{ $labels.gpu }} 利用率低于 80%（当前 {{ $value }}%）"
      
  - alert: GPUMemoryAlmostFull
    expr: DCGM_FI_DEV_FB_USED / DCGM_FI_DEV_FB_TOTAL * 100 > 95
    for: 5m
    annotations:
      summary: "GPU 显存使用率超过 95%，可能 OOM"
      
  - alert: TrainingJobStuck
    expr: increase(training_global_step[30m]) == 0
    for: 30m
    annotations:
      summary: "训练任务可能卡住（30 分钟内步数未增加）"
```

### 训练曲线监控 🟢

```python
# 关键训练指标（需记录并监控）
metrics = {
    "train/loss": loss.item(),
    "train/grad_norm": grad_norm,
    "train/lr": scheduler.get_last_lr()[0],
    "train/tokens_per_sec": tokens / elapsed,
    "train/mfu": model_flops_utilization,  # 模型算力利用率
    "system/gpu_memory_gb": torch.cuda.memory_allocated() / 1e9,
    "system/throughput_tokens_per_sec": throughput,
}

# MFU (Model FLOP Utilization) 计算
# MFU = 实际计算速度 / 峰值算力
# H100 FP16 峰值：1979 TFLOPS
# 目标：MFU > 40% 表示效率良好
```

### 常用可观测性工具

```
实时监控：  nvidia-smi | nvitop（推荐，更友好）
指标采集：  DCGM Exporter → Prometheus → Grafana
分布式追踪：OpenTelemetry → Jaeger/Zipkin
日志聚合：  ELK Stack (Elasticsearch + Logstash + Kibana)
训练曲线：  TensorBoard | W&B | MLflow
```

```bash
# nvitop - 更友好的 GPU 监控工具
pip install nvitop
nvitop

# 查看所有 GPU 进程及显存使用
nvitop -m full
```
