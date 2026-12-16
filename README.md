# AI Infra 工程知识库

> **面向工程师的 LLM 训练 & 推理基础设施全景指南**
> 
> 本知识库专注工程实现，刻意回避纯算法/数学内容。
> 最后更新：2025年5月

---

## 🎯 AI Infra 工程师是做什么的？

AI Infra 工程师（又称 ML Infrastructure Engineer / Platform Engineer）负责**让 AI 系统能跑起来、跑得快、跑得稳**，是介于算法工程师和后端工程师之间的关键角色。

### 核心职责

| 职责域 | 具体工作 |
|--------|---------|
| **训练基础设施** | 构建/维护分布式训练集群、GPU 调度、容错恢复 |
| **推理服务** | 部署和优化模型推理服务，保障 SLA/SLO |
| **数据管道** | 构建高吞吐数据预处理和 tokenization 流水线 |
| **平台工程** | 实验追踪、模型管理、CI/CD、可观测性 |
| **性能优化** | 提升 GPU 利用率、降低训练/推理成本 |

### 与其他角色的区别

```
算法工程师（Research Scientist/ML Engineer）
  └── 关注：模型架构、训练策略、指标提升、超参调优
  
AI Infra 工程师
  └── 关注：让模型训得动、训得快、推理低延迟、系统可靠
  
后端工程师（Backend Engineer）
  └── 关注：业务逻辑、API 设计、数据库、用户功能
```

**核心区别**：AI Infra 工程师需要同时理解 GPU 硬件特性、分布式系统、深度学习框架，以及大规模系统工程。

---

## 📚 文档导航

| 文件 | 内容 | 推荐阅读顺序 |
|------|------|------------|
| [01-infra-landscape.md](./01-infra-landscape.md) | AI Infra 全景图（硬件→调度→框架→监控） | ① 先看全局 |
| [02-distributed-training.md](./02-distributed-training.md) | 分布式训练工程实践 | ② 核心技能 |
| [03-inference-serving.md](./03-inference-serving.md) | 推理服务架构（vLLM/TensorRT-LLM） | ③ 核心技能 |
| [04-data-pipeline.md](./04-data-pipeline.md) | 数据工程与训练数据管道 | ④ 支撑系统 |
| [05-mlops-platform.md](./05-mlops-platform.md) | MLOps & AI 平台工程 | ⑤ 平台视角 |
| [06-getting-started.md](./06-getting-started.md) | 入门路径（0基础到上手） | 🔰 入门必读 |
| [07-deep-dive-projects.md](./07-deep-dive-projects.md) | 进阶项目实战指南 | 🛠️ 动手练习 |
| [08-resources.md](./08-resources.md) | 工具、开源项目、学习资源 | 📖 参考手册 |

---

## 🗺️ 完整学习路线

### 前置技能（入门前必备）
- **Python**：扎实的 Python 编程能力（装饰器、async、多进程）
- **Linux**：命令行操作、进程管理、网络基础
- **Docker**：镜像构建、容器管理、docker-compose
- **基础深度学习**：能跑通 PyTorch 训练循环，理解 tensor、backward、optimizer

### 🟢 阶段一：基础入门（1-2 个月）
- [ ] 理解 GPU 架构基础（SM、HBM、NVLink）
- [ ] 用 PyTorch 跑单机多卡训练（DataParallel / DDP）
- [ ] 部署第一个 vLLM 推理服务（单机）
- [ ] 搭建 MLflow 实验追踪
- [ ] 学会读 `nvidia-smi`、`nvitop` 等 GPU 监控工具

**目标**：能独立完成单机多卡训练 + 基础推理部署

### 🟡 阶段二：进阶技能（2-3 个月）
- [ ] 掌握 DeepSpeed ZeRO Stage 1/2/3 配置
- [ ] 理解张量并行、流水线并行原理与配置
- [ ] 部署多机多卡推理（vLLM tensor parallel）
- [ ] 构建数据清洗去重管道（处理 GB 级数据）
- [ ] 配置 Kubernetes GPU 调度（nvidia-device-plugin）
- [ ] 接入 W&B 实验追踪，管理 checkpoint

**目标**：能处理 7B-70B 级别模型的训练与推理

### 🔴 阶段三：系统级工程（3-6 个月）
- [ ] 设计完整 LLM 训练流水线（数据→训练→评测→部署）
- [ ] 构建生产级推理服务（高可用、多租户、SLA 保障）
- [ ] 实现训练容错与断点续训
- [ ] 优化 GPU 利用率与集群调度效率
- [ ] 搭建 MLOps 平台（模型注册表、CI/CD for ML）

**目标**：能负责大规模 AI 系统的设计与运维

---

## 🔑 核心技术栈速查

```
训练框架：  PyTorch DDP/FSDP | DeepSpeed | Megatron-LM
推理引擎：  vLLM | TensorRT-LLM | Triton Inference Server
集群调度：  Kubernetes + NVIDIA GPU Operator | Slurm
分布式通信：NCCL | MPI | gRPC
存储系统：  Lustre | GPFS | NFS | S3
实验追踪：  Weights & Biases | MLflow | TensorBoard
编排框架：  Ray | Kubeflow | Argo Workflows
监控可观测：Prometheus + Grafana | DCGM | OpenTelemetry
```

---

## 💡 快速参考：常用命令

```bash
# 查看 GPU 状态
nvidia-smi
watch -n 1 nvidia-smi

# 启动 vLLM 推理服务
pip install vllm
vllm serve meta-llama/Llama-3.1-8B-Instruct --tensor-parallel-size 2

# DeepSpeed 启动训练
deepspeed --num_gpus=8 train.py --deepspeed ds_config.json

# torchrun 多机多卡
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 \
  --master_addr=192.168.1.1 --master_port=29500 train.py

# 查看 NCCL 通信日志
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
```

---

*"The goal is not just to train models — it's to build systems that train models reliably, efficiently, and at scale."*

---

## License

本仓库文档采用 CC BY 4.0 许可，全文见 [LICENSE](./LICENSE)。允许转载、改编与商用，需保留原作者署名（wangzhi）与原仓库链接。正文中引用的第三方项目与官方文档，其名称与链接归各自所有者，详见各章参考资料。

