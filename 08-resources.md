# 工具、开源项目与学习资源

> AI Infra 工程师的资源全图——开源项目、博客、论文、课程、求职

---

## 一、必读开源项目

### 推理服务

| 项目 | Stars | 一句话说明 | 链接 |
|------|-------|-----------|------|
| **vLLM** | 40k+ | PagedAttention + continuous batching，LLM 推理服务事实标准 | https://github.com/vllm-project/vllm |
| **SGLang** | 12k+ | 结构化生成语言，比 vLLM 在复杂 prompt 场景性能更高 | https://github.com/sgl-project/sglang |
| **LMDeploy** | 5k+ | 上海 AI Lab 出品，推理 + 量化一体化（TurboMind 引擎） | https://github.com/InternLM/lmdeploy |
| **TensorRT-LLM** | 9k+ | NVIDIA 官方推理优化库，生产部署首选 | https://github.com/NVIDIA/TensorRT-LLM |
| **Triton Inference Server** | 8k+ | NVIDIA 多框架推理服务平台，支持 ensemble、动态 batching | https://github.com/triton-inference-server/server |
| **Ollama** | 100k+ | 本地部署最简方案，适合开发调试 | https://github.com/ollama/ollama |

### 分布式训练

| 项目 | Stars | 一句话说明 | 链接 |
|------|-------|-----------|------|
| **DeepSpeed** | 35k+ | ZeRO 系列优化，微软出品，训练超大模型的标配 | https://github.com/microsoft/DeepSpeed |
| **Megatron-LM** | 11k+ | NVIDIA 大规模预训练框架，3D 并行实现参考 | https://github.com/NVIDIA/Megatron-LM |
| **PyTorch FSDP** | PyTorch 内置 | 官方完全分片数据并行，替代 DeepSpeed ZeRO 的官方方案 | https://pytorch.org/docs/stable/fsdp.html |
| **LitGPT** | 11k+ | Lightning AI 出品，最干净的 LLM 训练代码，适合学习 | https://github.com/Lightning-AI/litgpt |
| **LLM-Foundry** | 7k+ | MosaicML/Databricks 出品，生产级预训练工具链 | https://github.com/mosaicml/llm-foundry |
| **Nanotron** | 3k+ | HuggingFace 内部预训练框架，代码极简，适合理解 3D 并行 | https://github.com/huggingface/nanotron |

### SFT/对齐工具

| 项目 | Stars | 一句话说明 | 链接 |
|------|-------|-----------|------|
| **Axolotl** | 9k+ | SFT/DPO/RLHF 一站式工具，yaml 配置驱动，社区最活跃 | https://github.com/axolotl-ai-cloud/axolotl |
| **TRL** | 12k+ | HuggingFace 出品，PPO/DPO/GRPO 的参考实现 | https://github.com/huggingface/trl |
| **LLaMA-Factory** | 40k+ | 国产 SFT 框架，支持 100+ 模型，Web UI 操作 | https://github.com/hiyouga/LLaMA-Factory |
| **OpenRLHF** | 5k+ | 大规模 RLHF 训练框架，基于 Ray | https://github.com/OpenRLHF/OpenRLHF |

### 数据处理

| 项目 | Stars | 一句话说明 | 链接 |
|------|-------|-----------|------|
| **datatrove** | 3k+ | HuggingFace 出品，模块化预训练数据处理管道 | https://github.com/huggingface/datatrove |
| **text-dedup** | 1k+ | 高效文本去重工具，支持 MinHash/SimHash/BF | https://github.com/ChenghaoMou/text-dedup |
| **dolma** | 2k+ | AI2 出品，Dolma 数据集配套工具链 | https://github.com/allenai/dolma |
| **MosaicML Streaming** | 3k+ | 多节点流式数据加载，支持随机访问 | https://github.com/mosaicml/streaming |

### 任务编排 & 平台

| 项目 | Stars | 一句话说明 | 链接 |
|------|-------|-----------|------|
| **Ray** | 35k+ | 分布式 Python 框架，Ray Train/Tune/Serve 覆盖全流程 | https://github.com/ray-project/ray |
| **MLflow** | 20k+ | 实验追踪 + 模型注册，开源 MLOps 平台首选 | https://github.com/mlflow/mlflow |
| **KServe** | 4k+ | K8s 原生模型部署平台，支持自动扩缩容 | https://github.com/kserve/kserve |
| **Argo Workflows** | 15k+ | K8s 原生工作流编排，ML pipeline 主流方案 | https://github.com/argoproj/argo-workflows |

### 性能优化

| 项目 | Stars | 一句话说明 | 链接 |
|------|-------|-----------|------|
| **FlashAttention** | 14k+ | Attention 计算 IO 优化，现代 LLM 训练必装 | https://github.com/Dao-AILab/flash-attention |
| **bitsandbytes** | 12k+ | INT8/NF4 量化训练，4-bit QLoRA 的基础 | https://github.com/TimDettmers/bitsandbytes |
| **xformers** | 9k+ | Meta 出品，modular transformer 组件库 | https://github.com/facebookresearch/xformers |
| **Liger Kernel** | 5k+ | LLM 训练 Triton kernel 集合，加速 30% | https://github.com/linkedin/Liger-Kernel |

---

## 二、技术博客必读

### Lilian Weng — OpenAI 研究科学家

- **地址**：https://lilianweng.github.io
- **特点**：深入浅出，研究与工程兼顾，每篇都是精华
- **必读文章**：
  - [Large Language Model Alignment: A Survey](https://lilianweng.github.io/posts/2024-02-05-human-data-quality/)
  - [Reasoning with LLM](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/)
  - [Learning with not Enough Data](https://lilianweng.github.io/posts/2022-04-15-data-gen/)

### Chip Huyen — MLOps 作者

- **地址**：https://huyenchip.com/blog/
- **特点**：工程实践视角，ML 系统设计权威
- **必读文章**：
  - [A Hitchhiker's Guide to ML Engineering](https://huyenchip.com/2023/08/03/mlops-is-ded.html)
  - [LLM for Production Guide](https://huyenchip.com/llmops/)
  - [Real-time Machine Learning](https://huyenchip.com/2023/01/08/real-time-machine-learning-challenges-and-solutions.html)

### Sebastian Raschka — 威斯康星大学教授

- **地址**：https://sebastianraschka.com/blog/
- **特点**：教学质量极高，LLM 工程实践详细
- **必读文章**：
  - Understanding and Coding Self-Attention 系列
  - Finetuning LLMs 系列（含代码）
  - [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)

### Tim Dettmers — bitsandbytes 作者

- **地址**：https://timdettmers.com
- **特点**：量化技术深度无人能及，GPU 选购指南权威
- **必读文章**：
  - [Which GPU for Deep Learning](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/)（年度更新，必读）
  - [The Case for 4-bit Precision](https://timdettmers.com/2022/08/17/llm-int8-and-emergent-features/)

### Horace He — PyTorch 性能核心

- **地址**：https://horace.io
- **特点**：PyTorch 内部工程视角，性能优化深度
- **必读文章**：
  - [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)（理解 GPU 性能必读）
  - [The Torch.compile Deep Dive](https://horace.io/pytorch2.html)

### 其他值得关注的博客

| 作者/来源 | 地址 | 特点 |
|----------|------|------|
| **HuggingFace Blog** | https://huggingface.co/blog | 最新开源工具实践 |
| **Anyscale Blog** | https://www.anyscale.com/blog | Ray 生态，分布式实践 |
| **MosaicML Blog** | https://www.databricks.com/blog/category/engineering/data-ai | MPT 模型, streaming 数据 |
| **Andrej Karpathy** | https://karpathy.ai/zero-to-hero.html | LLM 基础，视频课程 |
| **Jay Mody** | https://jaymody.com/blog/ | picoGPT 作者，极简实现 |
| **Yannic Kilcher** | YouTube + Discord | 论文解读视频 |

---

## 三、工程向论文

### 推理服务

| 论文 | arXiv | 核心贡献 |
|------|-------|---------|
| **Efficient Memory Management for Large Language Model Serving with PagedAttention** | https://arxiv.org/abs/2309.06180 | vLLM 核心，KV Cache 分页管理，提升吞吐量 2-4× |
| **Orca: A Distributed Serving System for Transformer-Based Generative Models** | https://www.usenix.org/conference/osdi22/presentation/yu | Continuous batching 的开创性工作 |
| **S-LoRA: Serving Thousands of Concurrent LoRA Adapters** | https://arxiv.org/abs/2311.03285 | 多 adapter 统一服务 |
| **SGLang: Efficient Execution of Structured Language Model Programs** | https://arxiv.org/abs/2312.07104 | 结构化生成加速，RadixAttention |
| **Sarathi-Serve: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills** | https://arxiv.org/abs/2403.02310 | chunked prefill，解决 prefill-decode 干扰 |

### 分布式训练

| 论文 | arXiv | 核心贡献 |
|------|-------|---------|
| **Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism** | https://arxiv.org/abs/1909.08053 | 张量并行 + 流水线并行的工程实现 |
| **Reducing Activation Recomputation in Large Transformer Models (Megatron v2)** | https://arxiv.org/abs/2205.05198 | Selective Activation Recompute |
| **ZeRO: Memory Optimizations Toward Training Trillion Parameter Models** | https://arxiv.org/abs/1910.02054 | ZeRO 系列的基础论文 |
| **ZeRO-Infinity: Breaking the GPU Memory Wall** | https://arxiv.org/abs/2104.07857 | ZeRO-Infinity，利用 NVMe 存储 |
| **PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel** | https://arxiv.org/abs/2304.11277 | PyTorch 官方 FSDP 工程论文 |
| **Efficient Large Scale Language Modeling with Mixtures of Experts** | https://arxiv.org/abs/2112.10684 | MoE 并行训练工程 |

### 注意力机制优化

| 论文 | arXiv | 核心贡献 |
|------|-------|---------|
| **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness** | https://arxiv.org/abs/2205.14135 | 经典，IO 感知的注意力计算 |
| **FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning** | https://arxiv.org/abs/2307.08691 | 进一步提升 2×，并行度优化 |
| **FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision** | https://arxiv.org/abs/2407.08608 | Hopper 架构专项优化，H100 首选 |

### 量化与压缩

| 论文 | arXiv | 核心贡献 |
|------|-------|---------|
| **LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale** | https://arxiv.org/abs/2208.07339 | INT8 量化推理的开创性工作 |
| **GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers** | https://arxiv.org/abs/2210.17323 | PTQ 4-bit 量化 |
| **AWQ: Activation-aware Weight Quantization** | https://arxiv.org/abs/2306.00978 | 4-bit 量化，保护重要通道 |
| **QLoRA: Efficient Finetuning of Quantized LLMs** | https://arxiv.org/abs/2305.14314 | 4-bit 量化基础上微调，消费级 GPU 可跑 |

### 数据工程

| 论文 | arXiv | 核心贡献 |
|------|-------|---------|
| **CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data** | https://arxiv.org/abs/1911.00359 | 语言模型过滤预训练数据的方法论 |
| **The RefinedWeb Dataset for Falcon LLM: Outperforming Curated Corpora with Web Data** | https://arxiv.org/abs/2306.01116 | 网页数据质量比策划数据更好？ |
| **Dolma: An Open Corpus of Three Trillion Tokens** | https://arxiv.org/abs/2402.00159 | AI2 数据集构建详细报告 |

---

## 四、推荐课程

### 系统性学习

**Full Stack Deep Learning (FSDL)**
- 地址：https://fullstackdeeplearning.com/course/
- 特点：工程视角最全面的 ML 课程，涵盖训练、部署、监控
- 适合：有基础想系统学工程的工程师

**MLOps Zoomcamp（DataTalks.Club）**
- 地址：https://github.com/DataTalks-Club/mlops-zoomcamp
- 特点：免费，注重实操，覆盖完整 MLOps 栈
- 适合：想上手工程工具的初学者

**Andrej Karpathy: Neural Networks: Zero to Hero**
- 地址：https://karpathy.ai/zero-to-hero.html（YouTube 系列）
- 特点：从零实现 GPT，理解基础原理的最佳路径
- 适合：想深入理解原理的工程师

**HuggingFace NLP Course**
- 地址：https://huggingface.co/learn/nlp-course
- 特点：免费，实践为主，HuggingFace 全栈工具链
- 适合：刚入门 NLP 的工程师

### 进阶课程

| 课程 | 地址 | 特点 |
|------|------|------|
| **Stanford CS229M（Large Language Models）** | https://cs229m.stanford.edu | 理论 + 工程，Stanford 质量 |
| **Stanford CS324（Large Language Models）** | https://stanford-cs324.github.io/winter2022/ | LLM 系统设计视角 |
| **CMU 10-714 Deep Learning Systems** | https://dlsyscourse.org | 从零实现框架，理解底层 |
| **GPU 编程（CUDA Mode Lectures）** | https://github.com/cuda-mode/lectures | GPU 内核实现，适合深入优化方向 |
| **EfficientML（MIT 6.5940）** | https://hanlab.mit.edu/courses/2024-fall-65940 | 量化、剪枝、NAS 工程实践 |

---

## 五、值得关注的 X（Twitter）账号

### AI Infra 工程师 / 研究员

| 账号 | 身份 | 关注理由 |
|------|------|---------|
| `@karpathy` | Andrej Karpathy，前 OpenAI | LLM 工程实践权威，教学质量顶尖 |
| `@Tim_Dettmers` | bitsandbytes 作者 | 量化技术，GPU 选购 |
| `@HoHoHorace` | PyTorch 性能团队 | PyTorch 编译、性能优化 |
| `@cHHillee` | CUDA 内核工程师 | GPU 内核优化，Triton |
| `@tri_dao` | FlashAttention 作者 | Attention 优化，Together AI |
| `@nrehiew_` | NVIDIA GPU 架构 | GPU 硬件深度 |
| `@voooooogel` | Zhuohan Li，vLLM 核心 | 推理系统架构 |
| `@lmsysorg` | Berkeley Sky Lab | ChatBot Arena，推理优化 |

### 研究方向 + 工程兼顾

| 账号 | 身份 | 关注理由 |
|------|------|---------|
| `@lilianweng` | Lilian Weng，OpenAI | 博客同步，研究解读 |
| `@chipro` | Chip Huyen | MLOps 实践，系统设计 |
| `@rasbt` | Sebastian Raschka | LLM 实践教学 |
| `@jeremyphoward` | fast.ai 创始人 | 实用 AI 工程 |
| `@ylecun` | Yann LeCun，Meta | LeCun 对行业的看法 |
| `@suchenzang` | Together AI 联创 | 开源 LLM 训练 |

### 公司/组织账号

| 账号 | 关注理由 |
|------|---------|
| `@huggingface` | 最新开源工具第一手信息 |
| `@AnthropicAI` | Claude 系统设计，alignment 研究 |
| `@MistralAI` | 高效模型架构 |
| `@togethercompute` | 开源 LLM 训练和服务 |
| `@NVIDIAAIDev` | CUDA 生态，工具链 |
| `@PyTorch` | PyTorch 官方更新 |

---

## 六、求职参考

### 大厂 AI Infra 岗位 JD 分析

**Google DeepMind / Google Research**
```
典型 JD 要求：
✦ TPU 编程经验（XLA、JAX）
✦ 大规模分布式训练（数千 TPU）
✦ C++/CUDA kernel 开发经验
✦ 熟悉 Borg/Kubernetes 集群管理
✦ ML 系统设计（训练/推理管道）

加分项：
- 顶会论文（NeurIPS/ICML/OSDI/SOSP）
- TPU 相关开源贡献
- 熟悉 Flax/T5X 框架
```

**OpenAI**
```
典型 JD 要求：
✦ 大规模 GPU 训练（数千 H100）
✦ 分布式系统工程（Megatron 级别）
✦ CUDA/Triton 性能优化
✦ 容错和弹性训练系统设计
✦ 推理服务高并发架构

加分项：
- 有训练 GPT-4 级别模型经验
- 熟悉 Triton 内核开发
- NCCL/网络优化经验
```

**字节跳动（豆包 / 火山引擎）**
```
典型 JD 要求：
✦ PyTorch/DeepSpeed/Megatron 实战经验
✦ 大规模 GPU 集群调优（NCCL 调优）
✦ 推理服务系统设计（vLLM/TensorRT-LLM）
✦ K8s + GPU 调度系统
✦ 数据管道（Spark/Ray）

加分项：
- 有万卡训练经验
- 熟悉 AI 编译器（TVM/MLIR）
- 发表相关技术论文
```

**百度飞桨 / 文心**
```
典型 JD 要求：
✦ 大规模分布式训练框架（PaddlePaddle/PyTorch）
✦ 自定义算子开发（CUDA/昆仑芯）
✦ 国产 AI 芯片适配经验
✦ 模型部署（Paddle Inference/FastDeploy）

加分项：
- 昆仑芯/昇腾 适配经验
- 框架性能优化贡献
```

### 面试高频考点

**分布式训练**
```
必考：
□ DDP/FSDP/ZeRO 的显存分布和通信开销
□ 给定模型大小和 GPU 内存，设计并行策略
□ NCCL AllReduce/AllGather 的工作原理
□ gradient checkpointing 的权衡
□ 混合精度训练（BF16/FP16）的细节

进阶：
□ 3D 并行的 micro-batch pipeline 调度
□ ZeRO-Infinity 如何使用 NVMe
□ 消除训练 bubble 的 interleaved pipeline 策略
```

**推理优化**
```
必考：
□ PagedAttention 的工作原理和优势
□ continuous batching vs static batching
□ KV Cache 的内存管理
□ 量化（INT8/INT4）的精度损失来源
□ 给定 SLA，设计推理服务架构（TTFT/TPS 目标）

进阶：
□ speculative decoding 原理和适用场景
□ attention 的 flashattention IO 分析
□ tensor parallel 下的通信隐藏
□ chunked prefill 解决的问题
```

**系统设计**
```
高频题：
□ 设计一个支持 1000 QPS 的 LLM 推理服务
□ 设计一个大规模模型训练平台（调度、容错、监控）
□ 如何降低推理延迟至 P99 < 500ms？
□ 训练过程中如何处理节点故障？
□ 设计一个数据处理管道处理 10TB 文本

答题框架：
需求分析 → 容量估算 → 高层设计 → 深入细节 → 权衡讨论
```

**CUDA/GPU 编程**
```
中高频（视岗位深浅）：
□ CUDA 内存层级（Global/Shared/Register）
□ warp 和 thread block 的关系
□ memory coalescing 和 bank conflict
□ FlashAttention 为什么快（IO 分析）
□ Triton 内核 vs CUDA 内核的区别
```

### 薪资参考区间

> **注意**：以下数据为 2024-2025 年市场估算，仅供参考，实际薪资受公司规模、地点、个人谈判影响较大。

**国内（北京/上海/深圳）**

| 级别 | 经验 | Base 月薪（税前） |
|------|------|-----------------|
| 初级 AI Infra | 0-2年 | 25K-40K |
| 中级 AI Infra | 2-5年 | 40K-70K |
| 高级 AI Infra | 5-8年 | 70K-120K |
| Staff/Expert | 8年+ | 120K-200K+ |

> 大厂（字节/百度/阿里）通常有股票，年总包 = Base × 14-16 + 股票

**海外（湾区）**

| 级别 | 经验 | 年总包（USD） |
|------|------|-------------|
| L4/SWE II | 2-4年 | $250K-$400K |
| L5/Senior | 4-8年 | $400K-$600K |
| L6/Staff | 8年+ | $600K-$1M+ |
| L7/Principal | 10年+ | $1M+ |

> OpenAI/Anthropic 等 AI 公司薪资比 Google/Meta 高 20-50%，但股票变现风险更大

### 如何准备

```
3-6 个月准备时间线：

月 1-2：
- 重新刷 LeetCode（中等题为主，AI 公司考算法不多但有）
- 系统复习分布式训练原理（看论文）
- 搭建一个端到端项目（来自本书第七章）

月 3-4：
- 系统设计练习（参考 AI 系统设计题库）
- 读 vLLM/DeepSpeed 源码（能讲清楚核心实现）
- 准备 2-3 个有亮点的项目故事

月 5-6：
- 模拟面试（找同学互练）
- 优化 GitHub 项目，写技术博客
- 投简历，收集面试题
```

---

## 七、快速查阅索引

### 按需求查工具

| 我需要... | 用这个 |
|----------|-------|
| 快速部署推理服务 | vLLM + Docker |
| 最快的推理性能 | TensorRT-LLM |
| 多卡训练大模型 | DeepSpeed ZeRO-3 |
| 显存不够做 SFT | QLoRA (bitsandbytes + PEFT) |
| 处理预训练数据 | datatrove |
| 实验追踪 | W&B 或 MLflow |
| K8s 上的推理服务 | KServe |
| 训练任务编排 | Ray Train 或 Kubeflow |
| CI/CD 训练流水线 | Argo Workflows + GitHub Actions |
| GPU 集群监控 | DCGM Exporter + Prometheus + Grafana |
| 快速 SFT 工具 | Axolotl 或 LLaMA-Factory |

### 按场景查论文

| 我在解决... | 读这篇 |
|-----------|-------|
| 推理太慢（throughput） | vLLM (PagedAttention) |
| 推理延迟高（latency） | Sarathi-Serve, SGLang |
| 训练 OOM | ZeRO / FSDP / gradient checkpointing |
| Attention 慢 | FlashAttention 2/3 |
| 模型太大无法部署 | QLoRA, GPTQ, AWQ |
| 数据质量差 | CCNet, FineWeb |
