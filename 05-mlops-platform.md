# MLOps & AI 平台工程

> 实验追踪、任务编排、模型管理、监控告警——让 AI 系统可观测、可重现、可持续

---

## 🗺️ MLOps 平台全景

```
代码提交（Git Push）
    │
    ▼
[CI/CD 触发]──────────────────────────────┐
    │  GitHub Actions / Jenkins            │
    ▼                                      │
[数据版本检查]                             │
    │  DVC / Delta Lake                    │
    ▼                                      │
[训练任务编排]                             │
    │  Ray Train / Kubeflow / Argo         ▼
    ▼                               [模型注册表]
[实验追踪]                          MLflow Registry
    │  W&B / MLflow / TensorBoard          │
    ▼                                      │
[自动评测门控]─── FAIL ──────────────────►│
    │  MMLU / MT-Bench / custom            │  PASS
    ▼                                      ▼
[模型部署]◄──────────────────────[人工审核（可选）]
    │  KServe / BentoML / Seldon
    ▼
[线上监控]
    │  DCGM + Prometheus + Grafana
    ▼
持续改进循环
```

---

## 一、实验追踪 🟢

### 工具对比

| 特性 | **W&B** | **MLflow** | **TensorBoard** |
|------|---------|-----------|----------------|
| 托管云服务 | ✅（收费） | 需自建 | ❌ |
| 自托管 | ✅ | ✅（轻量） | ✅ |
| Artifact 管理 | ✅⭐ | ✅ | ❌ |
| 模型注册表 | ✅ | ✅⭐ | ❌ |
| 超参搜索 | ✅（Sweep） | ✅（Optuna 集成） | ❌ |
| 分布式训练支持 | ✅ | ✅ | 部分 |
| 团队协作 | ✅⭐ | ✅ | ❌ |
| 开源免费 | 社区版免费 | ✅ Apache-2.0 | ✅ |
| LLM 专项功能 | ✅（Prompts/Traces） | 部分 | ❌ |
| **推荐场景** | 团队 & 研究 | 企业自建 | 快速调试 |

### W&B 接入示例

```bash
pip install wandb
wandb login  # 交互式登录
# 官方文档：https://docs.wandb.ai
```

```python
import wandb
import torch
from transformers import Trainer, TrainingArguments

# 初始化实验
run = wandb.init(
    project="llm-sft",
    name="llama3-8b-v1",
    tags=["sft", "llama3", "production"],
    config={
        "model": "meta-llama/Meta-Llama-3-8B",
        "learning_rate": 2e-5,
        "batch_size": 32,
        "max_length": 4096,
        "num_epochs": 3,
        "deepspeed_stage": 3,
    },
    # 恢复中断的实验
    resume="allow",
    id="your-run-id",
)

# 记录训练指标（手动方式）
for step, batch in enumerate(dataloader):
    loss = model(batch)
    
    wandb.log({
        "train/loss": loss.item(),
        "train/learning_rate": scheduler.get_last_lr()[0],
        "train/tokens_per_second": calculate_tps(),
        "gpu/memory_allocated": torch.cuda.memory_allocated() / 1e9,
        "gpu/memory_reserved": torch.cuda.memory_reserved() / 1e9,
    }, step=step)

# HuggingFace Trainer 自动集成
training_args = TrainingArguments(
    output_dir="./output",
    report_to="wandb",       # 自动上报到 W&B
    logging_steps=10,
    run_name="llama3-8b-v1",
)
trainer = Trainer(
    model=model,
    args=training_args,
    ...
)
trainer.train()
```

### W&B Artifact 管理

```python
# 上传数据集 Artifact
with wandb.init(project="llm-sft") as run:
    artifact = wandb.Artifact(
        name="sft-dataset-v2",
        type="dataset",
        description="ShareGPT format SFT data, 100K samples",
        metadata={"source": "open-hermes", "size": 100_000},
    )
    artifact.add_dir("./data/sft/")
    run.log_artifact(artifact)

# 下载并使用 Artifact
with wandb.init(project="llm-sft") as run:
    artifact = run.use_artifact("sft-dataset-v2:latest")
    data_dir = artifact.download()
    # data_dir 是本地缓存路径

# 上传模型 Artifact
model_artifact = wandb.Artifact(
    name="llama3-8b-sft",
    type="model",
    metadata={"eval_mmlu": 0.72, "checkpoint_step": 5000},
)
model_artifact.add_dir("./checkpoints/step-5000/")
run.log_artifact(model_artifact)
```

### MLflow 接入示例

```bash
pip install mlflow
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./artifacts --port 5000
# 官方文档：https://mlflow.org/docs/latest/index.html
```

```python
import mlflow
import mlflow.pytorch

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("llm-training")

with mlflow.start_run(run_name="llama3-8b-v1"):
    # 记录参数
    mlflow.log_params({
        "model": "llama3-8b",
        "learning_rate": 2e-5,
        "batch_size": 32,
    })
    
    # 记录指标
    for step, loss in enumerate(training_losses):
        mlflow.log_metric("train_loss", loss, step=step)
    
    # 记录模型
    mlflow.pytorch.log_model(model, "model")
    
    # 记录任意文件
    mlflow.log_artifact("config/deepspeed_config.json")
    mlflow.log_artifact("metrics/eval_results.json")
```

---

## 二、训练任务编排 🟡

### 2.1 Ray Train

```bash
pip install "ray[train]"
# 官方文档：https://docs.ray.io/en/latest/train/train.html
```

```python
import ray
from ray import train
from ray.train.torch import TorchTrainer
from ray.train import ScalingConfig, RunConfig, CheckpointConfig

def train_func(config: dict):
    """每个 worker 执行的训练函数"""
    import torch
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments
    
    # Ray Train 自动处理分布式初始化
    model = AutoModelForCausalLM.from_pretrained(config["model_name"])
    
    training_args = TrainingArguments(
        output_dir=train.get_context().get_trial_dir(),
        learning_rate=config["lr"],
        per_device_train_batch_size=config["batch_size"],
        num_train_epochs=config["epochs"],
    )
    
    trainer = Trainer(model=model, args=training_args, ...)
    trainer.train()
    
    # 保存最终 checkpoint
    train.report({"loss": trainer.state.log_history[-1]["loss"]})

# 启动分布式训练
trainer = TorchTrainer(
    train_loop_per_worker=train_func,
    train_loop_config={
        "model_name": "meta-llama/Meta-Llama-3-8B",
        "lr": 2e-5,
        "batch_size": 4,
        "epochs": 3,
    },
    scaling_config=ScalingConfig(
        num_workers=8,           # GPU 数量
        use_gpu=True,
        resources_per_worker={"GPU": 1, "CPU": 8},
    ),
    run_config=RunConfig(
        name="llama3-sft-run",
        storage_path="s3://bucket/ray-results/",
        checkpoint_config=CheckpointConfig(
            num_to_keep=3,
            checkpoint_score_attribute="loss",
            checkpoint_score_order="min",
        ),
    ),
)

result = trainer.fit()
print(f"Best checkpoint: {result.best_checkpoints[0]}")
```

### 2.2 Kubeflow Training Operator

```bash
# 安装 Training Operator
kubectl apply -k "github.com/kubeflow/training-operator/manifests/overlays/standalone?ref=v1.7.0"
# 官方文档：https://www.kubeflow.org/docs/components/training/
```

```yaml
# pytorch-job.yaml
apiVersion: kubeflow.org/v1
kind: PyTorchJob
metadata:
  name: llama3-sft-job
  namespace: kubeflow
spec:
  pytorchReplicaSpecs:
    Master:
      replicas: 1
      restartPolicy: OnFailure
      template:
        metadata:
          annotations:
            sidecar.istio.io/inject: "false"
        spec:
          containers:
            - name: pytorch
              image: nvcr.io/nvidia/pytorch:24.01-py3
              imagePullPolicy: IfNotPresent
              command:
                - torchrun
                - --nproc_per_node=8
                - train.py
                - --config=configs/llama3_sft.yaml
              resources:
                limits:
                  nvidia.com/gpu: "8"
                  memory: "256Gi"
                requests:
                  nvidia.com/gpu: "8"
                  memory: "128Gi"
              env:
                - name: NCCL_DEBUG
                  value: "INFO"
                - name: NCCL_SOCKET_IFNAME
                  value: "eth0"
              volumeMounts:
                - name: model-storage
                  mountPath: /models
                - name: dataset
                  mountPath: /data
          volumes:
            - name: model-storage
              persistentVolumeClaim:
                claimName: model-pvc
            - name: dataset
              persistentVolumeClaim:
                claimName: dataset-pvc
    Worker:
      replicas: 3  # 共 4 节点 × 8 GPU = 32 GPU
      restartPolicy: OnFailure
      template:
        spec:
          containers:
            - name: pytorch
              image: nvcr.io/nvidia/pytorch:24.01-py3
              command:
                - torchrun
                - --nproc_per_node=8
                - train.py
              resources:
                limits:
                  nvidia.com/gpu: "8"
```

```bash
# 提交任务
kubectl apply -f pytorch-job.yaml

# 查看状态
kubectl get pytorchjob -n kubeflow
kubectl logs -n kubeflow llama3-sft-job-master-0 -f

# 删除任务
kubectl delete pytorchjob llama3-sft-job -n kubeflow
```

### 2.3 Argo Workflows 训练流水线

```bash
# 安装 Argo Workflows
kubectl apply -n argo -f https://github.com/argoproj/argo-workflows/releases/latest/download/install.yaml
# 官方文档：https://argoproj.github.io/argo-workflows/
```

```yaml
# training-workflow.yaml
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: llm-training-pipeline-
spec:
  entrypoint: training-dag
  arguments:
    parameters:
      - name: model-name
        value: "meta-llama/Meta-Llama-3-8B"
      - name: dataset-version
        value: "v2.1"

  templates:
    - name: training-dag
      dag:
        tasks:
          - name: prepare-data
            template: data-prep
            arguments:
              parameters:
                - name: dataset-version
                  value: "{{workflow.parameters.dataset-version}}"

          - name: train-model
            template: train
            dependencies: [prepare-data]
            arguments:
              parameters:
                - name: model-name
                  value: "{{workflow.parameters.model-name}}"
                - name: data-path
                  value: "{{tasks.prepare-data.outputs.parameters.output-path}}"

          - name: evaluate-model
            template: evaluate
            dependencies: [train-model]
            arguments:
              parameters:
                - name: checkpoint-path
                  value: "{{tasks.train-model.outputs.parameters.checkpoint-path}}"

          - name: register-model
            template: register
            dependencies: [evaluate-model]
            when: "{{tasks.evaluate-model.outputs.parameters.passed}} == true"

    - name: data-prep
      inputs:
        parameters:
          - name: dataset-version
      container:
        image: myrepo/data-prep:latest
        command: [python, prepare_data.py]
        args:
          - "--version={{inputs.parameters.dataset-version}}"
          - "--output=/data/prepared/"
        resources:
          requests:
            memory: "32Gi"
            cpu: "16"
      outputs:
        parameters:
          - name: output-path
            valueFrom:
              path: /tmp/output-path.txt

    - name: train
      inputs:
        parameters:
          - name: model-name
          - name: data-path
      resource:
        action: create
        manifest: |
          apiVersion: kubeflow.org/v1
          kind: PyTorchJob
          # ... (同上面的 PyTorchJob 配置)
      outputs:
        parameters:
          - name: checkpoint-path
            valueFrom:
              jqFilter: ".status.conditions[0].message"

    - name: evaluate
      inputs:
        parameters:
          - name: checkpoint-path
      container:
        image: myrepo/eval:latest
        command: [python, run_eval.py]
        args:
          - "--checkpoint={{inputs.parameters.checkpoint-path}}"
          - "--benchmarks=mmlu,mt_bench"
        resources:
          limits:
            nvidia.com/gpu: "1"
      outputs:
        parameters:
          - name: passed
            valueFrom:
              path: /tmp/eval_passed.txt

    - name: register
      inputs:
        parameters:
          - name: checkpoint-path
      container:
        image: myrepo/mlflow-client:latest
        command: [python, register_model.py]
        args:
          - "--checkpoint={{inputs.parameters.checkpoint-path}}"
          - "--mlflow-uri=http://mlflow-server:5000"
```

---

## 三、模型注册表 🟡

### MLflow Model Registry 工作流

```python
import mlflow
from mlflow.tracking import MlflowClient

client = MlflowClient(tracking_uri="http://mlflow-server:5000")

# 注册模型
model_uri = f"runs:/{run_id}/model"
mv = mlflow.register_model(model_uri, "llama3-sft")
print(f"Model version: {mv.version}")

# 版本状态迁移
# Staging（测试中）→ Production（生产）→ Archived（归档）

# 推到 Staging
client.transition_model_version_stage(
    name="llama3-sft",
    version=mv.version,
    stage="Staging",
    archive_existing_versions=False,
)

# 评测通过后推到 Production
client.transition_model_version_stage(
    name="llama3-sft",
    version=mv.version,
    stage="Production",
    archive_existing_versions=True,  # 自动归档旧版本
)

# 添加描述
client.update_model_version(
    name="llama3-sft",
    version=mv.version,
    description="MMLU: 72.3%, MT-Bench: 7.8/10. Trained on 100K SFT samples.",
)

# 添加 tag
client.set_model_version_tag(
    name="llama3-sft",
    version=mv.version,
    key="eval.mmlu",
    value="72.3",
)

# 获取生产模型
production_model = client.get_latest_versions("llama3-sft", stages=["Production"])
model_uri = f"models:/llama3-sft/Production"
loaded_model = mlflow.pytorch.load_model(model_uri)
```

### 版本状态机

```
None（刚注册）
    │
    ▼
Staging（测试/验证中）
    │           │
    ▼           ▼
Production   Archived
（对外服务）  （已废弃）
    │
    ▼
Archived
```

---

## 四、Serving 平台 🟡

### 工具对比

| 特性 | **BentoML** | **KServe** | **Seldon Core** |
|------|------------|-----------|----------------|
| 部署复杂度 | 低 | 中 | 高 |
| K8s 依赖 | 可选 | 必须 | 必须 |
| 多框架支持 | ✅ | ✅ | ✅ |
| AutoScaling | ✅ | ✅（HPA/KEDA） | ✅ |
| GPU 支持 | ✅ | ✅ | ✅ |
| Canary 发布 | ✅ | ✅ | ✅ |
| A/B 测试 | ✅ | ✅ | ✅⭐ |
| 监控集成 | ✅ | ✅ | ✅ |
| LLM 专项优化 | 有（via vLLM） | 有（ModelMesh） | 有 |
| **推荐场景** | 快速上线 | 标准 K8s 生产 | 复杂 ML 平台 |

### KServe InferenceService 示例

```bash
# 安装 KServe
kubectl apply -f https://github.com/kserve/kserve/releases/latest/download/kserve.yaml
# 官方文档：https://kserve.github.io/website/
```

```yaml
# vllm-inference-service.yaml
apiVersion: serving.kserve.io/v1alpha1
kind: ClusterServingRuntime
metadata:
  name: vllm-runtime
spec:
  annotations:
    prometheus.kserve.io/port: "8080"
    prometheus.kserve.io/path: "/metrics"
  supportedModelFormats:
    - name: pytorch
      version: "2"
      autoSelect: true
  containers:
    - name: kserve-container
      image: vllm/vllm-openai:latest
      command: ["python", "-m", "vllm.entrypoints.openai.api_server"]
      args:
        - "--model=/mnt/models"
        - "--tensor-parallel-size=4"
        - "--max-model-len=8192"
        - "--port=8080"
      resources:
        limits:
          nvidia.com/gpu: "4"
          memory: "80Gi"
        requests:
          nvidia.com/gpu: "4"
          memory: "40Gi"
      volumeMounts:
        - name: shm
          mountPath: /dev/shm
  volumes:
    - name: shm
      emptyDir:
        medium: Memory
        sizeLimit: 2Gi
---
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: llama3-8b-service
  namespace: default
  annotations:
    serving.kserve.io/enable-prometheus-scraping: "true"
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 5
    scaleTarget: 80       # 目标并发数（触发扩容阈值）
    scaleMetric: concurrency
    model:
      modelFormat:
        name: pytorch
      runtime: vllm-runtime
      storageUri: "s3://mybucket/models/llama3-8b/"
      resources:
        limits:
          nvidia.com/gpu: "4"
```

```bash
# 部署
kubectl apply -f vllm-inference-service.yaml

# 查看状态
kubectl get inferenceservice llama3-8b-service

# 测试
INGRESS_HOST=$(kubectl get po -l istio=ingressgateway -n istio-system -o jsonpath='{.items[0].status.hostIP}')
curl -X POST "http://${INGRESS_HOST}/v1/models/llama3-8b-service/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello, world!", "max_tokens": 100}'
```

---

## 五、CI/CD for ML 🟡

### GitHub Actions 触发训练

```yaml
# .github/workflows/train-and-deploy.yml
name: LLM Training Pipeline

on:
  push:
    branches: [main]
    paths:
      - 'configs/**.yaml'
      - 'data/version.txt'     # 数据版本变更时触发
  workflow_dispatch:           # 手动触发
    inputs:
      model_name:
        description: 'Model to train'
        default: 'meta-llama/Meta-Llama-3-8B'
      epochs:
        description: 'Number of training epochs'
        default: '3'

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Validate config
        run: python scripts/validate_config.py

  trigger-training:
    needs: validate
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Submit Argo Workflow
        env:
          ARGO_TOKEN: ${{ secrets.ARGO_TOKEN }}
        run: |
          argo submit training-workflow.yaml \
            --server https://argo.internal.company.com \
            --token $ARGO_TOKEN \
            -p model-name="${{ github.event.inputs.model_name || 'meta-llama/Meta-Llama-3-8B' }}" \
            -p dataset-version="$(cat data/version.txt)" \
            --wait \
            --log

      - name: Get workflow result
        run: |
          RESULT=$(argo get @latest --output json | jq -r '.status.phase')
          if [ "$RESULT" != "Succeeded" ]; then
            echo "Training failed!"
            exit 1
          fi

  evaluate-and-deploy:
    needs: trigger-training
    runs-on: ubuntu-latest
    steps:
      - name: Run evaluation gate
        env:
          MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_URI }}
        run: |
          python scripts/eval_gate.py \
            --min-mmlu 0.70 \
            --min-mt-bench 7.5

      - name: Deploy to staging
        if: success()
        run: |
          kubectl apply -f k8s/inference-service-staging.yaml
          kubectl rollout status deployment/llm-staging --timeout=5m

      - name: Notify team
        uses: slackapi/slack-github-action@v1
        with:
          payload: |
            {"text": "✅ Model deployed to staging! MMLU: ${{ env.MMLU_SCORE }}"}
```

### 模型评测门控

```python
# scripts/eval_gate.py
import argparse
import mlflow
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-mmlu", type=float, default=0.70)
    parser.add_argument("--min-mt-bench", type=float, default=7.5)
    args = parser.parse_args()
    
    client = mlflow.MlflowClient()
    
    # 获取最新 Staging 模型的评测结果
    versions = client.get_latest_versions("llama3-sft", stages=["Staging"])
    if not versions:
        print("No staging model found!")
        sys.exit(1)
    
    latest = versions[0]
    tags = {t.key: t.value for t in client.get_model_version(latest.name, latest.version).tags}
    
    mmlu_score = float(tags.get("eval.mmlu", 0))
    mt_bench_score = float(tags.get("eval.mt_bench", 0))
    
    print(f"MMLU: {mmlu_score:.3f} (threshold: {args.min_mmlu})")
    print(f"MT-Bench: {mt_bench_score:.1f} (threshold: {args.min_mt_bench})")
    
    # 写入 GitHub Actions 环境变量
    with open(os.environ["GITHUB_ENV"], "a") as f:
        f.write(f"MMLU_SCORE={mmlu_score:.3f}\n")
        f.write(f"MT_BENCH_SCORE={mt_bench_score:.1f}\n")
    
    if mmlu_score < args.min_mmlu:
        print(f"❌ MMLU score {mmlu_score:.3f} below threshold {args.min_mmlu}")
        sys.exit(1)
    
    if mt_bench_score < args.min_mt_bench:
        print(f"❌ MT-Bench score {mt_bench_score:.1f} below threshold {args.min_mt_bench}")
        sys.exit(1)
    
    print("✅ All evaluation gates passed!")
    
    # 推到 Production
    client.transition_model_version_stage(
        name="llama3-sft",
        version=latest.version,
        stage="Production",
        archive_existing_versions=True,
    )

if __name__ == "__main__":
    main()
```

---

## 六、GPU 集群监控 🟡

### DCGM Exporter 部署

```bash
# 官方文档：https://github.com/NVIDIA/dcgm-exporter

# 以 DaemonSet 方式部署（每个 GPU 节点都需要）
helm repo add gpu-helm-charts https://nvidia.github.io/dcgm-exporter/helm-charts
helm repo update

helm install --generate-name gpu-helm-charts/dcgm-exporter \
  --set serviceMonitor.enabled=true \
  --set serviceMonitor.namespace=monitoring
```

```yaml
# prometheus-gpu-rules.yaml
apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata:
  name: gpu-monitoring-rules
  namespace: monitoring
spec:
  groups:
    - name: gpu.rules
      interval: 30s
      rules:
        # GPU 利用率
        - record: gpu:utilization:avg5m
          expr: avg_over_time(DCGM_FI_DEV_GPU_UTIL[5m])
        
        # 显存使用率
        - record: gpu:memory_usage_percent
          expr: |
            DCGM_FI_DEV_FB_USED / (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE) * 100
        
        # 训练 hang 检测（5分钟内 GPU 利用率持续低于 5%）
        - alert: TrainingHangDetected
          expr: |
            avg_over_time(DCGM_FI_DEV_GPU_UTIL[5m]) < 5
            AND on(pod) kube_pod_labels{label_training_job="true"}
          for: 5m
          labels:
            severity: critical
          annotations:
            summary: "Training job {{ $labels.pod }} appears to be hanging"
            description: "GPU utilization < 5% for 5+ minutes on training pod"
        
        # NCCL 通信告警（带宽低于预期）
        - alert: NCCLBandwidthLow
          expr: DCGM_FI_PROF_NVLINK_TX_BYTES < 1e9  # 低于 1 GB/s
          for: 2m
          labels:
            severity: warning
          annotations:
            summary: "NVLink bandwidth abnormally low on {{ $labels.gpu }}"
```

### 关键监控指标

```bash
# 查看 GPU 实时状态
nvidia-smi dmon -s u  # GPU 利用率 + 显存
nvidia-smi dmon -s p  # 功耗 + 温度

# 查看 NVLink 带宽
nvidia-smi nvlink --status
nvidia-smi nvlink -g 0  # GPU 0 的 NVLink 连接

# NCCL 带宽测试（诊断通信问题）
/usr/local/bin/nccl-tests/build/all_reduce_perf \
    -b 1G -e 1G -f 2 -g 8  # 测试 8 卡 AllReduce 带宽
```

### Grafana Dashboard 关键面板

| 面板 | 查询表达式 | 告警阈值 |
|------|-----------|---------|
| **GPU 利用率** | `avg(DCGM_FI_DEV_GPU_UTIL)` | < 80% 警告 |
| **显存使用率** | `gpu:memory_usage_percent` | > 95% 警告 |
| **训练吞吐量** | `rate(training_tokens_processed[1m])` | 依模型定 |
| **NCCL 带宽** | `DCGM_FI_PROF_NVLINK_TX_BYTES` | < 50GB/s 警告 |
| **功耗** | `DCGM_FI_DEV_POWER_USAGE` | > TDP 告警 |
| **温度** | `DCGM_FI_DEV_GPU_TEMP` | > 85°C 告警 |

---

## 七、成本优化 🟡

### Spot 实例抢占处理

```python
import signal
import os
import time
from pathlib import Path

class SpotInterruptHandler:
    """处理 AWS Spot 实例抢占信号（通常提前 2 分钟发送）"""
    
    def __init__(self, trainer, checkpoint_dir: str):
        self.trainer = trainer
        self.checkpoint_dir = Path(checkpoint_dir)
        self.interrupted = False
        
        # AWS Spot 实例通过 SIGTERM 通知
        signal.signal(signal.SIGTERM, self._handle_interrupt)
        
        # 也可以轮询实例元数据（更可靠）
        self._start_metadata_polling()
    
    def _handle_interrupt(self, signum, frame):
        print("⚠️  Spot interruption received! Saving checkpoint...")
        self.interrupted = True
        self._emergency_save()
    
    def _emergency_save(self):
        """紧急保存 checkpoint（需在 2 分钟内完成）"""
        save_path = self.checkpoint_dir / f"emergency-step-{self.trainer.state.global_step}"
        self.trainer.save_model(str(save_path))
        
        # 记录断点信息
        with open(self.checkpoint_dir / "last_checkpoint.txt", "w") as f:
            f.write(str(save_path))
        
        print(f"✅ Emergency checkpoint saved to {save_path}")
    
    def _start_metadata_polling(self):
        """轮询 AWS EC2 实例元数据，检测抢占通知"""
        import threading
        
        def poll():
            import urllib.request
            while not self.interrupted:
                try:
                    # AWS Spot 实例的抢占通知
                    response = urllib.request.urlopen(
                        "http://169.254.169.254/latest/meta-data/spot/interruption-notice",
                        timeout=1,
                    )
                    if response.status == 200:
                        self._handle_interrupt(None, None)
                        break
                except:
                    pass
                time.sleep(5)
        
        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
```

### Checkpoint 策略

```python
# HuggingFace Trainer checkpoint 配置
from transformers import TrainingArguments

training_args = TrainingArguments(
    # 基础 checkpoint
    output_dir="./checkpoints",
    save_strategy="steps",
    save_steps=500,
    save_total_limit=3,          # 只保留最近 3 个
    
    # 最佳模型
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    
    # 断点续训
    resume_from_checkpoint=True,  # 自动检测最新 checkpoint
)

# 手动断点续训
trainer.train(
    resume_from_checkpoint="./checkpoints/checkpoint-2000"
)

# 智能 checkpoint（只保存重要节点）
class SmartCheckpointCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, metrics, **kwargs):
        # 只在 eval loss 创新低时额外保存
        current_loss = metrics.get("eval_loss", float("inf"))
        if not hasattr(self, "best_loss") or current_loss < self.best_loss:
            self.best_loss = current_loss
            trainer.save_model(f"./best_model_step_{state.global_step}")
```

### GPU 利用率提升技巧

```python
# 1. 梯度累积（小 batch size 模拟大 batch）
training_args = TrainingArguments(
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,  # 等效 batch_size=32
)

# 2. Flash Attention（减少显存，提高速度）
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Meta-Llama-3-8B",
    attn_implementation="flash_attention_2",  # 需要 flash-attn 包
    torch_dtype=torch.bfloat16,
)

# 3. 数据加载不成为瓶颈（DataLoader 优化）
from torch.utils.data import DataLoader
dataloader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=8,          # CPU worker 数量
    pin_memory=True,        # 锁页内存，加速 H2D 传输
    prefetch_factor=4,      # 预取因子
    persistent_workers=True, # 保持 worker 进程
)

# 4. 使用 torch.compile（PyTorch 2.0+）
model = torch.compile(model, mode="reduce-overhead")
```

---

## 八、大厂 MLOps 平台参考 🔴

### Uber Michelangelo

```
架构特点：
├── 统一特征存储（Feature Store）
│   ├── 在线特征：Redis（低延迟）
│   └── 离线特征：Hive/Spark
├── 训练平台
│   ├── 基于 YARN 调度（后迁移到 K8s）
│   └── 统一模型配置（HOCON 格式）
├── 模型服务
│   ├── 统一 RPC 接口
│   └── 蓝绿发布
└── 监控
    ├── 模型性能实时监控
    └── 数据分布偏移检测（Data Drift）

核心理念：标准化（训练/服务接口统一），降低重复工作
参考论文：https://www.uber.com/blog/michelangelo-machine-learning-platform/
```

### Meta FBLearner Flow

```
架构特点：
├── 工作流编排（类 Airflow DAG）
├── 统一模型存储（FBLearner Model Store）
├── 自动超参搜索（BOHB）
├── 实验追踪（内部 Manifold）
└── 特征工程（FBLearner Feature Store）

规模：每天数千次训练任务，支持数百个 ML 团队
核心理念：复用（跨团队共享 feature、workflow）
参考：https://engineering.fb.com/2016/05/09/core-data/introducing-fblearner-flow-facebook-s-ai-backbone/
```

### Google Vizier（超参优化服务）

```
架构特点：
├── 黑盒优化服务（对算法透明）
├── 支持多种算法：GP-Bandit、进化算法、网格搜索
├── 支持并行评估（批量 trial）
├── 早停（Early Stopping）
└── 迁移学习（利用历史实验）

开源版本：OSS Vizier（Google 开源）
链接：https://github.com/google/vizier

使用示例（Python Client）：
from vizier.service import clients
study = clients.load_or_create_study(
    study_config=StudyConfig(
        metric_information=[MetricInformation(name='accuracy', goal=ObjectiveMetricGoal.MAXIMIZE)],
        search_space=SearchSpace(root=SearchSpaceSelector().add_float_param('lr', 1e-5, 1e-2, scale_type=ScaleType.LOG)),
    )
)
```

---

## 参考资源

| 资源 | 链接 |
|------|------|
| W&B 官方文档 | https://docs.wandb.ai |
| MLflow 文档 | https://mlflow.org/docs/latest/ |
| Ray Train | https://docs.ray.io/en/latest/train/train.html |
| Kubeflow Training Operator | https://www.kubeflow.org/docs/components/training/ |
| Argo Workflows | https://argoproj.github.io/argo-workflows/ |
| KServe | https://kserve.github.io/website/ |
| DCGM Exporter | https://github.com/NVIDIA/dcgm-exporter |
| BentoML | https://docs.bentoml.com |
| Seldon Core | https://docs.seldon.io/projects/seldon-core/ |
| Uber Michelangelo 论文 | https://www.uber.com/blog/michelangelo-machine-learning-platform/ |
