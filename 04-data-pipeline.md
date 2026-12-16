# 数据工程与训练数据管道

> 从原始网页到可训练的 token 序列——LLM 数据工程全链路实践

---

## 🗺️ 数据管道全景

```
互联网原始数据
    │
    ▼
[网络爬取 / 公开数据集]
    │  Common Crawl / C4 / RedPajama / The Pile
    ▼
[文本提取]
    │  trafilatura / resiliparse / jusText
    ▼
[语言识别]
    │  fastText langdetect
    ▼
[质量过滤]
    │  困惑度过滤（KenLM）/ 规则过滤 / 分类器过滤
    ▼
[去重]
    │  MinHash LSH（模糊去重）/ 精确哈希去重
    ▼
[Tokenization & 打包]
    │  SentencePiece / tiktoken → token ids → 固定长度 chunks
    ▼
[存储格式]
    │  WebDataset / MosaicML Streaming / Parquet
    ▼
训练就绪数据集
```

---

## 一、数据来源与公开数据集 🟢

### 主流预训练数据集

| 数据集 | 规模 | 来源 | 链接 |
|--------|------|------|------|
| **Common Crawl** | ~PB 级 WARC | 全网爬取 | https://commoncrawl.org |
| **C4** | 750GB | CC 清洗版 | HuggingFace datasets |
| **RedPajama-v2** | 30T tokens | CC + 质量信号 | https://github.com/togethercomputer/RedPajama-Data |
| **The Pile** | 800GB | 多源混合 | https://pile.eleuther.ai |
| **DCLM** | 3.8T tokens | CC 高质量过滤 | https://github.com/mlfoundations/dclm |
| **FineWeb** | 15T tokens | CC 精选 | https://huggingface.co/datasets/HuggingFaceFW/fineweb |
| **Dolma** | 3T tokens | AI2 多源混合 | https://github.com/allenai/dolma |

### Common Crawl 数据结构

```bash
# WARC 文件：原始 HTTP 响应
# WAT 文件：元数据（URL、链接图等）
# WET 文件：纯文本提取（已去 HTML）

# 下载最新一期 Common Crawl 索引
aws s3 ls s3://commoncrawl/crawl-data/ --no-sign-request

# 下载单个 WARC 文件（约 1GB）
aws s3 cp s3://commoncrawl/crawl-data/CC-MAIN-2024-10/segments/xxx/warc/xxx.warc.gz . --no-sign-request

# 或用 HTTP 直接下载
wget https://data.commoncrawl.org/crawl-data/CC-MAIN-2024-10/warc.paths.gz
```

---

## 二、文本提取 🟢

从原始 HTML 中提取干净的正文文本，是数据质量的第一道关。

### trafilatura（推荐）

```bash
pip install trafilatura
```

```python
import trafilatura

# 单页提取
html = "<html>...</html>"
text = trafilatura.extract(
    html,
    include_comments=False,
    include_tables=True,
    no_fallback=False,
    favor_precision=True,   # 精度优先（少但干净）
    # favor_recall=True,    # 召回优先（多但噪声大）
)

# 批量处理 WARC 文件
from trafilatura import extract_from_record
import warc  # pip install warc3-wet

with open("data.warc.gz", "rb") as f:
    for record in warc.open(f):
        if record["Content-Type"] == "application/http; msgtype=response":
            text = extract_from_record(record)
            if text:
                yield text
```

### resiliparse（高性能 C++ 后端）

```bash
pip install resiliparse
```

```python
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.html import HTMLTree

# 解析 HTML
tree = HTMLTree.parse(html_bytes)

# 提取正文（速度比 trafilatura 快 3-5x）
text = extract_plain_text(
    tree,
    preserve_formatting=False,
    main_content=True,      # 只提取主内容区域
    list_bullets=False,
)
```

### 对比

| 工具 | 速度 | 精度 | 内存 | 适用场景 |
|------|------|------|------|---------|
| **trafilatura** | 中 | ⭐⭐⭐⭐ | 中 | 精度要求高 |
| **resiliparse** | 快 | ⭐⭐⭐ | 低 | 超大规模处理 |
| **BeautifulSoup** | 慢 | ⭐⭐⭐ | 高 | 小规模/调试 |
| **jusText** | 中 | ⭐⭐⭐ | 低 | 多语言支持好 |

---

## 三、语言识别 🟢

```bash
pip install fasttext-langdetect  # 封装了 fastText 语言识别模型
```

```python
from fasttext_langdetect import detect

# 检测语言
result = detect("This is an English sentence.")
# {'lang': 'en', 'score': 0.9987}

result = detect("这是一段中文文本。")
# {'lang': 'zh', 'score': 0.9993}

# 批量过滤，只保留英文
def filter_by_language(texts, target_lang="en", min_score=0.65):
    filtered = []
    for text in texts:
        if len(text.strip()) < 20:
            continue
        result = detect(text[:500])  # 只检测前500字符，加速
        if result["lang"] == target_lang and result["score"] >= min_score:
            filtered.append(text)
    return filtered
```

> **官方链接**：https://fasttext.cc/docs/en/language-identification.html

---

## 四、质量过滤 🟡

质量过滤是预训练数据工程最关键也最有技巧的环节。

### 4.1 规则过滤（快速、可解释）

```python
def rule_based_filter(text: str) -> bool:
    """返回 True 表示保留，False 表示过滤"""
    
    # 基本长度检查
    words = text.split()
    if len(words) < 50 or len(words) > 100_000:
        return False
    
    # 行质量检查
    lines = text.splitlines()
    if not lines:
        return False
    
    # 过滤掉大量重复行的文档
    unique_lines = set(lines)
    if len(unique_lines) / len(lines) < 0.7:
        return False
    
    # 过滤掉以 bullet 开头行占比过高的文档（通常是导航页）
    bullet_lines = sum(1 for l in lines if l.strip().startswith(("•", "-", "*", "·")))
    if bullet_lines / len(lines) > 0.8:
        return False
    
    # 字母占比（过滤乱码/代码页）
    alpha_ratio = sum(c.isalpha() for c in text) / len(text)
    if alpha_ratio < 0.6:
        return False
    
    # 过滤包含大量特殊词（垃圾邮件特征）
    spam_words = ["click here", "buy now", "free download", "casino", "xxx"]
    spam_count = sum(text.lower().count(w) for w in spam_words)
    if spam_count > 5:
        return False
    
    return True
```

### 4.2 困惑度过滤（KenLM）🟡

用小型语言模型计算困惑度，过滤掉质量极低的文本（困惑度极高）。

```bash
# 安装
pip install kenlm datasets

# 或使用 HuggingFace 预训练的 KenLM 模型（ccnet 风格）
# 模型下载：https://huggingface.co/edugp/kenlm
```

```python
import kenlm
import math

# 加载预训练 KenLM 模型（针对目标语言）
model = kenlm.LanguageModel("en.arpa.bin")

def compute_perplexity(text: str, model: kenlm.LanguageModel) -> float:
    """计算文本困惑度"""
    words = text.lower().split()
    if not words:
        return float("inf")
    log_prob = model.score(" ".join(words), bos=True, eos=True)
    # log_prob 是 log10 概率之和
    perplexity = 10 ** (-log_prob / len(words))
    return perplexity

# 过滤：保留困惑度在合理范围内的文档
# 阈值需根据实际数据分布调整
def perplexity_filter(text: str, min_pp=10, max_pp=1000) -> bool:
    pp = compute_perplexity(text, model)
    return min_pp <= pp <= max_pp
```

### 4.3 分类器过滤（质量分类）🟡

```python
# 用 fastText 训练质量分类器（参考 CCNet 方法）
# 正样本：Wikipedia 文章
# 负样本：随机 Common Crawl 文本

import fasttext

# 准备训练数据
# __label__good  这是一篇高质量的维基百科文章...
# __label__bad   click here to download free...

# 训练
classifier = fasttext.train_supervised(
    "quality_train.txt",
    epoch=5,
    wordNgrams=2,
    dim=256,
)

# 预测
def quality_score(text: str) -> float:
    label, prob = classifier.predict(text.replace("\n", " "), k=1)
    if label[0] == "__label__good":
        return prob[0]
    return 1 - prob[0]

# 保留质量分 > 0.5 的文档
filtered = [t for t in texts if quality_score(t) > 0.5]
```

---

## 五、去重 🟡

去重是防止模型记忆训练数据、提升泛化能力的关键步骤。

### 5.1 精确哈希去重（Exact Dedup）

```python
import hashlib
from collections import defaultdict

def exact_dedup(documents: list[str]) -> list[str]:
    """基于 MD5 的精确去重"""
    seen_hashes = set()
    unique_docs = []
    
    for doc in documents:
        # 规范化后计算哈希（忽略空白差异）
        normalized = " ".join(doc.split())
        doc_hash = hashlib.md5(normalized.encode()).hexdigest()
        
        if doc_hash not in seen_hashes:
            seen_hashes.add(doc_hash)
            unique_docs.append(doc)
    
    return unique_docs

# 大规模场景：用 Bloom Filter 节省内存
from pybloom_live import BloomFilter
bf = BloomFilter(capacity=100_000_000, error_rate=0.001)
```

### 5.2 MinHash LSH 模糊去重 🟡

```bash
pip install datasketch  # MinHash 实现
# 官方文档：https://ekzhu.com/datasketch/lsh.html
```

```python
from datasketch import MinHash, MinHashLSH

def get_minhash(text: str, num_perm: int = 128) -> MinHash:
    """计算文档的 MinHash 签名"""
    m = MinHash(num_perm=num_perm)
    # 用 5-gram shingles
    words = text.lower().split()
    for i in range(len(words) - 4):
        shingle = " ".join(words[i:i+5])
        m.update(shingle.encode("utf-8"))
    return m

# 构建 LSH 索引（Jaccard 相似度阈值 0.8）
lsh = MinHashLSH(threshold=0.8, num_perm=128)

# 插入文档
for doc_id, doc in enumerate(documents):
    m = get_minhash(doc)
    lsh.insert(f"doc_{doc_id}", m)

# 查询近似重复
def find_duplicates(query_doc: str) -> list[str]:
    m = get_minhash(query_doc)
    return lsh.query(m)  # 返回相似文档 ID 列表
```

### 5.3 大规模去重工具

**text-dedup**（推荐）：

```bash
pip install text-dedup
# GitHub：https://github.com/ChenghaoMou/text-dedup
```

```bash
# MinHash 去重整个数据集
python -m text_dedup.minhash \
    --path "your_dataset" \
    --split "train" \
    --column "text" \
    --cache_dir ".cache" \
    --output "deduplicated_output" \
    --threshold 0.7 \
    --num_perm 128 \
    --batch_size 10000

# 精确哈希去重
python -m text_dedup.exact_hash \
    --path "your_dataset" \
    --split "train" \
    --column "text" \
    --output "deduped_exact"
```

**datatrove 内置去重**（见第八节实战示例）

---

## 六、常用工具栈 🟡

### 6.1 Apache Spark

适合 PB 级数据处理，有成熟的集群运维方案。

```python
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder \
    .appName("DataPipeline") \
    .config("spark.executor.memory", "8g") \
    .config("spark.executor.cores", "4") \
    .config("spark.sql.shuffle.partitions", "2000") \
    .getOrCreate()

# 读取 JSONL
df = spark.read.json("s3://bucket/raw_data/*.jsonl.gz")

# 清洗
df_clean = df \
    .filter(F.length("text") > 200) \
    .filter(F.col("language") == "en") \
    .dropDuplicates(["url"]) \
    .select("text", "url", "date")

# 输出 Parquet
df_clean.write \
    .mode("overwrite") \
    .partitionBy("date") \
    .parquet("s3://bucket/cleaned/")
```

### 6.2 datatrove（HuggingFace）

模块化数据处理框架，专为 LLM 数据管道设计。

```bash
pip install datatrove[all]
# GitHub：https://github.com/huggingface/datatrove
```

```python
from datatrove.pipeline.readers import WarcReader, JsonlReader
from datatrove.pipeline.filters import (
    LanguageFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    C4QualityFilter,
)
from datatrove.pipeline.dedup import MinhashDedupSignature, MinhashDedupFilter
from datatrove.pipeline.writers import JsonlWriter
from datatrove.executor import LocalPipelineExecutor

# 完整数据清洗管道
pipeline = [
    WarcReader(
        data_folder="s3://commoncrawl/crawl-data/CC-MAIN-2024-10/",
        limit=1000,  # 调试时限制数量
    ),
    LanguageFilter(
        language_threshold=0.65,
        languages=("en",),
    ),
    GopherQualityFilter(
        min_doc_words=50,
        max_doc_words=100_000,
    ),
    GopherRepetitionFilter(),
    C4QualityFilter(),
    JsonlWriter(output_folder="./output/filtered/"),
]

executor = LocalPipelineExecutor(
    pipeline=pipeline,
    tasks=32,          # 并行任务数
    workers=8,         # 进程数
    logging_dir="./logs/",
)
executor.run()
```

### 6.3 dolma toolkit（AI2）

```bash
pip install dolma
# GitHub：https://github.com/allenai/dolma
```

```bash
# 使用 dolma 工具链处理数据
dolma mix \
    --documents "s3://bucket/source1/*.jsonl.gz" \
               "s3://bucket/source2/*.jsonl.gz" \
    --output "s3://bucket/mixed/" \
    --processes 32 \
    --seed 42

# 质量过滤
dolma tag \
    --documents "s3://bucket/raw/*.jsonl.gz" \
    --taggers "random_number_sampler" "ft_lang_id_en_doc_v2"
```

---

## 七、数据存储格式 🟡

### 格式对比

| 格式 | 读取方式 | 随机访问 | 流式 | 分布式 | 适用场景 |
|------|---------|---------|------|-------|---------|
| **WebDataset** (tar) | 顺序 | ❌ | ✅ | ✅ | 大规模预训练，顺序读 |
| **MosaicML Streaming** (MDS) | 随机/流式 | ✅ | ✅ | ✅ | 多节点训练，需随机 shuffle |
| **Parquet/Arrow** | 列式随机 | ✅ | 部分 | ✅ | 数据分析、特征过滤 |
| **JSONL** | 顺序 | ❌ | ✅ | ✅ | 调试、小规模数据 |
| **HDF5** | 随机 | ✅ | ❌ | ❌ | 结构化数值数据 |

### WebDataset

```bash
pip install webdataset
# GitHub：https://github.com/webdataset/webdataset
```

```python
import webdataset as wds

# 写入 WebDataset
with wds.TarWriter("data-000.tar") as sink:
    for i, sample in enumerate(data):
        sink.write({
            "__key__": f"sample_{i:08d}",
            "txt": sample["text"].encode(),
            "json": json.dumps(sample["metadata"]).encode(),
        })

# 读取（训练时）
dataset = (
    wds.WebDataset("data-{000..099}.tar", shardshuffle=True)
    .decode("utf-8")
    .map(lambda x: {"text": x["txt"], "meta": json.loads(x["json"])})
    .batched(32)
)

# 分布式训练
dataset = wds.WebDataset(
    "s3://bucket/data-{000..999}.tar",
    nodesplitter=wds.split_by_node,
    shardshuffle=500,
)
```

### MosaicML Streaming

```bash
pip install mosaicml-streaming
# GitHub：https://github.com/mosaicml/streaming
```

```python
from streaming import MDSWriter, StreamingDataset

# 写入 MDS 格式
columns = {"text": "str", "tokens": "ndarray:int32"}
with MDSWriter(out="./mds_output/", columns=columns) as out:
    for sample in data:
        out.write({
            "text": sample["text"],
            "tokens": np.array(sample["token_ids"], dtype=np.int32),
        })

# 读取（训练时，支持多节点随机访问）
dataset = StreamingDataset(
    local="./mds_output/",
    remote="s3://bucket/mds_data/",  # 自动从远端下载
    shuffle=True,
    shuffle_seed=42,
    batch_size=32,
)
```

---

## 八、Tokenizer 工程 🟡

### SentencePiece BPE 训练

```bash
pip install sentencepiece
# GitHub：https://github.com/google/sentencepiece
```

```python
import sentencepiece as spm

# 训练 tokenizer（需要准备训练语料文件）
spm.SentencePieceTrainer.train(
    input="train_corpus.txt",
    model_prefix="tokenizer",
    vocab_size=32000,          # 词表大小（通常 32K-100K）
    character_coverage=0.9995, # 字符覆盖率（中文建议 0.9999）
    model_type="bpe",          # BPE 算法
    pad_id=0,
    unk_id=1,
    bos_id=2,
    eos_id=3,
    pad_piece="<pad>",
    unk_piece="<unk>",
    bos_piece="<s>",
    eos_piece="</s>",
    user_defined_symbols=["<|im_start|>", "<|im_end|>"],  # 特殊 token
    byte_fallback=True,        # 未知字符 fallback 到 byte-level
    num_threads=32,
    input_sentence_size=50_000_000,  # 最多用多少句子训练
    shuffle_input_sentence=True,
)

# 使用
sp = spm.SentencePieceProcessor(model_file="tokenizer.model")
tokens = sp.encode("Hello, world!", out_type=str)
ids = sp.encode("Hello, world!", out_type=int)
```

### tiktoken（OpenAI 风格）

```bash
pip install tiktoken
```

```python
import tiktoken

# 使用预训练 tokenizer
enc = tiktoken.get_encoding("cl100k_base")  # GPT-4 tokenizer
tokens = enc.encode("Hello, world!")

# 查看词表大小
print(enc.n_vocab)  # 100277

# 特殊 token
enc_with_special = tiktoken.get_encoding("cl100k_base")
tokens = enc_with_special.encode(
    "<|im_start|>user\nHello<|im_end|>",
    allowed_special="all",
)
```

### 词表大小选择经验

```
英文模型：32K - 50K（GPT-2: 50K, LLaMA: 32K）
中英双语：50K - 100K（Qwen: 152K, ChatGLM: 130K）
多语言：100K - 256K

词表太小 → 生僻词被切碎，序列变长，效率低
词表太大 → embedding 矩阵占显存大，低频 token 训练不充分
```

### 特殊 Token 管理

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")

# 添加特殊 token
special_tokens = {
    "additional_special_tokens": [
        "<|im_start|>",
        "<|im_end|>",
        "<tool_call>",
        "<tool_response>",
    ]
}
tokenizer.add_special_tokens(special_tokens)

# 打包训练数据（将多个短文档连接成固定长度序列）
def pack_sequences(texts, tokenizer, max_length=4096):
    """将文档打包成固定长度序列，提高 GPU 利用率"""
    all_tokens = []
    packed = []
    
    for text in texts:
        tokens = tokenizer.encode(text) + [tokenizer.eos_token_id]
        all_tokens.extend(tokens)
    
    # 切成固定长度
    for i in range(0, len(all_tokens) - max_length, max_length):
        packed.append(all_tokens[i:i + max_length])
    
    return packed
```

---

## 九、SFT/RLHF 数据管道 🟡

### 数据格式规范

**ShareGPT 格式**（多轮对话）：
```json
{
  "conversations": [
    {"from": "human", "value": "你好，能帮我写一首诗吗？"},
    {"from": "gpt", "value": "当然可以！以下是一首关于春天的诗..."},
    {"from": "human", "value": "能改成更欢快的风格吗？"},
    {"from": "gpt", "value": "没问题！改版如下..."}
  ]
}
```

**Alpaca 格式**（单轮指令）：
```json
{
  "instruction": "将下面的文本翻译成英文",
  "input": "今天天气真好",
  "output": "The weather is really nice today"
}
```

**ChatML 格式**（训练用）：
```
<|im_start|>system
你是一个有帮助的 AI 助手。
<|im_end|>
<|im_start|>user
你好，能帮我写一首诗吗？
<|im_end|>
<|im_start|>assistant
当然可以！以下是一首关于春天的诗...
<|im_end|>
```

### 格式转换

```python
def sharegpt_to_chatml(sample: dict) -> str:
    """ShareGPT → ChatML 格式转换"""
    system = sample.get("system", "你是一个有帮助的 AI 助手。")
    result = f"<|im_start|>system\n{system}\n<|im_end|>\n"
    
    for turn in sample["conversations"]:
        role = "user" if turn["from"] == "human" else "assistant"
        result += f"<|im_start|>{role}\n{turn['value']}\n<|im_end|>\n"
    
    return result

def alpaca_to_chatml(sample: dict) -> str:
    """Alpaca → ChatML 格式转换"""
    instruction = sample["instruction"]
    input_text = sample.get("input", "")
    output = sample["output"]
    
    user_content = instruction
    if input_text:
        user_content += f"\n\n{input_text}"
    
    return (
        f"<|im_start|>system\n你是一个有帮助的 AI 助手。\n<|im_end|>\n"
        f"<|im_start|>user\n{user_content}\n<|im_end|>\n"
        f"<|im_start|>assistant\n{output}\n<|im_end|>\n"
    )
```

### SFT 数据质量过滤

```python
def sft_quality_filter(sample: dict) -> bool:
    """SFT 数据质量检查"""
    conversations = sample.get("conversations", [])
    
    # 至少一轮对话
    if len(conversations) < 2:
        return False
    
    # 首轮必须是 human
    if conversations[0]["from"] != "human":
        return False
    
    # 回复长度检查
    for turn in conversations:
        if turn["from"] == "gpt":
            if len(turn["value"].split()) < 5:  # 回复太短
                return False
            if len(turn["value"]) > 8000:  # 回复太长（可能是垃圾）
                return False
    
    # 过滤包含有害内容（简单规则）
    full_text = " ".join(t["value"] for t in conversations)
    harmful_patterns = ["how to make bomb", "child abuse"]
    if any(p in full_text.lower() for p in harmful_patterns):
        return False
    
    return True
```

### 数据混合策略

```python
import numpy as np

def create_mixed_dataset(
    sources: dict[str, list],  # {"general": [...], "code": [...], "math": [...]}
    weights: dict[str, float],  # {"general": 0.5, "code": 0.3, "math": 0.2}
    total_size: int = 100_000,
    seed: int = 42,
) -> list:
    """按权重混合多来源数据"""
    rng = np.random.default_rng(seed)
    mixed = []
    
    for source, weight in weights.items():
        n = int(total_size * weight)
        data = sources[source]
        
        # 有放回采样（如果数据不够）
        if n > len(data):
            indices = rng.choice(len(data), size=n, replace=True)
        else:
            indices = rng.choice(len(data), size=n, replace=False)
        
        mixed.extend([data[i] for i in indices])
    
    rng.shuffle(mixed)
    return mixed
```

---

## 十、数据版本管理 🟡

### DVC 接入

```bash
pip install dvc[s3]  # 或 dvc[gcs], dvc[azure]
# 官方文档：https://dvc.org

# 初始化
dvc init
git commit -m "Initialize DVC"

# 配置远端存储
dvc remote add -d myremote s3://mybucket/dvcstore

# 追踪数据文件
dvc add data/train.jsonl.gz
git add data/train.jsonl.gz.dvc .gitignore
git commit -m "Add training data v1"

# 推送数据到远端
dvc push

# 切换数据版本
git checkout v1.0
dvc checkout  # 自动下载对应版本数据
```

### 数据血缘追踪

```yaml
# dvc.yaml - 定义数据处理流水线
stages:
  extract:
    cmd: python scripts/extract_text.py --input data/raw/ --output data/extracted/
    deps:
      - scripts/extract_text.py
      - data/raw/
    outs:
      - data/extracted/

  filter:
    cmd: python scripts/quality_filter.py --input data/extracted/ --output data/filtered/
    deps:
      - scripts/quality_filter.py
      - data/extracted/
    params:
      - params.yaml:
        - filter.min_words
        - filter.max_perplexity
    outs:
      - data/filtered/

  tokenize:
    cmd: python scripts/tokenize.py --input data/filtered/ --output data/tokenized/
    deps:
      - scripts/tokenize.py
      - data/filtered/
      - tokenizer/tokenizer.model
    outs:
      - data/tokenized/
    metrics:
      - metrics/tokenization_stats.json:
          cache: false
```

```bash
# 查看流水线 DAG
dvc dag

# 重跑更改的阶段
dvc repro

# 查看数据版本差异
dvc diff HEAD~1
```

---

## 十一、实战示例：构建 10B Token 预训练数据集 🔴

### 目标

用 datatrove 从 Common Crawl 构建 10B token 的英文预训练数据集，完整流程。

### 环境准备

```bash
pip install datatrove[all] sentencepiece boto3

# 目录结构
mkdir -p pipeline/{logs,output/{filtered,deduped,tokenized}}
```

### 完整 Pipeline 代码

```python
# pipeline/build_dataset.py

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
from datatrove.pipeline.tokens import TokensCounter
from datatrove.pipeline.writers import JsonlWriter, ParquetWriter
from datatrove.executor import SlurmPipelineExecutor, LocalPipelineExecutor
import os

# ---- 阶段 1：文本提取 + 过滤 ----
FILTERING_OUTPUT_PATH = "./output/filtered"
DEDUP_SIGNATURE_PATH = "./output/dedup_sigs"
DEDUP_OUTPUT_PATH = "./output/deduped"
TOKENIZED_OUTPUT_PATH = "./output/tokenized"

# 选择 CC 数据集版本（最近4期）
CC_DUMPS = [
    "CC-MAIN-2024-10",
    "CC-MAIN-2023-50",
    "CC-MAIN-2023-40",
    "CC-MAIN-2023-23",
]
TOTAL_TASKS = 8000  # 任务并行度

# 阶段 1：过滤
filter_pipeline = [
    WarcReader(
        data_folder="s3://commoncrawl/crawl-data/",
        # 读取多个 dump
        glob_pattern="*/segments/*/warc/*.warc.gz",
    ),
    URLFilter(
        exclusion_writer=JsonlWriter("./output/url_filtered/"),
    ),
    LanguageFilter(
        language_threshold=0.65,
        languages=("en",),
        exclusion_writer=JsonlWriter("./output/lang_filtered/"),
    ),
    GopherQualityFilter(
        min_doc_words=50,
        max_doc_words=100_000,
        exclusion_writer=JsonlWriter("./output/quality_filtered/"),
    ),
    GopherRepetitionFilter(
        exclusion_writer=JsonlWriter("./output/repetition_filtered/"),
    ),
    C4QualityFilter(
        exclusion_writer=JsonlWriter("./output/c4_filtered/"),
    ),
    JsonlWriter(output_folder=FILTERING_OUTPUT_PATH),
]

# 阶段 2：MinHash 签名计算
minhash_config = MinhashConfig(
    num_buckets=14,    # 哈希桶数
    hashes_per_bucket=8,  # 每桶哈希数（签名总长 = 14*8=112）
    n_grams=5,         # n-gram 大小
)

sig_pipeline = [
    JsonlReader(data_folder=FILTERING_OUTPUT_PATH),
    MinhashDedupSignature(
        output_folder=DEDUP_SIGNATURE_PATH,
        config=minhash_config,
    ),
]

# 阶段 3：MinHash 桶合并
bucket_pipeline = [
    MinhashDedupBuckets(
        data_folder=DEDUP_SIGNATURE_PATH,
        output_folder=f"{DEDUP_SIGNATURE_PATH}/buckets/",
        config=minhash_config,
    ),
]

# 阶段 4：过滤重复文档
dedup_filter_pipeline = [
    JsonlReader(data_folder=FILTERING_OUTPUT_PATH),
    MinhashDedupFilter(
        data_folder=f"{DEDUP_SIGNATURE_PATH}/buckets/",
        exclusion_writer=JsonlWriter("./output/deduped_removed/"),
    ),
    TokensCounter(),  # 统计 token 数量
    JsonlWriter(output_folder=DEDUP_OUTPUT_PATH),
]

# 本地执行（调试用）
if __name__ == "__main__":
    for pipeline, name in [
        (filter_pipeline, "filter"),
        (sig_pipeline, "minhash_sig"),
        (bucket_pipeline, "minhash_bucket"),
        (dedup_filter_pipeline, "dedup"),
    ]:
        print(f"\n{'='*50}")
        print(f"Running stage: {name}")
        print(f"{'='*50}")
        
        executor = LocalPipelineExecutor(
            pipeline=pipeline,
            tasks=min(32, TOTAL_TASKS),
            workers=8,
            logging_dir=f"./logs/{name}/",
            randomize_start_duration=180,
        )
        executor.run()
```

### Tokenization Pipeline

```python
# pipeline/tokenize.py

from datatrove.pipeline.readers import JsonlReader
from datatrove.pipeline.tokens import DocumentTokenizer
from datatrove.executor import LocalPipelineExecutor

tokenize_pipeline = [
    JsonlReader(data_folder="./output/deduped/"),
    DocumentTokenizer(
        output_folder="./output/tokenized/",
        tokenizer_name_or_path="meta-llama/Meta-Llama-3-8B",  # 或本地路径
        eos_token="<|end_of_text|>",
        shuffle=True,
        max_tokens_per_file=1_000_000_000,  # 每个文件 1B tokens
    ),
]

executor = LocalPipelineExecutor(
    pipeline=tokenize_pipeline,
    tasks=32,
    workers=8,
    logging_dir="./logs/tokenize/",
)
executor.run()
```

### 执行命令流程

```bash
# 1. 安装依赖
pip install "datatrove[all]" sentencepiece

# 2. 配置 AWS credentials（访问 Common Crawl）
export AWS_ACCESS_KEY_ID=xxx
export AWS_SECRET_ACCESS_KEY=xxx

# 3. 运行过滤阶段（预计耗时：32核机器上跑几小时）
python pipeline/build_dataset.py

# 4. 查看统计信息
cat ./logs/filter/executor.json | python -m json.tool

# 5. 检查输出 token 数量
python -c "
import json, glob
total = 0
for f in glob.glob('./output/tokenized/*.stats.json'):
    with open(f) as fp:
        total += json.load(fp).get('total_tokens', 0)
print(f'Total tokens: {total/1e9:.2f}B')
"

# 6. 转换为 MosaicML Streaming 格式（可选）
python pipeline/convert_to_mds.py \
    --input ./output/tokenized/ \
    --output ./output/mds/ \
    --num_workers 16
```

### 数据规模估算

```
Common Crawl 单期：~3.5B 网页，约 250TB 原始 WARC
语言过滤（保留英文）：约 10-15% 通过 → 35-50B 单词
质量过滤：约 30-50% 通过 → 10-25B 单词
去重：约 40-60% 保留 → 5-15B 单词
对应 token 数：~6-18B tokens（每单词约 1.3 个 token）

需要 10B tokens → 处理 2-3 期 Common Crawl 即可
```

---

## 参考资源

| 资源 | 链接 |
|------|------|
| datatrove 文档 | https://github.com/huggingface/datatrove |
| dolma toolkit | https://github.com/allenai/dolma |
| text-dedup | https://github.com/ChenghaoMou/text-dedup |
| datasketch | https://github.com/ekzhu/datasketch |
| RedPajama 数据集 | https://github.com/togethercomputer/RedPajama-Data |
| FineWeb 博客 | https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1 |
| CCNet 论文 | https://arxiv.org/abs/1911.00359 |
| The Pile 论文 | https://arxiv.org/abs/2101.00027 |
| trafilatura | https://trafilatura.readthedocs.io |
| MosaicML Streaming | https://github.com/mosaicml/streaming |
