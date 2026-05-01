# Qwen3.5-4B FFN 跨模态神经元重要性实验

本项目用于验证一个具体问题：**基于 FFN 激活值定义神经元重要性时，重要神经元在文本模态与视觉模态之间是否不统一**。

## 1. 实验思路

- 在模型每一层 FFN 的 `down_proj` 前注册 hook，读取中间激活向量（每个维度对应一个 FFN 神经元）。
- 用 `mean(|activation|)` 作为神经元重要性分数。
- 分别统计以下桶（bucket）的神经元重要性：
  - `text_only`: 纯文本样本中的文本 token。
  - `vision_text_tokens`: 图文样本中的文本 token。
  - `vision_image_tokens`: 图文样本中的图像 token（依赖 `mm_token_type_ids==1`）。
  - `vision_all_tokens`: 图文样本中所有 token。
- 对不同桶的重要性做对比，输出：
  - Top-K 重叠率（Jaccard）
  - Top-K 包含率（A 中前 K 有多少出现在 B 前 K）
  - 全量 Spearman 秩相关
  - 层内 Top-K 重叠率（可定位哪几层跨模态差异最大）

## 2. 目录结构

```text
qwen35_ffn_modality_probe/
├── README.md
├── requirements.txt
├── run.sh
├── data
│   └── example_samples.jsonl
├── scripts
│   └── make_demo_assets.py
└── src
    ├── __init__.py
    ├── ffn_hooks.py
    ├── io_utils.py
    ├── metrics.py
    └── run_experiment.py
```

## 3. 数据格式

输入为 JSONL，每行一个样本，字段如下：

```json
{"id": "t1", "modality": "text", "text": "Explain what makes rainbows appear."}
{"id": "v1", "modality": "vision", "text": "Describe this image.", "image": "assets/demo_chart.png"}
```

说明：
- `modality` 取值只能是 `text` 或 `vision`。
- `vision` 样本必须提供 `image` 字段（支持相对路径，默认相对 `samples_jsonl` 所在目录解析）。

## 4. 运行前准备

1) 安装依赖

```bash
cd qwen35_ffn_modality_probe
pip install -r requirements.txt
```

2) 生成示例图片（可选）

```bash
python scripts/make_demo_assets.py
```

## 5. 运行实验

### 5.1 推荐命令（Qwen3.5-4B）

```bash
bash run.sh
```

`run.sh` 默认使用模型名 `Qwen/Qwen3.5-4B-Instruct`，你可以直接改脚本中的 `MODEL` 变量，或手动执行下方命令。

### 5.2 手动命令

```bash
python -m src.run_experiment \
  --model_name_or_path Qwen/Qwen3.5-4B-Instruct \
  --samples_jsonl data/example_samples.jsonl \
  --output_dir outputs/run1 \
  --topk 256 \
  --max_samples 200
```

可选参数：
- `--device auto|cuda|cpu`
- `--dtype auto|bfloat16|float16|float32`
- `--attn_implementation sdpa|flash_attention_2|eager`
- `--trust_remote_code`

## 6. 结果解读

输出目录内核心文件：

- `bucket_stats.json`：每个桶 token 数、样本数、神经元数。
- `pairwise_comparison.json`：跨桶对比指标（Jaccard / Spearman / overlap）。
- `top_neurons_<bucket>.csv`：每个桶 Top-K 神经元（`layer_id, neuron_id, score`）。
- `layerwise_jaccard_<A>__vs__<B>.csv`：逐层 Top-K Jaccard。
- `importance_vectors.npz`：所有桶的重要性向量（可二次分析）。

经验上，如果出现“跨模态不统一”，通常会看到：
- `text_only` vs `vision_image_tokens` 的 Top-K 重叠率显著低于 `text_only` vs `vision_text_tokens`；
- 部分层的 layer-wise Jaccard 明显低于平均值；
- Spearman 相关偏低（接近 0 甚至负值）。

## 7. 常见问题

- 如果你的模型并非多模态版本，`vision_image_tokens` 桶可能为空。
- 若 `mm_token_type_ids` 不可用，项目仍会统计 `vision_all_tokens`，但无法精确拆分图像 token 与文本 token。
- 如果显存不足，降低 `--max_samples`，或使用更短输入文本。
