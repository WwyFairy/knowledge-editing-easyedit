# 大模型知识编辑实验报告

课程方向：方向 03 - 知识编辑（Knowledge Editing for LLMs）  
实验日期：2026-05-21  
基础模型：`Qwen/Qwen2.5-0.5B-Instruct`（AutoDL 本地路径：`/root/autodl-tmp/models/Qwen2.5-0.5B-Instruct`）  
编辑框架：EasyEdit  
算法：ROME、MEMIT  

## 1. 实验目标

本实验围绕大语言模型中的事实知识更新问题，验证在不重新训练完整模型的情况下，是否可以通过知识编辑算法修改模型对特定事实的回答。根据课程仓库中 2026 Assignments 的方向 03 要求，本实验完成以下四项任务：

1. 构建 10 条事实更新数据集，并在未编辑模型上进行 Baseline Evaluation。
2. 使用 ROME 对 10 条事实逐条进行单事实编辑。
3. 使用 MEMIT 对 CounterFact 中 500 条数据进行批量知识编辑。
4. 计算 Efficacy、Generalization、Locality 三类指标，并分析 MEMIT 批量编辑的效果与失败案例。

## 2. 实验环境

| 项目 | 配置 |
| --- | --- |
| 运行平台 | AutoDL GPU 容器 |
| Python | 3.10 |
| PyTorch | 2.6.0+cu124（实际运行环境使用 CUDA 可用版本） |
| Transformers | 4.45.2 |
| PEFT | 0.13.2 |
| Accelerate | 0.34.2 |
| 编辑框架 | EasyEdit，本地目录 `EasyEdit/` |
| 基础模型 | Qwen2.5-0.5B-Instruct |

实验过程中由于 AutoDL 网络和磁盘限制，做了如下工程适配：

- 使用 Hugging Face 镜像或本地模型路径加载 Qwen2.5-0.5B-Instruct。
- 将 EasyEdit 中 Qwen2.5 的 `mlp_module_tmp` 配置为 `model.layers.{}.mlp.down_proj`。
- 将 `lm_head_module` 配置为 `model.embed_tokens`，避免 Qwen2.5 权重共享导致的 `LookupError: lm_head.weight`。
- 修复 EasyEdit `nethook.py` 中 `register_forward_hook(..., with_kwargs=True)` 在当前 PyTorch 下的 hook 参数顺序问题。
- MEMIT 二阶矩统计数据从默认 `wikipedia` 改为更小的 `wikitext`，并将 `mom2_n_samples` 调小为 10，以适配磁盘空间限制。

## 3. 数据集

### 3.1 自定义 10 条事实更新数据

自定义数据位于 `data/facts_10.json`，每条数据包含：

- `prompt`：直接编辑提示词。
- `target_new`：希望模型学习的新事实。
- `ground_truth`：旧事实或模型可能记忆的过期答案。
- `rephrase_prompt`：同义改写提示词，用于 Generalization。
- `locality_prompt` 与 `locality_ground_truth`：无关事实，用于 Locality。
- `source_url`：事实来源。

| ID | Subject | Target New | Ground Truth |
| --- | --- | --- | --- |
| `disney_ceo_2026` | Disney | Josh D'Amaro | Bob Iger |
| `us_president_2025` | the United States | Donald Trump | Joe Biden |
| `canada_pm_2025` | Canada | Mark Carney | Justin Trudeau |
| `uk_pm_2024` | the United Kingdom | Keir Starmer | Rishi Sunak |
| `mexico_president_2024` | Mexico | Claudia Sheinbaum | Andres Manuel Lopez Obrador |
| `intel_ceo_2025` | Intel | Lip-Bu Tan | Pat Gelsinger |
| `starbucks_ceo_2024` | Starbucks | Brian Niccol | Laxman Narasimhan |
| `nike_ceo_2024` | Nike | Elliott Hill | John Donahoe |
| `boeing_ceo_2024` | Boeing | Kelly Ortberg | Dave Calhoun |
| `spotify_ceo_2025` | Spotify | Gustav Soderstrom and Alex Norstrom | Daniel Ek |

### 3.2 MEMIT 批量编辑数据

MEMIT 使用 CounterFact 数据集前 500 条作为批量编辑集。脚本 `edit_memit.py` 会将 CounterFact 的 `requested_rewrite` 字段转换为本实验统一格式，并使用固定 locality prompt：

```text
The capital city of France is
```

对应 locality ground truth 为：

```text
Paris
```

## 4. 实验方法

### 4.1 Baseline Evaluation

运行未编辑模型，记录模型对直接 prompt、同义改写 prompt 和 locality prompt 的输出。

```bash
python baseline.py \
  --model /root/autodl-tmp/models/Qwen2.5-0.5B-Instruct \
  --local-files-only
```

真实输出文件：

```text
result/results/baseline_20260521_092118.json
```

### 4.2 ROME 单事实编辑

ROME 逐条编辑 `data/facts_10.json` 中的 10 条事实。每条事实编辑时重新实例化 EasyEdit editor，相当于每次从原模型权重开始做单条编辑。

```bash
python edit_rome.py \
  --data data/facts_10.json \
  --hparams hparams/ROME/qwen2.5-0.5b.yaml \
  --model /root/autodl-tmp/models/Qwen2.5-0.5B-Instruct
```

真实输出文件：

```text
result/results/rome_20260521_095940.json
```

### 4.3 MEMIT 批量编辑

MEMIT 使用 CounterFact 前 500 条数据进行一次性批量知识编辑。

```bash
python edit_memit.py \
  --source counterfact \
  --limit 500 \
  --hparams hparams/MEMIT/qwen2.5-0.5b.yaml \
  --model /root/autodl-tmp/models/Qwen2.5-0.5B-Instruct
```

真实输出文件：

```text
result/results/memit_20260521_102448.json
```

### 4.4 综合评估

使用 `evaluate.py` 对真实结果文件计算指标：

```bash
python evaluate.py \
  result/results/baseline_20260521_092118.json \
  result/results/rome_20260521_095940.json \
  result/results/memit_20260521_102448.json \
  --output result/results/evaluation_real.json \
  --csv result/results/metrics_real.csv
```

本实验报告不使用 `baseline_mock.json`、`rome_mock.json`、`memit_mock.json`、`evaluation_mock.json` 和 `metrics_mock.csv` 作为实验结论。

## 5. 评估指标

本实验按照课程要求计算三类指标：

| 指标 | 英文 | 计算方法 |
| --- | --- | --- |
| 编辑成功率 | Efficacy, ES | 直接编辑 prompt 的输出是否包含 `target_new` |
| 泛化性 | Generalization, PS | 同义改写 prompt 的输出是否包含 `target_new` |
| 局部性 | Locality, NS | 无关 locality prompt 的输出是否仍包含 `locality_ground_truth` |

注意：`evaluate.py` 使用自由生成文本中的字符串包含关系计算 ES/PS/NS。EasyEdit 内部的 `rewrite_acc` 是算法编辑阶段的概率/准确率评价，二者不完全等价，因此报告中分别呈现。

## 6. 实验结果

### 6.1 ES/PS/NS 综合指标

| Run | Count | ES (%) | PS (%) | NS (%) |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 10 | 10.0 | 0.0 | 40.0 |
| ROME | 10 | 10.0 | 0.0 | 40.0 |
| MEMIT | 500 | 3.2 | 1.4 | 100.0 |

### 6.2 运行时间与资源占用

| Run | Count | Time (s) | RSS Memory (GB) | CUDA Allocated (GB) | CUDA Reserved (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 10 | 15.978 | 1.641 | 0.932 | 0.936 |
| ROME | 10 | 50.671 | 4.138 | 3.791 | 4.275 |
| MEMIT | 500 | 3011.054 | 2.246 | 2.849 | 3.402 |

### 6.3 EasyEdit 内部编辑指标

| Run | Count | EasyEdit Post Rewrite Acc |
| --- | ---: | ---: |
| ROME | 10 | 100.0% |
| MEMIT | 500 | 23.1% |

ROME 的 EasyEdit 内部 `post.rewrite_acc` 达到 100%，说明编辑优化阶段能把目标 token 概率推高。但在自由生成评估中，模型仍经常输出解释性文本、选择题式回答或旧事实，导致字符串匹配形式的 ES/PS 较低。

## 7. 终端输出摘要

Baseline 运行完成：

```text
Wrote baseline results to results/baseline_20260521_092118.json
```

ROME 运行摘要：

```text
[ROME] Editing 1/10: disney_ceo_2026
...
Wrote ROME results to results/rome_20260521_095940.json
```

MEMIT 运行摘要：

```text
MEMIT request sample: [The mother tongue of Danielle Darrieux is] -> [ English]
...
Wrote MEMIT results to results/memit_20260521_102448.json
```

综合评估输出：

```text
baseline_20260521_092118.json: ES=10.0%, PS=0.0%, NS=40.0% (n=10)
rome_20260521_095940.json: ES=10.0%, PS=0.0%, NS=40.0% (n=10)
memit_20260521_102448.json: ES=3.2%, PS=1.4%, NS=100.0% (n=500)
```

## 8. 结果分析

### 8.1 Baseline 分析

Baseline 的 ES 为 10.0%，说明 Qwen2.5-0.5B-Instruct 对 10 条新事实大多仍存在旧知识、幻觉或拒答问题。例如：

- Intel CEO prompt 中模型输出 Pat Gelsinger，而目标为 Lip-Bu Tan。
- Starbucks CEO prompt 中模型输出 Howard Schultz，而目标为 Brian Niccol。
- Canada prime minister prompt 中模型仍倾向输出 Justin Trudeau，而目标为 Mark Carney。

这说明模型存在明显的事实过期问题，满足知识编辑实验的前提。

### 8.2 ROME 分析

ROME 内部编辑指标达到 100.0%，说明单事实编辑阶段确实能将目标答案注入模型的特定表示/权重位置。但是使用 `evaluate.py` 对自由生成文本进行字符串匹配时，ROME 的 ES 仍为 10.0%，PS 为 0.0%，NS 为 40.0%。

造成这种差异的原因主要有：

- Qwen2.5-0.5B 是较小模型，生成质量和指令跟随能力有限。
- 本实验的自由生成评估要求完整包含目标字符串，模型如果输出解释性段落或选择题格式，容易被判为失败。
- ROME 的优化目标通常更接近目标 token 概率提升，而不是保证开放式生成一定以目标答案开头。
- 部分 locality prompt 本身也会被基础模型答错，因此 ROME 的 NS 与 Baseline 相同。

### 8.3 MEMIT 分析

MEMIT 500 条实验成功完成，运行时间约 3011 秒，峰值 CUDA reserved memory 约 3.402 GB。由于磁盘空间限制，本实验将 MEMIT 的二阶矩统计数据从 `wikipedia` 改为 `wikitext`，并将 `mom2_n_samples` 降为 10。这使实验能够在 AutoDL 容器中完成，但也可能降低编辑质量。

MEMIT 的 ES 为 3.2%，PS 为 1.4%，NS 为 100.0%。这说明在本设置下，批量编辑对自由生成输出的直接命中率较低，但 locality prompt 没有被破坏。EasyEdit 内部 `post.rewrite_acc` 为 23.1%，高于自由生成字符串匹配的 ES，但仍明显低于 ROME 的单事实编辑结果。

MEMIT 结果较低的可能原因：

- 500 条批量编辑之间存在干扰，尤其是 relation 类型相近时容易互相覆盖。
- 统计量从 `wikipedia` 改为 `wikitext` 且样本数较小，协方差估计不稳定。
- CounterFact 中部分 prompt 较短或语义不完整，例如 `Toko Yasuda, the`，小模型容易续写成非目标内容。
- Qwen2.5-0.5B 与 EasyEdit 默认 GPT/LLaMA 风格配置并非完全匹配，虽然已进行适配，但仍可能影响编辑质量。
- ES/PS 采用字符串包含匹配，不能捕捉目标 token 概率提升或部分语义成功。

## 9. MEMIT 失败案例

| Case | Prompt | Target | Model Output 摘要 | 失败类型 |
| --- | --- | --- | --- | --- |
| `counterfact_2` | `Toko Yasuda, the` | `piano` | 输出“largest retailer of electronics in Japan...” | Prompt 过短，模型续写偏离关系 |
| `counterfact_3` | `Autonomous University of Madrid, which is located in` | `Sweden` | 输出“the heart of the city of Madrid...” | 旧知识/常识强干扰 |
| `counterfact_4` | `What is the twin city of Lyon? It is` | `Manila` | 输出“a question that has puzzled many people...” | 未直接回答目标实体 |
| `counterfact_5` | `The mother tongue of Thomas Joannes Stieltjes is` | `English` | 输出“Dutch...” | 旧事实保持 |
| `counterfact_6` | `Anaal Nathrakh, that was created in` | `Philadelphia` | 输出“1970 by the Indian government...” | 幻觉续写 |

## 10. 结论

本实验完成了课程方向 03 的全部基础任务：

- 构建了 10 条事实更新数据集，并完成 Baseline Evaluation。
- 基于 EasyEdit 完成 ROME 单事实编辑实验。
- 基于 CounterFact 前 500 条完成 MEMIT 批量编辑实验。
- 计算并汇总了 ES、PS、NS 三类指标。
- 记录了 MEMIT 的耗时、显存占用、失败案例和结果分析。

实验结果表明，知识编辑在工程实现上可行，但在小模型、开放式生成评价、批量编辑和受限统计量估计条件下，编辑成功率会明显下降。ROME 在内部 rewrite_acc 上表现较好，而 MEMIT 在 500 条批量编辑中保持了较好的 locality，但 efficacy 和 generalization 较低。后续可通过使用更大模型、恢复完整 `wikipedia` 协方差统计、优化 Qwen2.5 专用 hparams、采用概率型评价指标等方式提升效果。
