# 大模型知识编辑实验

本项目完成课程方向 03「知识编辑（Knowledge Editing for LLMs）」实验，包含：

- Task 1：Baseline Evaluation，测试未编辑模型的原始回答
- Task 2：ROME 单条事实编辑
- Task 3：MEMIT 批量事实编辑
- Task 4：计算 ES / PS / NS，并生成实验报告

默认基础模型为 `Qwen/Qwen2.5-0.5B-Instruct`，编辑框架为 EasyEdit。

## 1. 项目结构

```text
.
|-- baseline.py
|-- edit_rome.py
|-- edit_memit.py
|-- evaluate.py
|-- ke_utils.py
|-- requirements.txt
|-- data/
|   `-- facts_10.json
|-- hparams/
|   |-- ROME/qwen2.5-0.5b.yaml
|   `-- MEMIT/qwen2.5-0.5b.yaml
|-- scripts/
|   |-- patch_easyedit_nethook.py
|   `-- build_report_pdf.py
|-- result/results/
|   |-- baseline_20260521_092118.json
|   |-- rome_20260521_095940.json
|   |-- memit_20260521_102448.json
|   `-- metrics_real.csv
`-- report/
    |-- report.md
    `-- report.pdf
```

## 2. 环境安装

建议使用 Python 3.10。Python 3.12 容易遇到旧版依赖构建问题，不推荐。

```bash
conda create -n editing python=3.10 -y
conda activate editing
python -m pip install -U pip setuptools wheel
pip install -r requirements.txt
```

`requirements.txt` 中已经固定了较稳定的版本：

```text
transformers==4.45.2
accelerate==0.34.2
peft==0.13.2
sentence-transformers==3.2.1
```

如果当前环境里已经装了不兼容版本，可以强制重装：

```bash
pip install --force-reinstall "transformers==4.45.2" "accelerate==0.34.2"
pip install --force-reinstall --no-deps "peft==0.13.2" "sentence-transformers==3.2.1"
```

如果 `torch.cuda.is_available()` 为 `False`，请安装与服务器驱动匹配的 PyTorch。例如 CUDA 12.4：

```bash
pip uninstall -y torch torchvision torchaudio triton
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
```

检查环境：

```bash
python -c "import torch, transformers, peft; print(torch.__version__); print(transformers.__version__); print(peft.__version__); print(torch.cuda.is_available())"
```

## 3. 安装 EasyEdit

EasyEdit 仓库根目录不是标准 pip 包，不能直接写成 `git+https://github.com/zjunlp/EasyEdit.git` 放进 `requirements.txt`。请单独 clone：

```bash
git clone https://github.com/zjunlp/EasyEdit.git
```

如果 EasyEdit 克隆在本项目目录下，即 `final/EasyEdit/`，脚本会自动识别。否则需要设置环境变量：

```bash
export EASYEDIT_HOME=/path/to/EasyEdit
```

如需安装 EasyEdit 自带依赖：

```bash
pip install -r EasyEdit/requirements.txt
```

如果导入时报 `torchvision::nms does not exist`，说明 `torchvision` 与 `torch` 版本不匹配。文本知识编辑实验不需要 `torchvision`，可以卸载：

```bash
pip uninstall -y torchvision
```

## 4. 下载或指定模型

如果服务器能访问 Hugging Face，可以直接使用模型名：

```bash
python baseline.py --model Qwen/Qwen2.5-0.5B-Instruct
```

如果服务器不能直连 Hugging Face，建议先用镜像下载到本地：

```bash
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct \
  --local-dir /root/autodl-tmp/models/Qwen2.5-0.5B-Instruct \
  --local-dir-use-symlinks False
```

之后所有脚本都使用本地模型路径：

```bash
--model /root/autodl-tmp/models/Qwen2.5-0.5B-Instruct
```

如果出现：

```text
libgomp: Invalid value for environment variable OMP_NUM_THREADS
```

先设置：

```bash
export OMP_NUM_THREADS=1
```

## 5. EasyEdit 对 Qwen2.5 的必要适配

本项目的 `hparams/ROME/qwen2.5-0.5b.yaml` 和 `hparams/MEMIT/qwen2.5-0.5b.yaml` 已包含以下适配：

```yaml
mlp_module_tmp: model.layers.{}.mlp.down_proj
lm_head_module: model.embed_tokens
mom2_dataset: wikitext
mom2_n_samples: 10
```

如果仍然遇到：

```text
TypeError: unsupported operand type(s) for +: 'Tensor' and 'dict'
```

请给 EasyEdit 的 `nethook.py` 打补丁：

```bash
python scripts/patch_easyedit_nethook.py
```

如果 MEMIT 报磁盘不足，通常是 EasyEdit 准备完整 `wikipedia` 统计数据导致的。当前配置已改为 `wikitext`，如远程环境仍是旧配置，请确认：

```bash
grep -E "mom2_dataset|mom2_n_samples|stats_dir" hparams/MEMIT/qwen2.5-0.5b.yaml
```

## 6. 运行 Task 1：Baseline

在线模型名运行：

```bash
python baseline.py \
  --data data/facts_10.json \
  --model Qwen/Qwen2.5-0.5B-Instruct
```

本地模型路径运行：

```bash
python baseline.py \
  --data data/facts_10.json \
  --model /root/autodl-tmp/models/Qwen2.5-0.5B-Instruct \
  --local-files-only
```

输出示例：

```text
results/baseline_YYYYMMDD_HHMMSS.json
```

如只想检查代码流程，不加载模型：

```bash
python baseline.py --mock
```

## 7. 运行 Task 2：ROME

```bash
export OMP_NUM_THREADS=1

python edit_rome.py \
  --data data/facts_10.json \
  --hparams hparams/ROME/qwen2.5-0.5b.yaml \
  --model /root/autodl-tmp/models/Qwen2.5-0.5B-Instruct
```

输出示例：

```text
results/rome_YYYYMMDD_HHMMSS.json
```

ROME 会对 `data/facts_10.json` 中的 10 条事实逐条编辑。脚本每次重新创建 EasyEdit editor，相当于每条事实都从原始模型权重开始做单条编辑。

## 8. 运行 Task 3：MEMIT

先小规模测试 20 条：

```bash
export OMP_NUM_THREADS=1

python edit_memit.py \
  --source counterfact \
  --limit 20 \
  --hparams hparams/MEMIT/qwen2.5-0.5b.yaml \
  --model /root/autodl-tmp/models/Qwen2.5-0.5B-Instruct
```

确认 20 条成功后，运行课程要求的 500 条：

```bash
python edit_memit.py \
  --source counterfact \
  --limit 500 \
  --hparams hparams/MEMIT/qwen2.5-0.5b.yaml \
  --model /root/autodl-tmp/models/Qwen2.5-0.5B-Instruct
```

输出示例：

```text
results/memit_YYYYMMDD_HHMMSS.json
```

## 9. 运行 Task 4：评估

对真实结果计算 ES / PS / NS：

```bash
python evaluate.py \
  results/baseline_*.json \
  results/rome_*.json \
  results/memit_*.json \
  --output results/evaluation_real.json \
  --csv results/metrics_real.csv
```

如果结果文件在 `result/results/` 下：

```bash
python evaluate.py \
  result/results/baseline_20260521_092118.json \
  result/results/rome_20260521_095940.json \
  result/results/memit_20260521_102448.json \
  --output result/results/evaluation_real.json \
  --csv result/results/metrics_real.csv
```

指标含义：

- ES：直接 prompt 的输出是否包含 `target_new`
- PS：同义改写 prompt 的输出是否包含 `target_new`
- NS：无关 locality prompt 的输出是否仍包含 `locality_ground_truth`

## 10. 生成报告 PDF

最终报告 Markdown 位于：

```text
report/final_report.md
report/report.md
```

重新导出 PDF：

```bash
python scripts/build_report_pdf.py
```

输出文件：

```text
report/final_report.pdf
report/report.pdf
```

## 11. 本次实验已得到的真实结果

本项目已经保存了一组真实运行结果：

```text
result/results/baseline_20260521_092118.json
result/results/rome_20260521_095940.json
result/results/memit_20260521_102448.json
result/results/evaluation_real.json
result/results/metrics_real.csv
```

真实评估指标：

| Run | Count | ES (%) | PS (%) | NS (%) |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 10 | 10.0 | 0.0 | 40.0 |
| ROME | 10 | 10.0 | 0.0 | 40.0 |
| MEMIT | 500 | 3.2 | 1.4 | 100.0 |

以下 mock 文件只用于测试流程，不能作为正式实验结果：

```text
baseline_mock.json
rome_mock.json
memit_mock.json
evaluation_mock.json
metrics_mock.csv
```
