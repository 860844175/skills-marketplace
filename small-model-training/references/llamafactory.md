# LLaMA-Factory 实操参考（小模型 SFT 为主）

> 适用版本：v0.9.5+（2026-05，Python ≥3.11，transformers v5 兼容）。仓库已改名 `hiyouga/LlamaFactory`（旧 URL 重定向）。
> 本文覆盖：数据格式 → dataset_info 注册 → 训练 YAML → 超参 → 合并导出 → 推理评测 → 坑点清单。

## 目录
1. [数据格式](#1-数据格式)
2. [dataset_info.json 注册](#2-dataset_infojson-注册)
3. [训练 YAML 配方](#3-训练-yaml-配方)
4. [超参速查表](#4-超参速查表)
5. [LoRA vs Full 决策](#5-lora-vs-full-决策)
6. [合并 / 导出 / 部署](#6-合并--导出--部署)
7. [批量推理与评测](#7-批量推理与评测)
8. [坑点清单（必读）](#8-坑点清单必读)
9. [OOM 阶梯](#9-oom-阶梯)

---

## 1. 数据格式

支持 JSON / JSONL / CSV / Parquet / Arrow。两种 formatting：

### Alpaca（默认，单轮任务首选）

```json
{
  "system": "系统提示（可选，推荐显式写）",
  "instruction": "任务指令（必填）",
  "input": "用户输入（可选）",
  "output": "目标输出（必填）",
  "history": [["轮1用户", "轮1助手"]]
}
```

- 最终 user prompt = `instruction + "\n" + input`（直接拼接）。
- `history` 中的助手回复**也会计算 loss**；只想训最后一轮加 `mask_history: true`。
- 垂直分类/guard 任务惯例：`system` 放角色+输出契约，`instruction` 放固定任务说明，`input` 放待判定文本，`output` 放**紧凑 JSON（只含语义字段，不含可派生字段）**。

### ShareGPT（多轮 / 工具调用 / 多模态首选）

```json
{
  "conversations": [
    {"from": "human", "value": "..."},
    {"from": "gpt", "value": "..."}
  ],
  "system": "...",
  "tools": "工具 schema 的 JSON 字符串"
}
```

- **严格角色交替**：`human`/`observation` 必须在奇数位，`gpt`/`function_call` 在偶数位；不合规的样本**静默丢弃**（日志里有 "skipped invalid example"，务必检查）。
- loss 只算偶数位（assistant/function）消息。
- OpenAI messages 风格可通过 `tags` 重映射支持（`role_tag: "role"`, `content_tag: "content"` 等）。

### 多模态字段

- 记录级加 `"images": ["path.jpg"]`（`videos`/`audios` 同理），文本中 `<image>` 占位符数量必须与列表长度一致，**不一致直接报错**。
- 路径相对 `dataset_dir` 或绝对路径。必须用 VLM 底座 + 对应模板（如 `qwen3_vl`）。

### 偏好 / 其他 stage 数据

- DPO/ORPO/SimPO：`instruction/input` + `chosen` + `rejected`，注册时加 `"ranking": true`。
- KTO：正常 conversations + `"kto_tag": true|false`。
- 增量预训练（`stage: pt`）：`{"text": "..."}`，columns 映射 `{"prompt": "text"}`。
- 推理模型 CoT：把思维链放在 output 里 `<think>...</think>最终答案`。

---

## 2. dataset_info.json 注册

自定义数据必须注册（文件名必须叫 `dataset_info.json`，放在 `dataset_dir` 下；**写错成 data_info.json 会找不到数据集**）：

```json
{
  "my_task_train": {
    "file_name": "train.jsonl",
    "formatting": "alpaca",
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "response": "output",
      "system": "system"
    }
  },
  "my_task_valid": {
    "file_name": "valid.jsonl",
    "formatting": "alpaca",
    "columns": {"prompt": "instruction", "query": "input", "response": "output", "system": "system"}
  }
}
```

- YAML 里 `dataset: my_task_train`（逗号分隔可混多个数据集，如混入通用数据防遗忘）。
- 也可 `hf_hub_url: org/dataset` 直接从 HF 拉。
- `dataset_dir` 用相对路径或在服务器上可用的路径；**不要把本机绝对路径写进 YAML**（换机器即坏）。

---

## 3. 训练 YAML 配方

### LoRA SFT（第一版模型的默认起点）

```yaml
### model
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507   # 换成实际底座
trust_remote_code: true
flash_attn: auto            # 装了 flash-attn 会自动用 fa2

### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 16               # 垂直任务常用 16–64；默认 8
lora_alpha: 32              # 惯例 = 2 × rank
lora_dropout: 0.05
lora_target: all            # all = 所有 linear 层，推荐

### dataset
dataset: my_task_train
eval_dataset: my_task_valid # 优先用命名 valid 集而非 val_size（切分可复现）
template: qwen3_nothink     # ★ 必须匹配底座，见坑点 #1
cutoff_len: 1024            # ≥ p99(prompt+response) token 数，先量再定
preprocessing_num_workers: 16
dataloader_num_workers: 4

### output
output_dir: saves/my_task/lora/v1
logging_steps: 10
save_steps: 200
plot_loss: true
overwrite_output_dir: true
save_only_model: false      # false 才能断点续训
report_to: wandb            # 注意：W&B project 只能用环境变量 WANDB_PROJECT 设置
run_name: my_task_lora_v1

### train
per_device_train_batch_size: 8    # 0.5–2B 可 8–16；4B 视显存 2–8
gradient_accumulation_steps: 4    # 有效 batch = bs × accum × GPU 数，目标 32–128
learning_rate: 1.0e-4             # LoRA 典型 5e-5 – 2e-4
num_train_epochs: 3.0             # 小数据(<10k)可 3–5，配合 eval_loss 早停判断
lr_scheduler_type: cosine
warmup_ratio: 0.05
bf16: true
seed: 42

### eval
per_device_eval_batch_size: 1     # 评测比训练更容易 OOM
eval_strategy: steps
eval_steps: 200
```

### Full SFT（LoRA 达标后想再抬上限，或大改域/格式时）

关键差异：

```yaml
finetuning_type: full
learning_rate: 1.0e-5             # full 典型 5e-6 – 2e-5；≤1B 可到 2–4e-5
num_train_epochs: 2.0
per_device_train_batch_size: 4
gradient_accumulation_steps: 8
weight_decay: 0.05
# 多卡：deepspeed: examples/deepspeed/ds_z2_config.json（或 ds_z3）
```

### 运行命令

```bash
llamafactory-cli train my_config.yaml
# 命令行内联覆盖参数：
llamafactory-cli train my_config.yaml learning_rate=5e-5 num_train_epochs=2
# 单机多卡（DeepSpeed 必须）：
FORCE_TORCHRUN=1 CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli train my_config.yaml
```

---

## 4. 超参速查表

| 参数 | LoRA | Full | 说明 |
|---|---|---|---|
| learning_rate | 1e-4（5e-5–2e-4） | 1e-5（5e-6–2e-5） | rank 越高 lr 取低段；≤1B full 可上探 |
| epochs | 3（小数据 3–5） | 2 | 用 eval_loss 回弹判断过拟合，别只看 train loss |
| lora_rank / alpha | 16/32 起步，难任务 32–64 | — | alpha = 2×rank |
| cutoff_len | 量完 token 分布再定；p99 上取整 | 同左 | 截断会吃掉 label，见坑点 #2 |
| 有效 batch | 32–128 | 32–128 | bs × grad_accum × n_gpu |
| warmup_ratio | 0.05–0.1 | 0.05–0.1 | |
| scheduler | cosine | cosine | |
| 精度 | bf16 | bf16 | |
| seed | 固定并写进 manifest | 同左 | |

显存参考：bf16 LoRA 下 4B@cutoff 2048 约 12–16GB；7B LoRA 约 16GB；0.5–2B 可直接大 batch。

---

## 5. LoRA vs Full 决策

**默认 LoRA 先行**：便宜、快、小数据(<10–50k)下遗忘更少、可多任务共用底座换 adapter。r16/α32 + `lora_target: all` 已能覆盖大多数垂直任务；不达标先升 rank 到 32–64 再考虑 full。

**Full 值得上的情形**：域偏移大（新语言/新词表/长 taxonomy 的 guard 任务）、数据 ≥100k、LoRA 已到平台且离目标有差距。≤4B 的 full 成本可接受（1–2 张 80G 卡 ZeRO-2/3 即可），所以小模型上 full 是现实选项，可作为 LoRA 达标后的对照实验。

实战数据：0.8B 上 LoRA (r16/α32/lr 2e-4/5ep) 先出 v1 上榜，full (lr 1e-5/2ep) 作第二阶段对照。

---

## 6. 合并 / 导出 / 部署

```yaml
# merge_lora.yaml
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
adapter_name_or_path: saves/my_task/lora/v1
template: qwen3_nothink        # 与训练一致
trust_remote_code: true
export_dir: saves/my_task_merged_v1
export_size: 5
export_device: cpu
export_legacy_format: false
```

```bash
llamafactory-cli export merge_lora.yaml
```

- **硬规则：不能把 LoRA 合并进量化模型**（GPTQ/AWQ/bnb）；QLoRA 训出的 adapter 也要合并进 fp16/bf16 原始底座。
- 合并后是标准 HF 目录，`vllm serve saves/my_task_merged_v1` 直接起 OpenAI 兼容服务；这是评测和生产的标准路径。
- 需要量化再单独跑一次 export（`export_quantization_bit` + `export_quantization_dataset`）。

---

## 7. 批量推理与评测

垂直任务的标准评测环（官方也推荐）：

```bash
# 1. 合并 LoRA（见上）
# 2. vLLM 批量推理评测集
#    注意：这个 scripts/ 是 LLaMA-Factory 仓库自带的，不是本 skill 的 scripts/
python <LLaMA-Factory仓库>/scripts/vllm_infer.py \
  --model_name_or_path saves/my_task_merged_v1 \
  --dataset my_eval_set --template qwen3_nothink \
  --max_new_tokens 256 --batch_size 1024 \
  --save_name preds.jsonl
# 输出 {"prompt","predict","label"} → 3. 用自己的 scorer 算任务指标
```

- 或起服务打点：`API_PORT=8000 llamafactory-cli api cfg.yaml`（`infer_backend: vllm`），走 OpenAI 协议接自己的评测 harness——**推荐**，因为 prompted baseline、外部 API 模型、SFT 模型可以走同一条评测代码，只换 endpoint。
- 内置 `llamafactory-cli eval`（MMLU/C-Eval/CMMLU）只用于**通用能力回归检查**（确认没把底座练废），不用于垂直任务质量。
- 测延迟：串行请求（并发=1）+ 预热，否则数字没意义。

---

## 8. 坑点清单（必读）

1. **模板错 = 模型废**。最常见故障。`template` 无默认值，必须与底座精确匹配，且**训练/chat/export/api 四处一致**。Qwen3-Instruct-2507 → `qwen3_nothink`，Qwen3 思考版 → `qwen3`，Qwen2.5 → `qwen`，Llama-3.2 → `llama3`，Gemma-3 → `gemma3`，base（非 instruct）→ `default`。完整表见 `src/llamafactory/data/template.py`。
2. **cutoff_len 联合截断 prompt+response**：prompt 太长时 response 被截掉，样本贡献零 loss 还不报错。训前必须统计 token 长度分布，cutoff_len ≥ p99。
3. **训前肉眼检查预处理样例**：LLaMA-Factory 启动时会打印一条 decode 后的 `inputs`/`labels`（-100 = masked）。确认 label 落在 response 上、EOS 在、模板渲染正确，再开长跑。**这一步 30 秒，能避免报废一整次训练。**
4. **packing**：普通 `packing: true` 样本间会互相注意（污染）；SFT 要用 `neat_packing: true`（块对角 mask）。数据很少时别开 packing。个别 transformers 版本 fa2+neat_packing 有 shape bug，遇到 mask dtype 错误退回 `flash_attn: sdpa`。
5. **ShareGPT 角色交替不合规 → 样本静默丢弃**。训完发现数据量对不上先查这里；开训前核对日志里的样本数。
6. **Qwen3 系思考模式**：默认吐 `<think>` 块，会撞爆严格 parser/短 max_tokens。评测时显式关闭（`enable_thinking=False` / `_nothink` 模板），且用显式开关而非按模型名猜。
7. **断点续训**要求 `save_only_model: false`；恢复时别改数据集/步数。
8. **W&B project 无法在 YAML 里设置**（只有 run_name）；必须在 launcher 里 `export WANDB_PROJECT=...`，否则全掉进默认 `huggingface` project。
9. **注册文件必须叫 `dataset_info.json`**；YAML 里不要写本机绝对路径。
10. **不要从模型名后缀推断模态**（Qwen3.5 主线无 -VL 后缀但带视觉）；查 HF model card / config。
11. **loss 解读**：正常 SFT loss 几百步内快速下降后变平，落在 ~0.5–1.5；趋近 0 = 背题（epoch 多/lr 高）；从头就平 = label 全被 mask（cutoff/格式 bug）或 lr 过低。格式高度模板化的数据训多了会导致推理时复读——混 5–10% 通用指令数据缓解。
12. **eval 比 train 容易 OOM**：`per_device_eval_batch_size: 1`。
13. **杀 vLLM 服务别用 `pkill -f "vllm serve <model>"`**（自匹配自杀，exit 144）；记 PID 再 kill。

---

## 9. OOM 阶梯

按顺序逐级尝试，每次只动一层：

1. `per_device_train_batch_size: 1` + 提高 `gradient_accumulation_steps`
2. 降 `cutoff_len`（先确认不截 label）
3. `gradient_checkpointing: true`（多数路径默认已开）
4. `flash_attn: fa2` / `enable_liger_kernel: true`
5. full → LoRA
6. LoRA → QLoRA（`quantization_bit: 4` + `quantization_method: bitsandbytes`）
7. `deepspeed: ds_z2_config.json` → `ds_z3_config.json` → `ds_z3_offload_config.json`（注意：ZeRO-3 与量化/QLoRA 不兼容，QLoRA 用 ZeRO-2+offload）
8. `optim: paged_adamw_8bit`

---

## 参考源

- 数据格式：github.com/hiyouga/LLaMA-Factory/blob/main/data/README.md
- 示例配置：`examples/train_lora/qwen3_lora_sft.yaml`、`examples/train_full/`、`examples/merge_lora/`、`examples/deepspeed/`
- 参数全表：llamafactory.readthedocs.io/en/latest/advanced/arguments.html
- 模板注册表：`src/llamafactory/data/template.py`
- 官方 FAQ：github issue #4614；cutoff_len #5827；packing #4744/#5601；eval OOM #6676
