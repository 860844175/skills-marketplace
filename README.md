# smt-skills

面向**交付**的 AI 工程 skill 集合，用于 [Claude Code](https://claude.com/claude-code)。

当前收录一个 skill：

| Skill | 做什么 |
|---|---|
| **small-model-training** | 把「一个需求（± 数据）」变成「一版可评测、可复现、可迭代的小模型」。训练引擎为 LLaMA-Factory，目标模型 <8B。 |

## 安装

```bash
claude plugin marketplace add <YOUR_GITHUB_USER>/skills-marketplace
claude plugin install small-model-training@smt-skills
```

## 更新

```bash
claude plugin marketplace update
```

版本变更记录见 [CHANGELOG.md](./CHANGELOG.md)。安装时会记录 `version` 与 `gitCommitSha`，可回滚到指定版本。

---

## small-model-training 是什么

**它是一次整合，不是一套原创方法。** 里面几乎每一条单独拿出来都能在别处找到出处：训练怎么跑，
LLaMA-Factory 官方文档写得比这里全；评测要先于训练建立，Hamel Husain 早已论证；
底座选择比大多数超参重要，是 LoRA Land 的实验结论；质量重于数量，是 LIMA 的发现。

整合本身加的是四样东西：

| | 单独的来源给你 | 整合之后多出来 |
|---|---|---|
| **顺序** | 一堆都对的做法 | 什么时候做哪一条 —— 例如「冻结 golden」必须在「增广数据」之前，反过来做前面全部作废 |
| **门禁** | 建议 | 上一步没做完不许进下一步，且判据可执行（`check_dataset.py` 退出码非 0 就是不许训） |
| **产出物** | 知识 | 每阶段交出什么、给谁看 —— 《我们的理解》给客户签字，评测三件套给自己对账 |
| **回写** | 一次性的经验 | 每踩一个新坑补一条通则，skill 随项目增值 |

### 覆盖范围

```
P0 客户对齐 → P1 Golden+Baseline+选底座 → P2 数据工程 → P3 训练 → P4 评测 → P5 迭代 → P6 交付
 (三轮/验收合同)   (go-no-go + bake-off)      (泄漏门禁)   (预检)  (三件套) (自省归因) (部署门禁)
```

工具型文档通常只覆盖 P3。本 skill 的分量刻意压在 P0 / P1 / P4 / P5 —— 公开的企业微调复盘普遍指出，
项目失败集中在训练之外：数据质量、目标与生产任务不匹配、缺少能衡量真正重要的东西的评测体系。

### 目录

| 文件 | 内容 |
|---|---|
| `SKILL.md` | 主流程：19 条硬规则 + P0–P6 七阶段，每阶段带放行条件 |
| `references/intake.md` | 客户对齐三轮协议、降低客户 effort 的五条手法、任务形态速查、go/no-go 决策树 |
| `references/base-model-selection.md` | 约束反推尺寸上限 → 检索候选 → bake-off 实测定稿 |
| `references/data.md` | 数据来源优先级（真实优先，合成最后）、泄漏门禁、难负例、manifest |
| `references/evaluation.md` | golden 冻结纪律、三层 baseline、错误分析（open/axial coding）、统计纪律 |
| `references/training-ops.md` | 环境形态、超参默认值与调整条件、训前预检、进度监控、迭代自省与沟通契约 |
| `references/pitfalls.md` | 跨项目踩坑账本：36 条自测通则 + 5 条外部实践（分开标注） |
| `references/llamafactory.md` | 数据格式、dataset_info 注册、YAML 配方、导出部署、框架坑点 |
| `references/external-research.md` | 检索外部经验的纪律：触发点、来源优先级、证据卡格式 |
| `references/project-log.md` | 项目档案的格式与检索约定（真实记录写进本地 `project-log.local.md`） |
| `assets/` | 客户需求表单、《我们的理解》模板、训练方案模板、LoRA/Full SFT YAML、SFT 入门 slide |
| `scripts/check_dataset.py` | 数据门禁：格式校验 + 去重 + 泄漏检查 + 分布统计（纯标准库） |

### 不解决什么

- **预训练、≥8B 全参训练、RLHF 全流程** —— 不在范围内
- **云端训练基础设施**（任务提交、成本估算、GGUF 转换、Unsloth 加速）—— 工具型 skill 覆盖得更好，需要时直接用它们
- **提示词工程与 RAG** —— 但 P0 的决策树会先帮你判断该不该微调，很多时候答案是不该

## 依赖

无硬依赖。全部内容为 Markdown + 一个零依赖 HTML 表单 + 一个纯标准库 Python 脚本。

可选增强：若安装了 `huggingface-skills` 系列，检索底座与公开数据集会更省事；未安装时 skill 内提供了
HF / ModelScope REST 的 `curl` 兜底写法。

执行环境要求（不由本 skill 安装）：训练引擎 LLaMA-Factory（文档对齐 v0.9.5+），评测走 vLLM 的 OpenAI 兼容服务。

## 关于版本漂移

`references/llamafactory.md` 中的字段默认值取自 `llamafactory 0.9.6.dev0` 实例核对。
框架更新后可能变化，以你本地 `llamafactory-cli train -h` 为准。

同样地，`pitfalls.md` 第六节标注为外部来源的条目**尚未在本地复现** —— 它们进的是「要注意什么」的
候选名单，不是已验证结论。这条纪律对本 skill 自身同样适用：**看到与你环境不符的结论，以你自己的实测为准。**

## 贡献

这套东西的复利来自持续回写。欢迎以 Issue 或 PR 补充：

- **新的踩坑通则** —— 请写成「一句通则 + 付过学费的实例」，并注明是自测还是外部来源
- **过期信息** —— 框架字段变更、模型选型建议失效、链接失效
- **反例** —— 某条规则在你的场景下不成立，这比新增规则更有价值

## License

MIT
