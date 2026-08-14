# Changelog

版本号约定：

| 变更类型 | 递增位 |
|---|---|
| `pitfalls.md` 加条目、修正过期信息、补充实例 | patch |
| 新增 reference / asset，或流程与硬规则变动 | minor |
| 新增 skill，或既有 skill 的结构性重写 | major |

`claude plugin marketplace update` 后可对照本文件确认该重读哪一节。

## 1.0.1

- `evals/evals.json` 标注清楚它是**人工核对清单**，不是 `claude plugin eval` 的输入 ——
  官方 harness 要 `evals/**/case.yaml`，撰写时该命令处于 early access 无法验证，故未照帮助文本猜测转换。

## 1.0.0

首个发布版本。

**small-model-training**

- P0–P6 七阶段工作流，19 条硬规则，每阶段带放行条件（gate）
- **P0 客户对齐三轮协议** —— 需求速写（HTML 表单）→《我们的理解》→ 冻结为验收合同；
  含「降低客户 effort 的五条手法」与交付前术语扫描
- **主动选底座** —— 由部署约束反推尺寸上限，检索候选，bake-off 两级实测定稿
- **数据来源优先级** —— 真实数据优先，合成为最后手段；评测集禁止合成数据
- **评测先于训练** —— golden 冻结纪律、三层 baseline、指标金标自检
- **错误分析方法** —— open coding → axial coding → 计频，接归因四选一
- **迭代自省循环** —— 版本自省 + 归因表 + 客户沟通三档契约
- `pitfalls.md` 36 条自测通则 + 5 条外部实践（分节标注，来源与检索日期可追溯）
- `check_dataset.py` 数据门禁脚本（纯标准库）
- 客户需求表单、《我们的理解》模板、训练方案模板、LoRA/Full SFT YAML、SFT 入门 slide
