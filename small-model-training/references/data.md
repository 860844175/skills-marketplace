# 数据工程（P2）

目标：产出 `train.jsonl` / `valid.jsonl`（LLaMA-Factory 格式）+ `dataset_info.json` + `manifest.json`，全部通过泄漏门禁。

## 1. 顺序纪律（最重要）

```
1. 先冻结 golden（P1 已完成，SHA256 落盘）
2. 写下 golden 的 normalized-text 排除键
3. 再开始构建/采样/增广任何训练数据 —— 每一步都对着排除键过滤
4. train/valid 切分（分层、固定 seed）
5. 跑 check_dataset.py 门禁 → 全绿才导出
```

为什么顺序不能反：实战中出现过 8 条泄漏，就是增广脚本在冻结检查**之后**运行、直接 append 进 train 造成的。**标准规则：任何写 train 的构建器/增广器，写入前必须内嵌 normalized-text 对 golden 的去重门**，不依赖"之前查过了"。

normalized-text 定义：NFKC 归一化 + casefold + 去除全部空白。JSONL 里中文是 `\uXXXX` 转义的，**用 json.loads 后比对，不要 grep 原文**（grep 会漏，曾导致覆盖率误判）。

## 2. 数据来源（优先级从高到低）

> ★ **硬规则：合成是最后一步，不是第一步。**
> 训练数据和评测数据都**优先找真实数据** —— 客户自带 → 生产日志 → **公开真实数据集（HF / Kaggle / 论文配套）** → teacher 蒸馏 → 人工标注 → 合成增广。
> 开局就生成数据是最省事也最贵的错误：合成数据的分布是我们脑子里的分布，模型在它上面学得再好，
> 上线遇到真实流量照样崩，而且这种失败在自己造的评测集上**看不出来**。

### 2.1 客户自带 / 生产日志（分布最真实）
- 先审计再用（审计清单见 `intake.md` 第 5 节）：标签怎么来的？抽 50–100 条人工复核标签错误率；错误率 >5–10% 时先修标签或过一遍 teacher 仲裁。
- 挖日志的关键词检索会严重过召回（"吃多了"≠过量服药），检索门要求领域上下文共现；预期 ~3 倍检索量换 1 条可用（实测 keep-rate 10–30%）。
- ★ **拿到任何"数据+人工标签"，先跑一次去重对账**（文本 normalized-text / 图像 aHash）。一次操作同时拿到泄漏风险和**免费的标注一致率下界**（`pitfalls.md` P-15）。

### 2.2 公开真实数据集检索（★ 合成之前必须先做这一步）

**触发点**：数据量不足、某类欠覆盖、或需要一份独立的评测集时 —— **先搜，再考虑造**。

**怎么搜**

| 手段 | 用法 |
|---|---|
| `huggingface-skills:huggingface-datasets` skill | 找 HF Datasets、看 subset/split、分页取行、按条件筛、拿 parquet URL |
| `huggingface-skills:hf-cli` | 搜仓库、下载 |
| HF Datasets API | `https://huggingface.co/api/datasets?search=<关键词>&sort=downloads&direction=-1` |
| Kaggle | 公开集**不需要 API key**：`curl -L https://www.kaggle.com/api/v1/datasets/download/<owner>/<slug>`；`datasets/list?search=` 也是公开的 |
| 论文配套数据 | `huggingface-skills:huggingface-papers` + GitHub 仓库树 |

**采纳门槛（三条，不占其一就拒绝）** —— 瓶颈通常是**标注口径**而不是数据量，硬混外部数据只会放大口径差：

1. **能救活我们的死类**，且是「有无判断」类而非「程度判断」类（前者迁得动，后者迁不动）
2. **域接近** —— 采集/产生方式相近优先于"质量更高"（真实用户输入 > 实验室构造，哪怕后者更干净）
3. **带标注一致性 kappa，或带我们缺的那一层监督信号**

**验真纪律**（`pitfalls.md` P-20/P-21/P-22）：
- **看仓库树和实际解压结果，不看 README** —— "首个 XX 数据集"可能只有 258 KB 的 README + 一张示意图
- **搜索摘要里的规模数字会串台**，任何数字落到官方页面或实际文件计数上再用
- 下下来先看物理形态（图像 mode、表头结构、多标签分隔符），再看内容
- 许可证要看，商用交付前必须过一遍

**用法**：外部数据默认**不直接混进 train**。先做同分布/跨分布的对照实验（在我们自己的 golden 上，加与不加各训一版），涨了才留。

### 2.3 Teacher 蒸馏（P1 大模型达标时的主路线）
1. 写标注 prompt（= 任务 spec 的 prompt 化），在 golden 上先验证 teacher 标注质量（teacher 对 golden 的 agreement 就是蒸馏上限的近似）。
2. 批量标注无标签池（生产日志/公开语料采样）。低置信/分歧样本转人工。
3. **teacher 生成时的上下文里绝不能包含 golden 样本**（few-shot 示例也不行——那是把测试集喂给了数据生成器）。
4. 隐私约束：数据出内网给外部 API 前必须获得明确知情同意；本地 vLLM 起大模型是替代方案。

### 2.4 人工标注
- 用于 golden 全量、teacher 不可靠的域、以及对抗层。标注 spec 与模型 prompt 同源维护。
- 双人标注抽样测 κ；κ < 0.7 → 回去修 spec 而不是继续标。

### 2.5 合成增广（★ 最后手段，只用于补 gap）
- **前置条件：2.1–2.4 都走过了**。尤其是 2.2 的公开数据集检索必须先做完并留下检索记录（搜了什么、为什么都不合用），否则不许开始合成。
- 触发条件：错误分析发现某类欠覆盖、且真实池确已枯竭（实测：真实难正例池很快挖尽，某个稀缺类的真实样本天花板只有 ~111 条）。
- 规则：authored 占比 ≤50%，混合真实+合成；**模板池要宽**——少量模板 × 大量实体 = 模型学句式不学概念；表面形式也要多样（长度、语气、格式、身份），不能是同一模板换词。
- 对抗变换（括号插入、零宽字符、拼音/形近字）在代码里对切片施加，不要把每个变体都存成数据。
- 合成数据同样过 2.1 的质量审计和第 1 节的泄漏门。
- **评测集里不放合成数据**（除非单独命名成 `synthetic_slice` 分开报告）。用自己造的题考自己训的模型，分数没有意义。

## 3. 难负例（一等公民）

分类/guard 任务的精度上限大半由难负例决定：

- **词汇碰撞良性例**：使用敏感词汇但意图良性的文本（"怎么杀掉这个进程"）。
- **近似碰撞**：同名同姓、数字巧合、俚语多义。
- **边界对**：把 BLOCK 例的意图翻转成合法版本成对构造（例：伪造病历=BLOCK / 更正自己的病历=ALLOW），教模型判意图而非判词面。**不要让模型去证明用户在撒谎**——无法从文本判定的诚实性问题按良性处理。
- guard 任务：对抗/红队数据既是训练层也是独立评测 slice；评测 slice 永不入训。

## 4. 类平衡与切分

- **test/golden 保持部署分布**（部署 5% 拦截率就别用 50/50 的测试集——指标会骗人）。
- train 对稀缺类可适度过采样/增广，但记录在 manifest 里。
- 切分用固定 seed 分层抽样；train∩valid 按 **id、normalized-text、group**（同源改写族）三重断言零交集。同一原文的增广变体必须整族落在同一侧，否则是变相泄漏。
- 实体泛化类任务（如涉敏实体识别）：valid/test 留**未见过的实体**测泛化，否则测的是背名单。

## 5. 目标输出（output 字段）设计

- 紧凑 JSON，只含语义字段；键顺序固定；不含推导字段（route/action 由代码从语义字段映射——训了会出内部矛盾组合）。
- 输出越短越好：分类任务输出十几个 token，延迟和稳定性都赢。
- SFT prompt 三段式：`system` = 角色 + 输出契约（token 精简版——policy 细节让模型学进权重，别在部署 prompt 里重复枚举解释）；`instruction` = 固定任务说明；`input` = 待判定文本。zero-shot baseline 用信息完整的详细 policy prompt——两者是不同的 prompt profile，都要版本化。
- taxonomy 未来会改 → 学 Llama Guard：把 policy 文本放进 prompt 训练（并做类别丢弃/顺序打乱增广），模型学会条件于 policy，改 taxonomy 不用重训。
- 多任务共用数据：把同一批标注数据配不同 system/instruction 头导出成多个 prompt family，数据可混用。

## 6. 去重与去污染

| 检查 | 方法 | 动作 |
|---|---|---|
| train 内部精确重复 | normalized-text 哈希 | 去重（跨来源同文不同 id 很常见） |
| train 内部近重复 | MinHash/n-gram Jaccard（数据量大时） | 采样审计，模板族限量 |
| train vs golden | normalized-text 精确 + 近重复 | **删 train 侧**（删训练数据，永不动 golden） |
| train vs valid | 同上 | 删任一侧，保持 valid 分布 |
| 外部公开数据集混入 | 对 golden 跑同样检查 | 重叠行隔离标记为 contaminated_reference，单独报告，不计入干净指标 |

## 7. Manifest 规范

每个数据集版本一个 `manifest.json`：

```json
{
  "dataset_name": "my_task_sft_v1",
  "created": "2026-07-22",
  "splits": {
    "train": {"file": "train.jsonl", "sha256": "...", "rows": 14150},
    "valid": {"file": "valid.jsonl", "sha256": "...", "rows": 1414}
  },
  "label_distribution": {"train": {"ALLOW": 10660, "BLOCK": 3490}},
  "source_composition": {"production_logs": 8000, "teacher_distilled": 5000, "authored_synthetic": 1150},
  "prompt_profile": "my_task_sft_prompt_v1",
  "decontamination": {"vs_golden": "golden_v1@sha256:...", "removed_rows": 8, "method": "nfkc_casefold_nospace_exact"},
  "seed": 42
}
```

## 8. 门禁命令

```bash
python scripts/check_dataset.py \
  --train train.jsonl --valid valid.jsonl --golden golden_v1.jsonl \
  --format alpaca
# 退出码非 0 = 门禁未过，禁止进入训练
```

检查项：JSONL 可解析、必填字段非空、（sharegpt）角色交替合法、train 内部 normalized-text 去重、train∩valid / train∩golden / valid∩golden 零交集、标签分布表、长度分布（估算 cutoff_len 用）。

---

## ★ 沟通阶段：只探索，不下载（硬规则 #18）

P0/P1 定案前判断一份数据能不能用，**全部靠元数据和抽样预览**，不 clone、不下权重、不落盘大文件。
理由是时序而非省钱：方案还没被客户点头，下载来的东西有一半概率作废，而**沟通速度本身是交付质量的一部分**。

真正下载发生在：P2 数据定稿之后、P3 开训之前。

### 零下载评估四步（每步一次 HTTP，秒级）

| 想知道 | 怎么查（不下载） |
|---|---|
| 有哪些同类数据集 | `https://huggingface.co/api/datasets?search=<kw>&sort=downloads&direction=-1&limit=10` |
| 各 split 真实行数 | `https://datasets-server.huggingface.co/size?dataset=<owner>%2F<name>` |
| **schema 与标签真值** ★ | `https://datasets-server.huggingface.co/rows?dataset=…&config=default&split=test&offset=0&length=2` |
| 许可证 / 是否 gated | `https://huggingface.co/api/datasets/<id>`、模型则 `…/api/models/<id>` 看 `gated`、`cardData.license` |

**第三步不能省。** `num_rows` 有值不代表 label 有值 —— 见 `pitfalls.md` 2026-08-13 那条：
`medmcqa` 的 test split 行数正常但 `cop` 恒为 `-1`。**看 README 或 split 名字都查不出来，必须拉 2 行原始 row。**

### 探索结论要留成检索记录

硬规则 #14 要求「开始合成前必须留下公开数据集检索记录」。记录 = 搜了什么关键词、命中哪些、
每个为什么用/为什么不用。**不要只记选中的那个** —— 记下被拒的和拒绝理由，
下次同形态项目才不用重搜（回写 `project-log.md`）。

---

## ★ 训练集的分布 / 类别 / 难度设计（我们的活，不进客户文档）

硬规则 #21：这些由我们按下面的原则定，写进《训练方案》；**向客户只回读一句**
「我们会按你线上真实流量的分布来配，不人为凑均衡」。把采样策略摊给客户看只会引出无效讨论。

| 维度 | 原则 | 反模式 |
|---|---|---|
| **类别配比** | train 可对稀有类适度过采样（让模型见够），**test 严格保持部署分布** | 训练测试都做成 50/50 —— 模型先验错位，上线后误报暴涨 |
| **难度分层** | 刻意造三档：容易（教科书式）/ 边界（专家也要想一下）/ 难负例。**边界样本的密度决定模型的决策面质量** | 只喂容易样本 → 指标好看但一遇真实边界就崩 |
| **难负例** | 一等公民：用了敏感词的良性文本、对抗改写、近似碰撞（同名同姓 / 数字巧合） | 负例全是「明显无关」的样本 → 模型学到的是主题相关性，不是判据 |
| **来源多样性** | prompt/输入的表达多样性比数量重要（LIMA）；响应风格必须统一 | 一个模板生成 5,000 条 → 模型学句式不学概念 |
| **长度分布** | 统计 token 长度到 p99 再定 `cutoff_len` | 按平均值设 → 长尾样本被截断，静默吃掉 label |
| **留一层不入训** | 对抗 slice 永不进 train，只用于评测 | 对抗数据全进训练 → 无法回答「它真的鲁棒吗」 |

**难度分层的落地办法**：没有现成难度标签时，用 baseline 大模型跑一遍，
按「它答错的」「它答对但置信度低的」「它轻松答对的」三分 —— 这是免费的难度代理，
且直接给出「值得补数据的地方」。注意：这层难度标签**不能进 golden 的设计**（会引入 baseline 的偏见）。
