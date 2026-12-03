# D2 文本分类标注效率实验

TF-IDF 和冻结 MiniLM 共用 `data/prepared/` 下的帖子、训练子集与正文前缀。第一次验证集联调用抽样种子 `0`、训练预算 `10`（百分数）、正文上限 `192`，对应 962 篇训练帖子和 1,698 篇验证帖子。

## 项目目录

| 分块 | 路径 | 用途 |
| --- | --- | --- |
| 课程材料与交接 | `IntroML-FinalProject.pdf`、`D2_Project_Proposal.docx`、`D2_Project_Handoff.md` | 收录课程要求、提案与组内分工，以及实验约定和交接记录。 |
| 环境与数据 | `environment.yml`、`prepare_data.py`、`data/prepared/` | 定义依赖。准备脚本复现固定划分、抽样清单与 48／192 token 正文。 |
| 共用模型实现 | `validation_models.py`、`minilm_features.py` | 实现 TF-IDF、逻辑回归训练与选参，以及 MiniLM 向量提取和缓存。 |
| 正式实验入口 | `run_tfidf.py`、`export_tfidf.py`、`run_minilm.py` | 运行 TF-IDF 和 MiniLM L6 的验证、选参与测试盲预测。 |
| 核验与首轮试跑 | `verify_tfidf.py`、`verify_validation.py`、`run_validation.py` | 复算已保存的结果，以及运行种子 0 的首轮基线检查。 |
| 扩展实验 | `experiments/minilm_l12.py` | 固定 192 token，运行 L12 与 L6 的五档训练预算对照。 |
| 实验产物 | `outputs/` | `*_validation/` 收录验证分数、逐帖预测、选参与核验记录。`*_test_predictions/` 收录正式测试盲预测。`validation_seed0_10pct_192/` 保存首轮试跑。 |
| 本地缓存与 Git 规则 | `.cache/`、`data/embeddings/`、`.gitignore`、`.gitattributes` | 下载文件与向量缓存留在本地。Git 规则定义忽略范围与文件属性。 |

已有命令仍从项目根目录运行，扩展实验的入口集中在 `experiments/`。

## 组员首次使用

克隆仓库后，在含有本 README 的仓库根目录运行下列命令。Conda 环境 `ece4450j-d2` 固定了本次实验用到的 Python、压缩库及关键科学计算和模型库版本。已有课程环境的组员也可以继续使用已验证的 `ece4450j`。

```shell
conda env create -f environment.yml
conda activate ece4450j-d2
python prepare_data.py
python verify_validation.py
python verify_tfidf.py
```

第三条命令首次运行需要联网获取 20 Newsgroups 和指定版本的 MiniLM 分词器。仓库内已保存划分、抽样清单与五个数据文件的 SHA-256。脚本核对这些记录后，在本机补齐训练池、验证集和测试集的三份正文前缀。后续两条命令可检查首轮联调与正式 TF-IDF 的验证结果。 [环境定义](environment.yml) · [数据清单与校验值](data/prepared/summary.json) · [TF-IDF 选参与共同门槛](outputs/tfidf_validation/lock.json)

初始交接版本标记为 `tfidf-handoff-v1`。三个工作分支从这个版本出发：Zhuoyang Xie 使用 `work/tfidf`，Chenkai Ji 使用 `work/minilm`，Youchen Jiang 使用 `work/evaluation`。克隆后用 `git switch work/minilm` 等命令切换到自己的分支。完成一批改动后，选择相关文件执行 `git add`、`git commit` 和 `git push`，再开 Pull Request 合并到 `main`。PR 写明运行命令、数据条件和核验结果。三人复用已提交的数据划分、抽样种子、子词上限和 LR 网格。两条方法均锁定选参后，再由评分负责人对测试盲预测统一打分。

## Zhuoyang Xie 的正式 TF-IDF 结果

两个实验共 18 个条件。192 token 覆盖五档训练预算和三个抽样种子，48 token 增加 10% 预算的三个种子。两个实验复用同一套 10%／192-token 预测。每个条件在 4 个 CPU 线程下运行，分别拟合训练子集的词表、IDF 和三组逻辑回归候选。验证集选出的 C 在 18 个条件下均为 10。两条方法共用的 `C_GRID` 和 `LR_OPTIONS` 定义在 [validation_models.py](validation_models.py)。

| 192-token 训练预算 | 训练标签数 | 验证 Macro-F1 均值 | 三个种子的样本标准差 | 验证准确率均值 |
| --- | ---: | ---: | ---: | ---: |
| 5% | 481 | 0.444346 | 0.003861 | 46.62% |
| 10% | 962 | 0.540795 | 0.008771 | 55.85% |
| 25% | 2,404 | 0.630781 | 0.003158 | 64.39% |
| 50% | 4,808 | 0.683818 | 0.001922 | 69.36% |
| 100% | 9,616 | 0.732163 | 0.000000 | 73.91% |

验证准确率来自 `conditions.csv` 已保存的 `accuracy` 列，按种子 0、1、2 取算术平均。10%／48-token 条件的平均验证准确率为 **38.46%**。首轮试跑的 56.36% 对应 10%／192-token 的单个种子 0，正式表格的 55.85% 对应三个种子的平均。

2026 年 12 月 3 日已完成两种方法的逐帖验证结果对齐。后续工作将检查正则化、截断和错误类型，并在同机复测计算开销。[审查记录与后续实验方案](D2_Project_Handoff.md#2026-年-12-月-3-日审查与后续方案)

100% 档的三个种子选中了相同的全部训练帖子。25%／192-token 的三个验证 Macro-F1 分别为 0.629123、0.628798、0.634422，按完整精度锁定的共同门槛为 **0.6307808362002119**。最终评分时，用每种方法在各档的平均测试 Macro-F1 对照该门槛。10% 档的 48-token 平均验证 Macro-F1 为 0.373711，逐种子计算 192 减 48 后平均为 **+0.167083**。测试正文中有 5,946 / 7,532 篇（78.94%）在上限从 192 降至 48 时实际缩短。 [逐条件指标与耗时](outputs/tfidf_validation/conditions.csv) · [冻结参数和门槛](outputs/tfidf_validation/lock.json)

验证阶段保存了 30,564 条逐帖预测。对每个训练子集重新统计词项和文档频率，18 组词表、IDF 和训练成员哈希全部通过核验。导出器随后用已经选定的 C 重训，每个条件都先复现全部 1,698 条验证预测，再用官方测试正文推断。测试预测共 135,576 行，仅记录输入键、正文哈希及预测类别。 [验证预测](outputs/tfidf_validation/predictions.csv) · [词表、IDF 和 LR 候选记录](outputs/tfidf_validation/run.json) · [验证核查](outputs/tfidf_validation/audit.json)

交给 Youchen Jiang 的输入为下列盲预测表。按 `post_id, method, budget, seed, cap, split` 对齐，待 Chenkai Ji 的正式选参也锁定后，由统一评分流程连接真实标签、生成测试学习曲线并计算达标预算。 [TF-IDF 测试盲预测](outputs/tfidf_test_predictions/predictions.csv) · [导出耗时与验证回放](outputs/tfidf_test_predictions/run.json) · [导出核查](outputs/tfidf_test_predictions/audit.json)

在仓库根目录激活实验环境后，前两条命令核验已有产物，后两条在新目录完整复现。恢复正文后的 TF-IDF 流程可完全离线运行。

```powershell
python verify_tfidf.py
python export_tfidf.py --verify-only
python run_tfidf.py --output-dir outputs/replay_tfidf_validation
python export_tfidf.py --validation-dir outputs/replay_tfidf_validation --output-dir outputs/replay_tfidf_test
```

已在独立临时目录实际执行完整复跑。18 个 C 和共同门槛一致，训练记录、验证预测和测试盲预测的 CSV 均逐字节相同。本阶段由 Codex（GPT-6.2 Astra）辅助实现、运行和复核 Xie 分工下的代码与预测。个人贡献表由组员按实际完成的技术工作填写。

## 首轮验证结果与基线检查

2026 年 11 月 24 日，两条流程均已跑通。两路使用同一组 L2 多分类逻辑回归候选 `C = [0.1, 1, 10]`，各自按验证 Macro-F1 取最高分，同分取较小的 C。

| 方法 | 选定 C | 验证 Macro-F1 | 验证准确率 | 特征处理 | 三个 C 的拟合耗时合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + 逻辑回归 | 10 | 0.5458 | 56.36% | 0.119 秒 | 1.003 秒 |
| 冻结 MiniLM + 逻辑回归 | 1 | 0.6346 | 65.96% | 66.440 秒 | 0.112 秒 |

在同一台 AMD Ryzen 9 8945HX 上，数值计算设为 4 线程。TF-IDF 的 0.119 秒含训练拟合与转换、验证转换。MiniLM 的 66.440 秒为 2,660 篇帖子首次编码的墙钟时间，批量为 32，覆盖分词、前向计算、掩码平均池化和 L2 归一化。下载、模型加载与共享数据准备在计时区间之外。

逐帖核对通过。两路使用相同的训练 ID 与正文，每个验证 ID 在每种方法下恰有一条预测。训练子集产生 11,466 个 TF-IDF 词项，从这 962 篇帖子独立重算的 IDF 与拟合值逐项一致。离线复跑命中了全部 2,660 个向量，训练清单、逐帖预测和指标文件与首次执行逐字节一致。另抽取空正文、短正文和达到上限的正文各一例，已用固定权重重新前向计算并核对缓存向量。

本轮验证集有 44 篇清洗后为空的帖子，两种方法各自为这 44 篇给出了同一个预测类别，TF-IDF 判对 4 篇，MiniLM 判对 1 篇。这是基线检查可报告的一项实际局限。标注节省量需在三个种子的学习曲线和预先锁定的达标规则上计算。

在项目目录和 `ece4450j` 环境中，以下命令分别从保存的预测复算指标，以及用本机缓存重新训练并保存独立的运行记录。

```powershell
python verify_validation.py
python run_validation.py --offline --output-dir outputs/replay_seed0_10pct_192
```

新机器恢复共享输入后，可运行 `python run_validation.py --output-dir outputs/replay_seed0_10pct_192` 获取固定版本权重并在新目录保存结果。若需重新计量首次编码，可通过 `--embedding-cache` 指定一个新的空缓存目录。向量按帖子 ID、输入哈希、长度和编码配置存入 `data/embeddings/minilm_192.sqlite3`。

基线检查可直接使用[验证指标](outputs/validation_seed0_10pct_192/metrics.json)、[配置及分项耗时](outputs/validation_seed0_10pct_192/run.json)、[逐帖预测](outputs/validation_seed0_10pct_192/predictions.csv)、[训练输入记录](outputs/validation_seed0_10pct_192/train_inputs.csv)和[独立核验结果](outputs/validation_seed0_10pct_192/audit.json)。

Codex（GPT-6.2 Astra）协助实现并执行了本次联调及复核。组员可用上述命令复查结果，再按实际工作填写 AI 使用声明和个人贡献记录。

## MiniLM 正式实验

### 验证结果

冻结 MiniLM 与 TF-IDF 共用数据清单、抽样种子和逻辑回归参数网格。下表使用 192 token 的正文上限，每一档汇总种子 0、1、2 在同一验证集上的表现。标准差是三个种子分数的样本标准差。 [18 组逐条件结果](outputs/minilm_validation/conditions.csv)

| 训练标注预算 | 训练标签数 | 验证 Macro-F1 均值 | 验证 Macro-F1 标准差 | 验证准确率均值 |
| --- | ---: | ---: | ---: | ---: |
| 5% | 481 | 0.605526 | 0.004871 | 62.66% |
| 10% | 962 | 0.635614 | 0.001569 | 65.17% |
| 25% | 2,404 | 0.672658 | 0.006173 | 68.75% |
| 50% | 4,808 | 0.694198 | 0.006602 | 70.42% |
| 100% | 9,616 | 0.711553 | 0.000000 | 72.26% |

100% 档的三个种子使用同一批训练帖。固定 10% 标注预算（962 个标签）时，每个种子用相同的训练帖比较两种正文长度。按种子计算 192 减 48，再取平均，MiniLM 验证 Macro-F1 提升 **0.086194**。

| 正文上限 | 验证 Macro-F1 均值 | 验证 Macro-F1 标准差 | 验证准确率均值 |
| --- | ---: | ---: | ---: |
| 48 token | 0.549421 | 0.004847 | 56.81% |
| 192 token | 0.635614 | 0.001569 | 65.17% |

正式运行使用 AMD Ryzen AI 7 H 350、4 个 CPU 线程和批量 32。下表记录首次编码用时，逻辑回归拟合和预测耗时另见运行记录。验证阶段对各训练条件所需的帖子去重后，再加上固定验证集进行编码，向量缓存在 `data/embeddings/formal/`。 [验证运行记录](outputs/minilm_validation/run.json) · [测试导出记录](outputs/minilm_test_predictions/run.json)

| 正文上限 | 训练和验证编码篇数 | 首次编码用时 | 测试编码篇数 | 首次编码用时 |
| --- | ---: | ---: | ---: | ---: |
| 48 token | 4,325 | 29.02 秒 | 7,532 | 32.40 秒 |
| 192 token | 11,314 | 272.87 秒 | 7,532 | 153.85 秒 |

验证阶段已核验 18 组条件、30,564 条验证预测和 57,699 条训练成员记录。导出先复现锁定的验证预测，再生成 135,576 条测试盲预测。正式测试分数和节省标签量由统一评分计算，使用 TF-IDF 锁定的共同门槛 `0.6307808362002119`。 [参数锁](outputs/minilm_validation/lock.json) · [验证核验](outputs/minilm_validation/audit.json) · [测试盲预测](outputs/minilm_test_predictions/predictions.csv) · [导出核验](outputs/minilm_test_predictions/audit.json)

### 固定 192 token 的 L6 与 L12 验证对照

L12 使用 `sentence-transformers/all-MiniLM-L12-v2`，固定修订版 `a50ef00143b4d5391434df20ae11632588ac25be`。两款模型按相同的 192 token 正文、训练帖子名单和逻辑回归参数网格评估。每档在同一批 1,698 篇验证帖上汇总种子 0、1、2，共 15 个条件。表中的标准差是三个种子的样本标准差，差值为 L12 减 L6。

| 训练标注预算 | 训练标签数 | L6 验证 Macro-F1 均值 ± 标准差 | L12 验证 Macro-F1 均值 ± 标准差 | Macro-F1 差值 | L6 验证准确率均值 | L12 验证准确率均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 481 | 0.605526 ± 0.004871 | 0.610011 ± 0.008864 | +0.004485 | 62.66% | 63.00% |
| 10% | 962 | 0.635614 ± 0.001569 | 0.638513 ± 0.005947 | +0.002899 | 65.17% | 65.39% |
| 25% | 2,404 | 0.672658 ± 0.006173 | 0.674342 ± 0.002805 | +0.001685 | 68.75% | 69.00% |
| 50% | 4,808 | 0.694198 ± 0.006602 | 0.697598 ± 0.001218 | +0.003400 | 70.42% | 70.97% |
| 100% | 9,616 | 0.711553 ± 0.000000 | 0.712456 ± 0.000000 | +0.000903 | 72.26% | 72.38% |

两次运行均记录为 AMD Ryzen AI 7 H 350 w/ Radeon 860M、4 个 CPU 线程、批量 32。对相同的 11,314 篇训练和验证帖首次编码，L6 用时 **272.87 秒**，L12 用时 **405.37 秒**。编码时间与分类器拟合时间分开记录。

本节只报告验证结果。L12 的逐条件指标、运行配置、逐帖预测、选参和核验记录保存在独立目录。 [L6 逐条件结果](outputs/minilm_validation/conditions.csv) · [L12 逐条件结果](outputs/minilm_l12_validation/conditions.csv) · [L12 运行记录](outputs/minilm_l12_validation/run.json) · [L12 核验](outputs/minilm_l12_validation/audit.json)

完成 `prepare_data.py` 后，从项目根目录执行。首次编码需要下载固定版本权重，`--verify-only` 使用已保存的结果复算指标。

```powershell
python -m experiments.minilm_l12 --output-dir outputs/replay_minilm_l12_validation
python -m experiments.minilm_l12 --verify-only --output-dir outputs/replay_minilm_l12_validation
```

核验本节保存的结果时可省略 `--output-dir`。要重新测量首次编码用时，可给复跑命令配置新的 `--embedding-cache` 目录。

### 在 PowerShell 中核验或复跑

在仓库根目录激活已安装的实验环境。首次在此克隆中运行时，执行 `prepare_data.py` 恢复用于校验的正文文件。下方以课程环境 `ece4450j` 为例，按环境说明新装的组员可以改用 `conda activate ece4450j-d2`。

```powershell
conda activate ece4450j
python prepare_data.py
```

只核验随仓库提交的结果时，运行下面两条命令。核验读取已保存的预测和正文，复算验证指标并检查盲预测覆盖。

```powershell
python run_minilm.py verify-validation
python run_minilm.py verify-export
```

如需从头复跑，指定新的输出目录。首次训练允许下载固定版本的模型权重。验证运行成功后，同一缓存可供 `export --offline` 使用。

```powershell
$minilmValidationReplay = "outputs/replay_minilm_validation"
$minilmTestReplay = "outputs/replay_minilm_test"

python run_minilm.py validate --output-dir $minilmValidationReplay
python run_minilm.py verify-validation --validation-dir $minilmValidationReplay
python run_minilm.py export --offline --validation-dir $minilmValidationReplay --output-dir $minilmTestReplay
python run_minilm.py verify-export --validation-dir $minilmValidationReplay --output-dir $minilmTestReplay
```

`--validation-dir` 指向导出和核验所用的验证结果及参数锁。已有输出目录受覆盖保护，再复跑时换一对目录名。如果需要重测首次编码，在 `validate` 和 `export` 中用 `--embedding-cache` 指向同一个新的空目录。

## 读取第一轮输入

在本目录的 Python 或 Notebook 中运行以下代码。两条流程调用同一个 `load_inputs`，返回的表以 `post_id` 为索引并按 ID 排序。用 `text` 作为模型输入，`label` 作为监督信号。`post_id` 包含原始主题目录名，只用于关联与核对。

```python
from prepare_data import load_inputs

train = load_inputs("train_pool", seed=0, budget=10, cap=192)
validation = load_inputs("validation", cap=192)
assert (len(train), len(validation)) == (962, 1698)
assert train.index.intersection(validation.index).empty
```

验证集在各抽样种子和预算间共用。TF-IDF 在当前 `train["text"]` 上拟合词表和 IDF，再转换验证正文。训练设置及达标门槛锁定后，用 `load_inputs("test", cap=...)` 取得官方测试输入。

## 从本地缓存复现

首次数据准备会将公开数据集和固定版本的分词器放入仓库下的 `.cache/`。scikit-learn 的下载地址失效时，脚本从数据作者的 MIT 原始地址获取压缩包并校验 SHA-256。缓存就绪后可运行 `python prepare_data.py --offline`。在新目录复现可使用 `python prepare_data.py --offline --output-dir data/rebuild`。重跑到已发布目录会逐文件比对新生成的内容。 [20 Newsgroups 数据说明](https://scikit-learn.org/1.6/datasets/real_world.html#the-20-newsgroups-text-dataset) · [原始数据源](https://people.csail.mit.edu/jrennie/20Newsgroups/) · [固定版本的 MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

## 数据文件与规则

| 文件 | 内容 |
| --- | --- |
| `splits.csv` | 每篇帖子一行，包含 `post_id`、整数 `label`、`split`、`empty_body` 和原文正文子词数 `body_tokens`。 |
| `samples.csv` | 每行表示一个 `post_id` 入选了哪个 `seed` 和 `budget`。同一帖子可出现在多个嵌套预算中。 |
| `prefixes_train_pool.jsonl.gz`、`prefixes_validation.jsonl.gz`、`prefixes_test.jsonl.gz` | 按集合保存 `post_id`、`text_48` 和 `text_192`。训练和验证可分别读取各自的正文。 |
| `summary.json` | 记录清洗设置、种子、类别映射、分词器版本、实际计数、软件版本及五个数据文件的 SHA-256。 |

`fetch_20newsgroups` 移除 headers、footers 和 quotes。`post_id` 由官方分区、主题目录和源文件名组成。按 ID 排序后，以 `42` 为种子，从官方训练集按类别分层划出 15% 作为验证集。训练池、验证集和官方测试集分别有 9,616、1,698、7,532 篇。清洗后为空或只有空白的正文均保留，三个集合分别有 256、44、215 篇。

各档总数取训练池大小乘预算百分数后四舍五入。每个类别先取整数配额，再按小数余数从大到小补足总数，余数相同按类别编号升序。每个种子 `0/1/2` 在各类别内分别洗牌一次，各档取同一顺序的前缀。5%、10%、25%、50%、100% 在每个种子下分别为 481、962、2,404、4,808、9,616 篇。

48 和 192 均以 MiniLM 正文子词计数，特殊 token 另计。计算原文字符位置时显式关闭自动截断和填充。超过上限时按第 48 或 192 个子词的结束字符位置切原文，较短帖子保留完整字符串。生成器逐篇重新编码两个前缀，并核对 token ID 序列与原文对应前缀一致。

2026 年 11 月 23 日在课程环境中完成验收。逐条对照官方帖子的 ID、标签及原文，核对了三个集合的互斥性、各类别的抽样配额、各档的嵌套关系，以及全部 37,692 份正文前缀。一次独立重建的六个输出文件与已发布文件逐字节相同。

本阶段由 Codex（GPT-6.2 Astra）辅助实现和执行数据准备。组员可用上述离线命令复核清单、计数和文件摘要，并在课程要求的贡献记录中登记自己的核验或实验工作。
