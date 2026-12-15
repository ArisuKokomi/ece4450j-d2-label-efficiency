# D2 文本分类标注效率实验

## 最终评估 · Team 07 / Youchen Jiang

已按方案 B 对 `d97cf5e` 冻结的四份测试盲预测统一评分。66 个条件各覆盖相同的 7,532 篇官方测试帖，共 497,112 行。下文实验日志中的“待评分”描述的是当时的交接状态。

| 192-token 方法 | 首次达标档位 | 训练标签 | 含验证的总标签 | 该档测试 Macro-F1 均值 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 100% | 9,616 | 11,314 | 0.651776 |
| 冻结 MiniLM L6 | 25% | 2,404 | 4,102 | 0.641125 |
| 次线性 TF-IDF（方案 B） | 100% | 9,616 | 11,314 | 0.659209 |
| TF-IDF + L6（方案 B） | 10% | 962 | 2,660 | 0.633121 |

共同门槛是 25% 档 TF-IDF 在验证集上的三个种子平均值 `0.6307808362002119`。按各已测档的平均测试 Macro-F1 判定，正式主对照节省 **7,212 个训练标签（75%）**；计入双方固定的 1,698 个验证标签后节省 **63.74%**。五档测试中 L6 均领先，差距由 0.1986 收窄到 0.0139。100% 档的验证集排序与官方测试集不同。[各条件与达标预算](outputs/final_evaluation/) · [学习曲线与全量准确率（报告第 3 页）](report/Team07_D2.pdf#page=3)

在 10% 预算下，5,946 / 7,532 篇测试帖的前缀实际缩短。192 减 48 的平均测试 Macro-F1 为 TF-IDF +0.148972、L6 +0.068905。95% 配对 bootstrap 区间分别为 [0.141267, 0.156586]、[0.062204, 0.075826]。每次重采样在所有种子与方法间共用同一组帖子。正式两种方法的 18 条件同机分项计时合计 116.19 秒和 606.80 秒。[逐种子变化](outputs/final_evaluation/length_by_seed.csv) · [配对区间](outputs/final_evaluation/paired_bootstrap.csv) · [同机成本](outputs/same_machine_timing/summary.csv)

**交付文件**包括[英文 PDF 报告](report/Team07_D2.pdf)、[报告生成源文件](report/build_report.py)、[验证集配对诊断与八个案例](outputs/validation_diagnostics/analysis.md)、[团队幻灯片](presentation/team07_d2.pptx)及[英文讲稿与个人问答](presentation/speaker_script_and_qa.md)。第 1–13 页的备注包含分角色口播与计时提示。第 13 页点击 “Click for experiment details” 可打开隐藏的答疑目录，按主题查找 19 个问题和对应实验。报告内附贡献表、AI 使用说明和项目引用，供三位成员复核署名和陈述。

**复算顺序。** 在仓库根目录激活下文的 Conda 环境。第一条从已发布盲预测独立重放评分，输出目录需为新目录；已提交的正式结果保存在 `outputs/final_evaluation`。第二条从正式评分表绘图。第三条重建验证集诊断，有本机 `prefixes_validation.jsonl.gz` 时也会重新检查八个案例的原文片段；需要恢复正文时先执行 `python prepare_data.py`。以上评分和绘图均无需重训模型。

```shell
python score_test.py --output-dir outputs/replay_evaluation
python -m experiments.plot_final_evaluation
python -m experiments.validation_diagnostics --output-dir outputs/replay_validation_diagnostics
```

数据与模型版本、训练流程及同机计时的复现命令见下文。报告以仓库中的正式结果为准，图表直接嵌入 PDF。上面的绘图命令用于单独导出图片，生成报告无需这些图片。

**重新生成报告（可选）。** 在项目根目录使用 Python 3.10 或更高版本。仅生成报告需要 ReportLab，复算模型和评分不需要这一依赖。

```shell
python -m pip install reportlab==4.4.10
python report/build_report.py
```

脚本读取 `data/prepared`、`outputs` 下的清单、预测和评分表，检查达标档位与主题分数后写入 `report/Team07_D2.pdf`。如本地已有正文前缀，还会复核词表覆盖率。Windows 默认从系统字体目录读取 Calibri、Georgia 和 Consolas。其他环境可将 `D2_FONT_DIR` 指向含同名字体文件的目录。图表和表格由数据生成，文字中的固定结论对应本次已锁定的实验，换用新数据时需一并复核。

TF-IDF 和冻结 MiniLM 共用 `data/prepared/` 下的帖子、训练子集与正文前缀。第一次验证集联调用抽样种子 `0`、训练预算 `10`（百分数）、正文上限 `192`，对应 962 篇训练帖子和 1,698 篇验证帖子。

## 项目目录

| 分块 | 路径 | 用途 |
| --- | --- | --- |
| 课程材料与交接 | `IntroML-FinalProject.pdf`、`D2_Project_Proposal.docx`、`D2_Project_Handoff.md` | 收录课程要求、提案与组内分工，以及实验约定和交接记录。 |
| 环境与数据 | `environment.yml`、`prepare_data.py`、`data/prepared/` | 定义依赖。准备脚本复现固定划分、抽样清单与 48／192 token 正文。 |
| 共用模型实现 | `validation_models.py`、`minilm_features.py` | 实现 TF-IDF、逻辑回归训练与选参，以及 MiniLM 向量提取和缓存。 |
| 正式实验入口 | `run_tfidf.py`、`export_tfidf.py`、`run_minilm.py` | 运行 TF-IDF 和 MiniLM L6 的验证、选参与测试盲预测。 |
| 核验与首轮试跑 | `verify_tfidf.py`、`verify_validation.py`、`run_validation.py` | 复算已保存的结果，以及运行种子 0 的首轮基线检查。 |
| 补充实验 | `experiments/` | L6 与 L12 的对照、拼接消融、扩展 `C` 网格（`regularization_grid.py`）、TF-IDF 特征消融（`tfidf_feature_ablation.py`）、方案 B 盲预测导出（`plan_b_candidates.py`）与同机计时（`same_machine_timing.py`）。 |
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

### 逻辑回归参数

正式 TF-IDF、MiniLM L6 和 MiniLM L12 都试 `C = [0.1, 1, 10]`，每组按验证 Macro-F1 选最高分，同分取较小的 `C`。`C` 越大，L2 正则化越弱。

三种方法的其他 LR 设置相同，使用 `solver=lbfgs`、`penalty=l2`、`fit_intercept=True`、`tol=1e-4`、`max_iter=1000`。配置见 [validation_models.py](validation_models.py)。

下表为 192 token 的实际入选值。每格依次对应种子 0、1、2。

| 训练预算 | TF-IDF | MiniLM L6 | MiniLM L12 |
| --- | --- | --- | --- |
| 5% | 10 / 10 / 10 | 1 / 10 / 10 | 10 / 10 / 1 |
| 10% | 10 / 10 / 10 | 1 / 10 / 10 | 1 / 10 / 10 |
| 25% | 10 / 10 / 10 | 1 / 1 / 1 | 1 / 1 / 1 |
| 50% | 10 / 10 / 10 | 1 / 10 / 1 | 1 / 1 / 1 |
| 100% | 10 / 10 / 10 | 1 / 1 / 1 | 1 / 1 / 1 |

48 token、10% 预算下，TF-IDF 为 **10 / 10 / 10**，L6 为 **1 / 1 / 10**。L12 实验使用 192 token。逐组结果见 [TF-IDF](outputs/tfidf_validation/conditions.csv)、[L6](outputs/minilm_validation/conditions.csv) 和 [L12](outputs/minilm_l12_validation/conditions.csv)。

### 验证结果

在同样的 192-token 正文与数据划分上，L6 和 L12 的验证结果如下。每档汇总种子 0、1、2，标准差为样本标准差。

| 训练标注预算 | 训练标签数 | L6 验证 Macro-F1 均值 ± 标准差 | L12 验证 Macro-F1 均值 ± 标准差 | Macro-F1 差值 | L6 验证准确率均值 | L12 验证准确率均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 481 | 0.605526 ± 0.004871 | 0.610011 ± 0.008864 | +0.004485 | 62.66% | 63.00% |
| 10% | 962 | 0.635614 ± 0.001569 | 0.638513 ± 0.005947 | +0.002899 | 65.17% | 65.39% |
| 25% | 2,404 | 0.672658 ± 0.006173 | 0.674342 ± 0.002805 | +0.001685 | 68.75% | 69.00% |
| 50% | 4,808 | 0.694198 ± 0.006602 | 0.697598 ± 0.001218 | +0.003400 | 70.42% | 70.97% |
| 100% | 9,616 | 0.711553 ± 0.000000 | 0.712456 ± 0.000000 | +0.000903 | 72.26% | 72.38% |

在 10% 预算下，L6 将正文上限从 48 提到 192 token，平均验证 Macro-F1 从 0.549421 提高到 0.635614。对同样的 11,314 篇训练和验证帖首次编码，L6 用时 **272.87 秒**，L12 用时 **405.37 秒**。记录见 [L6 运行配置](outputs/minilm_validation/run.json) 和 [L12 运行配置](outputs/minilm_l12_validation/run.json)。

正式 L6 的参数选择和测试盲预测已保存。统一评分使用 TF-IDF 锁定的门槛 `0.6307808362002119`。 [L6 参数锁](outputs/minilm_validation/lock.json) · [L6 测试盲预测](outputs/minilm_test_predictions/predictions.csv) · [L12 验证核验](outputs/minilm_l12_validation/audit.json)

### 复现

在仓库根目录激活课程环境并完成 `python prepare_data.py` 后，可核验已有结果。

```powershell
python run_minilm.py verify-validation
python run_minilm.py verify-export
python -m experiments.minilm_l12 --verify-only
```

从头复跑时指定新的输出目录。首次编码会下载固定版本的模型权重。

```powershell
python run_minilm.py validate --output-dir outputs/replay_minilm_validation
python run_minilm.py export --validation-dir outputs/replay_minilm_validation --output-dir outputs/replay_minilm_test
python -m experiments.minilm_l12 --output-dir outputs/replay_minilm_l12_validation
```

## 消融实验 · TF-IDF、MiniLM 与两者拼接

统一 `C=1` 的目的是在同一 LR 设置下比较特征。正式 TF-IDF 选中的是 `C=10`，固定为 `1` 会压低它在本对照中的分数。这次让每种方法在同一套网格 `[0.1, 1, 10]` 中独立选 `C`。

### 同一网格下的结果

三组共用 192-token 正文和同一批训练帖。每个预算、每个种子都在训练子集内使用相同的分层三折（随机种子 42），选平均 Macro-F1 最高的 `C`，同分取较小值。TF-IDF 的词表和 IDF 在每折的训练部分拟合。选好 `C` 后用整个训练子集重训，再在同一批 1,698 篇验证帖上评分。

拼接组把同一帖子的 TF-IDF 和冻结 MiniLM L6 的 384 维向量一同输入一个 LR。每格第一行是种子 **0 / 1 / 2** 选中的 `C`，第二行是平均 **验证准确率 / Macro-F1**。100% 档的三个种子使用同一份训练数据。

| 训练预算 | 标签数 | TF-IDF | MiniLM L6 | TF-IDF + MiniLM L6 |
| --- | ---: | --- | --- | --- |
| 5% | 481 | C=10 / 10 / 10<br>46.62% / 0.4443 | C=10 / 10 / 10<br>62.09% / 0.6044 | C=10 / 10 / 10<br>64.57% / 0.6245 |
| 10% | 962 | C=10 / 10 / 10<br>55.85% / 0.5408 | C=1 / 10 / 10<br>65.17% / 0.6356 | C=10 / 10 / 10<br>68.12% / 0.6656 |
| 25% | 2,404 | C=10 / 10 / 10<br>64.39% / 0.6308 | C=1 / 1 / 10<br>68.24% / 0.6685 | C=10 / 10 / 10<br>71.44% / 0.7027 |
| 50% | 4,808 | C=10 / 10 / 10<br>69.36% / 0.6838 | C=1 / 1 / 1<br>70.55% / 0.6939 | C=10 / 10 / 10<br>74.73% / 0.7392 |
| 100% | 9,616 | C=10 / 10 / 10<br>73.91% / 0.7322 | C=1 / 1 / 1<br>72.26% / 0.7116 | C=10 / 10 / 10<br>76.80% / 0.7611 |

拼接在 5 档预算取得最高准确率，在 5 档取得最高 Macro-F1。全量标签时，拼接的准确率比两组单特征中较高者高 **2.89 个百分点**。

### 原版 L6 的错例与拼接后的变化

100% 训练预算、种子 0、192 token 下，原版 L6 错分了 **471 篇**。典型混淆如下，箭头从真实类别指向原版预测。

| 主题 | 混淆方向 | 原版错分 | 拼接纠正 |
| --- | --- | ---: | ---: |
| 宗教 | 宗教讨论 → 基督教讨论 | 19 | 5 |
| 电脑硬件 | PC → Mac / Mac → PC | 11 / 10 | 3 / 7 |
| 车辆 | 摩托车 → 汽车 / 汽车 → 摩托车 | 10 / 9 | 1 / 4 |

在同一批验证帖上，拼接纠正了 **123** 篇，原先答对的帖子中有 **46** 篇变为错分，净多答对 **77** 篇。这组重新选参的纯 L6 与正式 L6 的逐帖预测一致。

| 帖子 ID | 真实类别 | 原版 L6 | 拼接后 | 正文线索 |
| --- | --- | --- | --- | --- |
| 51676 | `comp.sys.mac.hardware` | `comp.sys.ibm.pc.hardware` | `comp.sys.mac.hardware` | 讨论 `IIsi` 的内存升级。内存和针脚是两类硬件帖的共同话题，`IIsi` 指向具体的 Mac 机型。 |
| 103203 | `rec.autos` | `rec.motorcycles` | `rec.autos` | 提到 `MX-6`、尾灯密封垫和经销商。维修话题容易与摩托车混淆，车型给出了汽车线索。 |
| 83516 | `talk.religion.misc` | `soc.religion.christian` | `talk.religion.misc` | 谈论 `Christian terrorism` 和宗教极端主义，属于对宗教与社会议题的讨论。 |
| 51620 | `comp.sys.mac.hardware` | `comp.sys.ibm.pc.hardware` | `comp.sys.mac.hardware` | 问技术支持 `desktop rebuild`。纯 TF-IDF 判作 `comp.os.ms-windows.misc`，拼接判回 Mac 硬件。 |

MiniLM 给 LR 提供了内存升级、车辆维修这类较宽的语义线索。TF-IDF 把具体用词也作为单独特征交给 LR，模型可以从训练帖学习某些词更偏向哪个类别。以 51676 为例，在同一个拼接分类器里，Mac 相对 PC 的分差只计 MiniLM 和截距时为 **-0.064**，加回词语项后是 **+0.013**。`iisi` 单独贡献 **+0.400**，其余词的权重也参与了最终判断。

词语在相近类别间也可能重叠。83561 的真实类别是 `talk.religion.misc`，原版 L6 判对，拼接把它分到了 `soc.religion.christian`。这篇帖子的 `sin` 把真实类相对错误类的分差压低了 **0.897**。

[逐条件结果](outputs/minilm_ablation.csv)包含每次入选的 `C`、训练内 Macro-F1 和验证指标。准备好数据后在仓库根目录复跑。命令中的 `--case-id` 会同时打印第 51676 号验证帖的预测。

```powershell
python -m experiments.minilm_ablation --output outputs/replay_minilm_ablation.csv --case-id train/comp.sys.mac.hardware/51676
```

## 补充诊断 · 扩展正则化 C 网格

正式协议中 TF-IDF 在全部 18 个条件均选中网格上界 `C=10`，MiniLM L6 也有 6/18 个条件选中 `C=10`。为检验 `C=10` 是否带来正则化范围限制，在 `10%`（962 篇）和 `100%`（9,616 篇）训练预算、192 token、种子 `0 / 1 / 2` 上固定两路特征与共享数据，将网格共同扩展至 `C = [0.01, 0.1, 1, 10, 100, 1000]`（其余 `LR_OPTIONS` 不变），同时记录训练集与验证集 Macro-F1 及 accuracy。正式参数锁和共同达标门槛保持不变。 [扩展网格脚本](experiments/regularization_grid.py) · [逐条件对照](outputs/regularization_grid_validation/conditions.csv) · [全网格记录](outputs/regularization_grid_validation/grid_results.csv)

### 原网格与扩展网格最优对比（192 token，三种子均值）

| 方法 | 训练预算 | 原网格选定 C | 扩展网格选定 C | 扩展后训练 Macro-F1 | 验证 Macro-F1 | 验证准确率 | 相对原网格 Macro-F1 变化 |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| TF-IDF | 10% | 10 / 10 / 10 | 10 / 10 / 10 | 0.980745 | 0.540795 | 55.85% | 0.000000 |
| TF-IDF | 100% | 10 / 10 / 10 | 10 / 10 / 10 | 0.976734 | 0.732163 | 73.91% | 0.000000 |
| MiniLM L6 | 10% | 1 / 10 / 10 | 1 / 10 / 10 | 0.921669 | 0.635614 | 65.17% | 0.000000 |
| MiniLM L6 | 100% | 1 / 1 / 1 | 1 / 1 / 1 | 0.762454 | 0.711553 | 72.26% | 0.000000 |

### 逐 C 训练集与验证集 Macro-F1（三种子均值）

| C | TF-IDF 10% (Train / Val) | TF-IDF 100% (Train / Val) | MiniLM L6 10% (Train / Val) | MiniLM L6 100% (Train / Val) |
| ---: | :---: | :---: | :---: | :---: |
| 0.01 | 0.2773 / 0.1435 | 0.5144 / 0.4332 | 0.5180 / 0.4429 | 0.5820 / 0.5765 |
| 0.1 | 0.7424 / 0.3829 | 0.6754 / 0.5867 | 0.6447 / 0.5537 | 0.6845 / 0.6699 |
| 1 | 0.9711 / 0.5015 | 0.9037 / 0.7239 | 0.8288 / **0.6344** | 0.7625 / **0.7116** |
| 10 | 0.9807 / **0.5408** | 0.9767 / **0.7322** | 0.9788 / 0.6344 | 0.8270 / 0.7033 |
| 100 | 0.9813 / 0.5320 | 0.9771 / 0.7309 | 0.9813 / 0.6197 | 0.8792 / 0.6887 |
| 1000 | 0.9810 / 0.5215 | 0.9770 / 0.7261 | 0.9816 / 0.6131 | 0.9200 / 0.6383 |

主要诊断结论：

- **原网格上界 `C=10` 未限制任何条件的最优选择**：全部 12 个条件在扩展网格下选出的 `best_C` 与原网格完全一致（零条件选择 `C=100`、`C=1000` 或 `C=0.01`），验证集性能变化均为 `0`。
- **继续放宽正则化只加重过拟合**：对 TF-IDF，当 `C` 增至 `100 / 1000` 时训练 Macro-F1 已在 ~0.98 附近饱和，而验证 Macro-F1 单调回落（10% 降至 `0.5320 / 0.5215`，100% 降至 `0.7309 / 0.7261`）；对 MiniLM L6，100% 预算下训练 Macro-F1 从 `0.7625` 攀升至 `0.9200`，验证 Macro-F1 却从 `0.7116` 跌至 `0.6383`。
- **方法排序反转依然成立**：排除 `C` 范围受限后，100% 预算下 TF-IDF 领先 MiniLM L6 的现象（`0.7322` vs `0.7116`）仍稳定存在，说明瓶颈不在逻辑回归正则化区间，下一步应转向特征层消融（TF-IDF 的 `sublinear_tf` 与 `ngram_range=(1, 2)`）。

12 个条件（72 条候选网格记录、20,376 条逐帖预测、6 组 TF-IDF 仅训练集词表与 IDF，以及与正式结果一致的 36 个原网格候选分数）均已通过独立核验。 [诊断参数锁](outputs/regularization_grid_validation/lock.json) · [核验结果](outputs/regularization_grid_validation/audit.json)

```powershell
python -m experiments.regularization_grid --verify-only
python -m experiments.regularization_grid --offline --output-dir outputs/replay_regularization_grid
```

## 补充消融 · TF-IDF 特征消融（次线性词频与双词组）

在排除正则化区间受限后，按方案第 2 步对 TF-IDF 做单因素特征消融（固定 `192` token 与扩展网格 `C = [0.01, 0.1, 1, 10, 100, 1000]`，仅拟合各自训练子集）。第一阶段在 `10%` 预算（962 篇，种子 `0 / 1 / 2`）分别对比基线（`sublinear_tf=False, ngram_range=(1, 1)`）、次线性词频（`sublinear_tf=True`）与双词组（`ngram_range=(1, 2)`）；第二阶段选出更优单因素改动 `sublinear_tf` 扩展到 `25%` 与 `100%` 预算观察随标注量变化的收益。 [消融脚本](experiments/tfidf_feature_ablation.py) · [逐条件结果](outputs/tfidf_feature_ablation/conditions.csv) · [全网格记录](outputs/tfidf_feature_ablation/grid_results.csv) · [错误与案例分析](outputs/tfidf_feature_ablation/error_analysis.json)

### 阶段一：10% 预算单因素对照（192 token，三种子均值）

| TF-IDF 配置 | 选定 C（0/1/2） | 平均词表大小 | 验证 Macro-F1 | 验证准确率 | 相对基线 F1 变化 | 平均纠正 / 新错 / 净增（篇） |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `baseline` | 10 / 10 / 10 | 11,510 | 0.540795 | 55.85% | 0.000000 | — |
| `sublinear_tf` | 10 / 100 / 10 | 11,510 | **0.556537** | **57.30%** | **+0.015742** | 64.0 / 39.3 / **+24.7** |
| `bigram` | 10 / 10 / 1000 | 62,968 | 0.520894 | 53.63% | -0.019901 | 64.7 / 102.3 / -37.7 |

### 阶段二：`sublinear_tf` 随标注预算的扩展表现（192 token，三种子均值）

| 训练预算 | 基线词表 | 基线 Macro-F1 / 准确率 | `sublinear_tf` Macro-F1 / 准确率 | F1 提升 | 种子 0 纠正 / 新错 / 净增 | 正式 MiniLM L6 参考 F1 |
| ---: | ---: | :---: | :---: | ---: | :---: | ---: |
| 10%（962 篇） | 11,510 | 0.540795 / 55.85% | 0.556537 / 57.30% | **+0.015742** | 67 / 43 / +24 | 0.635614 |
| 25%（2,404 篇） | 19,631 | 0.630781 / 64.39% | 0.644401 / 65.82% | **+0.013620** | 58 / 20 / +38 | 0.672658 |
| 100%（9,616 篇） | 41,127 | 0.732163 / 73.91% | **0.736363 / 74.38%** | **+0.004199** | 34 / 26 / +8 | 0.711553 |

主要消融结论与错误类型分析：

- **为何 `sublinear_tf=True` 稳定有效**：不改变词表规模（零额外特征维度），将高频重复词频由线性计数 $tf$ 压缩为 $1 + \ln(tf)$，抑制单篇长帖中局部高频词对 L2 归一化向量的主导，让其他主题线索保留权重。10% 预算下在 `sci.crypt`（`+0.0348`）、`talk.politics.mideast`（`+0.0338`）、`rec.sport.hockey`（`+0.0335`）、`sci.med`（`+0.0321`）和 `comp.windows.x`（`+0.0290`）等主题提升最明显；例如种子 0 的 `train/sci.space/61217`（重复词高达 24 次）与 `train/rec.autos/103265` 均从错误预测被纠正。随标注增至 100%，单样本重复词波动被大样本统计平滑，增益自然收敛至 `+0.42` 个百分点，但仍在全量下将相对 MiniLM L6 的领先扩大到 `+2.48` 个百分点。
- **为何 `ngram_range=(1, 2)` 在低标注下明显退化**：词表从 11,510 猛增 **5.5 倍**至 62,968 维，大量低频甚至仅现一次的二元词组（如 `ve got`、`it has` 等常见搭配）稀释了单核关键词权重并加剧 962 篇小样本下的过拟合（虽然在 `sci.space` 等个别类略有提升，但在 `soc.religion.christian` `-0.0776`、`rec.autos` `-0.0727` 等类大幅受损，种子 0 净错分 46 篇）。

全部 21 个条件（126 条网格记录、35,658 条验证预测、21 组仅训练集词表与 IDF 哈希）已通过独立核验。 [消融参数锁](outputs/tfidf_feature_ablation/lock.json) · [核验结果](outputs/tfidf_feature_ablation/audit.json)

```powershell
python -m experiments.tfidf_feature_ablation --verify-only
python -m experiments.tfidf_feature_ablation --output-dir outputs/replay_tfidf_feature_ablation
```

## 方案 B 扩展候选 · 验证锁定与测试盲预测

为将验证集上有效的两项改进（`tfidf_sublinear` 与 `tfidf_minilm_l6` 拼接）纳入最终测试统一评估，在严格相同的 `192` token 正文、5 档预算 × 3 个种子（15 个条件）以及正式网格 `C = [0.1, 1, 10]` 下完成验证选参锁定，并按 Youchen Jiang 的统一盲预测格式（`post_id, method, split, budget, seed, cap, text_sha256, y_pred`，零测试标签接触）各导出 **112,980** 行测试预测。 [方案 B 入口脚本](experiments/plan_b_candidates.py)

### 192-token 五档验证集汇总（三种子均值 ± 样本标准差）

| 训练预算 | 标签数 | `tfidf_sublinear` 选定 C | `tfidf_sublinear` Macro-F1 ± 标准差 / 准确率 | `tfidf_minilm_l6` 选定 C | `tfidf_minilm_l6` Macro-F1 ± 标准差 / 准确率 |
| ---: | ---: | --- | :---: | --- | :---: |
| 5% | 481 | 10 / 10 / 10 | 0.462169 ± 0.005942 / 48.19% | 10 / 10 / 10 | 0.624452 ± 0.006132 / 64.57% |
| 10% | 962 | 10 / 10 / 10 | 0.555989 ± 0.005113 / 57.42% | 10 / 10 / 10 | 0.665624 ± 0.001819 / 68.12% |
| 25% | 2,404 | 10 / 10 / 10 | 0.644401 ± 0.007215 / 65.82% | 10 / 10 / 10 | 0.702684 ± 0.000252 / 71.44% |
| 50% | 4,808 | 10 / 10 / 10 | 0.694054 ± 0.003904 / 70.42% | 10 / 10 / 10 | 0.739231 ± 0.006221 / 74.74% |
| 100% | 9,616 | 10 / 10 / 10 | 0.736363 ± 0.000000 / 74.38% | 10 / 10 / 10 | **0.761061 ± 0.000000 / 76.80%** |

两路候选的 15 组仅训练集词表与 IDF、25,470 条验证预测与 112,980 条测试盲预测已全部通过独立核验。产物：[sublinear 验证锁](outputs/tfidf_sublinear_validation/lock.json) · [sublinear 测试盲预测](outputs/tfidf_sublinear_test_predictions/predictions.csv) · [拼接验证锁](outputs/tfidf_minilm_l6_validation/lock.json) · [拼接测试盲预测](outputs/tfidf_minilm_l6_test_predictions/predictions.csv)

```powershell
python -m experiments.plan_b_candidates verify-all
```

## 同机计算开销复测

由于正式 TF-IDF（Ryzen 9 8945HX）与正式 MiniLM（Ryzen AI 7 H 350）此前在不同 CPU 上记录耗时，本次在 **`AMD Ryzen 9 8945HX with Radeon Graphics`** 上统一固定 **4 个 CPU 线程**与 **批量 32**，使用隔离的临时空向量缓存复测所有方法的首次编码、缓存复用、TF-IDF 拟合转换、LR 网格拟合及测试推断耗时。 [同机计时脚本](experiments/same_machine_timing.py) · [方法总表](outputs/same_machine_timing/summary.csv) · [编码分项](outputs/same_machine_timing/encoding_timings.csv) · [逐条件明细](outputs/same_machine_timing/condition_timings.csv)

### 首次编码 vs 向量缓存复用（单机 4 线程，批量 32）

| 模型 | 长度上限 | 集合 | 编码篇数 | 首次编码用时 | 吞吐率（篇/秒） | 缓存复用墙钟 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| MiniLM L6 | 48 | `train_val` | 4,325 | 27.18 秒 | 159.1 | 0.048 秒 |
| MiniLM L6 | 48 | `test` | 7,532 | 48.00 秒 | 156.9 | 0.071 秒 |
| MiniLM L6 | 192 | `train_val` | 11,314 | 307.86 秒 | 36.8 | 0.087 秒 |
| MiniLM L6 | 192 | `test` | 7,532 | 209.85 秒 | 35.9 | 0.073 秒 |
| MiniLM L12 | 192 | `train_val` | 11,314 | **529.07 秒** | 21.4 | 0.098 秒 |

### 同机全流程总耗时对照（秒）

| 方法 | 条件数 | 首次编码（训练+验证 / 测试） | 验证特征处理 | LR 网格拟合 | 测试重训与推断 | 端到端验证合计 | 端到端全流程合计 |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `tfidf`（正式） | 18 | 0 / 0 | 3.33 | 66.34 | 46.52 | 69.67 | **116.19** |
| `minilm`（L6 正式） | 18 | 335.04 / 257.84 | 0.00 | 10.28 | 3.64 | 345.32 | **606.80** |
| `minilm_l12`（仅验证） | 15 | 529.07 / — | 0.00 | 9.55 | — | 538.62 | 538.62 |
| `tfidf_sublinear`（方案 B） | 15 | 0 / 0 | 3.25 | 64.21 | 43.77 | 67.46 | **111.23** |
| `tfidf_minilm_l6`（方案 B） | 15 | 307.86 / 209.85 | 4.14 | 97.75 | 63.12 | 409.75 | **682.72** |

全套 5 组编码基准与 81 条逐条件计时均通过核验且验证 Macro-F1 与各自正式锁定结果逐项一致。 [计时参数锁](outputs/same_machine_timing/lock.json) · [核验结果](outputs/same_machine_timing/audit.json)

```powershell
python -m experiments.same_machine_timing --verify-only
python -m experiments.same_machine_timing --offline --output-dir outputs/replay_same_machine_timing
```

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
