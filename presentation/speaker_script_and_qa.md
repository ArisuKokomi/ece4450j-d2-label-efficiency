# Team 07 · 英文讲稿与答疑手册

配套 [team07_d2.pptx](./team07_d2.pptx) · 13 页主讲，1 页答疑目录，12 页备查。PPT 的备注与本手册共用同一份英文口播和答疑。

**用法**　只读英文引文，括号中的占比可不念。时间是换页目标，已给指图和交接留出空间。主讲按 6:50 排练，上限 7 分钟。若慢了，先删第 6 页的 L12 补充和第 9 页的词汇解释，保留第 8 页的达标条件和第 12 页的局限。

| 讲者 | 页码 | 交接时间 | 讲清一个问题 |
|---|---|---|---|
| Zhuoyang Xie | 1–4 | 2:10 | 改正则化和改特征，哪一个起作用？ |
| Chenkai Ji | 5–8 | 4:20 | 两种表示为何互补，省了多少训练标签？ |
| Youchen Jiang | 9–13 | 6:50 | 排名为什么值得关注，节省标签的代价是什么？ |

## 一、逐页讲稿

### Zhuoyang Xie

#### 1 · Opening　0:00–0:18

> We’re Team Seven. I’m Zhuoyang, presenting with Chenkai and Youchen. Our project starts with a motivation: How many forum posts would you label by hand to train a topic classifier? Can a pretrained model cut that workload?

#### 2 · One target　0:18–0:58

*指向 0.6308，再扫过三个数据集。只需读出目标数值，右侧数量留给观众看。*

> We classified the Newsgroups posts into twenty topics and removed headers, signatures and quoted replies. We tuned logistic regression on validation data and tested on later posts.
>
> Macro F1 weights each topic equally. Before testing, we set our target at 0.6308, this is TF-IDF’s mean validation score with a quarter of the training pool.
>
> All models used the same samples. We fit TF-IDF on training text alone and looked for the first budget where mean test F1 met our target.

#### 3 · TF-IDF and rare words　0:58–1:30

*指向蓝色 IIsi，再对比两行 IDF。两个词在这封帖中各出现一次。*

> To help you understand, we’ll compare both models on this same validation post. 
>
> TF-IDF gives rare words more weight. In this post, the writer wants more memory for a Mac IIsi.
>
> “IIsi” and “memory” each appear once here. But only twenty-three training posts mention IIsi, compared with two hundred and ten for memory. TF-IDF gives the less common term "IIsi" more weight, so the classifier correctly predicts Mac hardware.

#### 4 · Tuning versus features　1:30–2:10

*先看 18 次的构成，再看 12 次检查和左侧验证表。把 test 增益和 validation 增益分开说。*

> Here is the ablation study.
>
> For the regularization C, we tried 0.1, 1, and 10 at first. TF-IDF chose the largest C in all eighteen runs. That’s totally 6 budgets at two length, with three seeds. So we ask: would weaker regularization help?
>
> We widened the C grid to six values. We found neither TF-IDF nor MiniLM baseline changed its choice across two budgets and three seeds.
>
> C is not the bottleneck. But changing the features mattered. We further tried log word counts and bigrams. The bigram hurt, but log counts gained 1.52 validation points and helped at every test budget.
>
> Next, Chenkai will delve deeper into MiniLM.

### Chenkai Ji

#### 5 · MiniLM and context　2:10–2:40

*指向橙色的 “5 MB to 17 MB”。高亮用于解释语境，并非模型注意力热图。最后一句问完稍停，再翻页。*

> Well, let’s take a closer look at this post.
>
> While TF-IDF gives more weight to specific words like “IIsi,” MiniLM considers the meaning of each word in context.
>
> It uses six frozen Transformer layers to encode each token. We then average the token vectors and apply L2 normalization to get a 384-dimensional vector for the entire post.
>
> Now, a memory upgrade could be for either a Mac or a PC. In this case, our classifier incorrectly predicts PC hardware.
>
> But how well does MiniLM perform overall?

#### 6 · MiniLM and label savings　2:40–3:12

*先指 5% 的差距，再指 25% 的第一个达标点，强调节省了 75% 的训练标签。时间紧时可略过最后一段 L12 对比。*

> As we can see from this graph, MiniLM actually performs much better when labeled data is limited.
>
> With just 5% of the training data, MiniLM already outperforms TF-IDF by nearly 20 F1 points.
>
> More importantly, it reaches our target with only 25% of the training data, while TF-IDF needs the entire training set.
>
> That’s 75% fewer training labels.
>
> We also tested a twelve-layer MiniLM, but the improvement was less than half an F1 point, while encoding took 72% longer. So we decided to stick with six layers.

#### 7 · Why combine the two representations?　3:12–3:48

*提到 Mac 时看向观众，再依次指向 183 和 155。问完 “So why not combine them?” 稍停，指向右侧的特征拼接图，最后强调净增 77。*

> But remember the Mac example? TF-IDF got it right, while MiniLM got it wrong.
>
> So we went back to the validation set and found something interesting.
>
> There were 183 posts that only TF-IDF classified correctly, and another 155 that only MiniLM got right.
>
> This suggests that the two models complement each other. So why not combine them?
>
> We concatenate the two feature vectors and feed them into a single logistic regression classifier.
>
> With this approach, we correctly classify the Mac post and get 77 more validation posts right compared to MiniLM alone.

#### 8 · Hybrid results　3:48–4:20

*指向紫线 10% 的点，强调平均分达标，三次中有两次达标。区分训练标签节省 90% 和计入验证后节省 76.5%。问完最后一句交给 Youchen。*

> Now, let’s see how much this combination actually helps.
>
> As shown by the purple line, our hybrid model achieves the highest average test F1 across all five training budgets.
>
> With just 962 training labels, it reaches an average F1 score of 0.6331, slightly above our target.
>
> That’s 90% fewer training labels compared to TF-IDF.
>
>
> So, combining word identity with contextual information makes our classifier significantly more label-efficient.

### Youchen Jiang

#### 9 · A reversal on later posts　4:20–4:58

*沿交叉线从左往右讲。置信区间说是否跨零即可。*

> They switched places. At full budget, TF-IDF led by about two points on validation. On later posts, it lost about eight points, while MiniLM lost about four and a half.
>
> That gave MiniLM a 1.39-point test lead. Its paired bootstrap interval stayed above zero.
>
> Unseen words became slightly more common. That’s one possible explanation, but we can’t isolate vocabulary change from other differences between the splits.

#### 10 · Shorter inputs　4:58–5:35

*指向两个跌幅。不要用第 3 页的 IIsi 来举截断丢词的例子。*

> We also shortened the input from 192 to 48 tokens. For each seed we kept the same training posts. TF-IDF lost almost fifteen F1 points, more than twice MiniLM’s loss.
>
> We shortened text during both training and testing. Even posts that already fit within the shorter limit could get different predictions because the classifier learned from different inputs.

#### 11 · CPU time　5:35–6:10

*五档预算乘三个种子，每种方法共 15 次，均为 192 tokens。Full run 已含 Classifier grid，两列不能相加。*

> We timed each method on the same CPU at five budgets with three seeds each. That’s fifteen runs per method, all at 192 tokens.
>
> From scratch, MiniLM took 531 seconds against 113 for TF-IDF. Encoding took most of that time.
>
> With features ready, fitting the classifier grid took ten seconds for MiniLM and sixty-five for TF-IDF. That matters when we reuse the same posts.

#### 12 · Answer and limitations　6:10–6:43

*回到开场问题，强调 962（10%）是训练标签，计入验证后的节省为 76.5%。*

> So how many labels did we need? The hybrid met our target with 962 training labels (10%). Including validation, that’s 2,660 labels in total (23.5% of TF-IDF’s total), a 76.5 percent saving over TF-IDF.
>
> If CPU time matters more, log-weighted TF-IDF was much faster. We tested five budgets on one English dataset, so we can’t claim an exact minimum or promise the same savings elsewhere.

#### 13 · Team contributions　6:43–6:50

*默认短版。到这一页已是 6:45 左右，直接读下面一句，留在分工页。*

> Here’s how we divided the work. Thank you. We welcome your questions.

*提前到 6:30 左右可改用下段。由 Youchen 一人收尾，按从左到右的顺序介绍分工，给评委留 3–4 秒看页面。两版只读一版。*

> Zhuoyang led the TF-IDF experiments and CPU benchmarks and designed the slides. Chenkai built the MiniLM and hybrid models. I handled the data splits, evaluation and error analysis. Thank you. We welcome your questions.

*留在第 13 页。需要证据时点击右下角 **Click for experiment details** 进入第 14 页。点编号或标题进入第 15–26 页，点右下角 **Q&A** 回目录，点 **Return to the team** 回第 13 页。*

## 二、答疑速查

每题先讲第一句，再根据追问补数字。表中页码对应 PPT 备注里的完整回答。主答人仅供分工练习，三人都要能解释整条流程。

| 评委关注点 | 备注页 | 对应问题 |
|---|---|---|
| 后续研究 | 14 | Q16 |
| 正则化与求解器 | 15 | Q5、Q7 |
| 词频和 bigrams | 16 | Q6 |
| 冻结编码器和层数 | 17 | Q2、Q8 |
| 特征拼接消融 | 18 | Q9 |
| 长度影响 | 19 | Q13 |
| 词表覆盖与排名翻转 | 20 | Q12 |
| 标签预算、门槛和置信区间 | 21 | Q3、Q4、Q18 |
| 随机种子和达标稳定性 | 22 | Q10、Q17 |
| 准确率 | 23 | Q1 |
| 各主题表现 | 24 | Q14 |
| Mac 帖子的混淆案例 | 25 | Q11 |
| 存储与计时 | 26 | Q15、Q19 |

### A · 设计与评估

#### Q1 · Is 70.1% accuracy good?　Xie / Jiang · 2、23

> The useful comparison is under the same conditions. With the full training pool, TF-IDF got 66.2 percent right and the hybrid got 70.1 percent. We removed headers, footers and quoted material to reduce shortcuts. We also kept 215 test posts whose bodies were empty after cleaning.

*补充：20 类均匀随机猜测的期望准确率是 5%。这不是空帖的实测值或准确率上限。不要声称保留元数据就能达到 90%。*

#### Q2 · Why freeze MiniLM?　Ji · 5、11、17

> We wanted to compare representations while keeping the type of classifier fixed. Freezing the encoder also let us reuse vectors across budgets. We didn’t run a fine-tuning baseline, so we can’t say how much it would gain or whether it would overfit.

#### Q3 · How did you control leakage and count labels?　Xie / Jiang · 2、12、21

> We fit vocabulary and IDF on each training subset, selected C on validation, then exported predictions before joining the test labels. We count the same 1,698 validation labels for every method. That reduces the hybrid’s saving from 90 percent to 76.5 percent.

*备查：以 TF-IDF 的训练加验证标签总数为基准，三者分别是 TF-IDF 11,314（100%）、L6 4,102（36.3%）、Hybrid 2,660（23.5%）。L6 节省 63.7%。第 21 页表格列的是训练数，完整总数在该页备注。这里未计入测试集制作成本和预训练成本。*

#### Q4 · Why 0.6308? Would the answer change at 0.65?　Xie · 2、21

> We fixed the reference before testing, using TF-IDF’s mean validation score at a quarter of the training pool. At a hypothetical target of 0.65, the hybrid first passes at 25 percent. Both baselines need the full pool. The hybrid still saves labels, but the size of the saving depends on the target.

*0.65 是事后敏感性检查。L6 在 50% 为 0.6489，差一点仍未达到 0.65。此时 Hybrid 相对 TF-IDF 的训练标签节省为 75%，L6 为 0%。*

### B · TF-IDF 与正则化

#### Q5 · Did C = 10 mean underfitting?　Xie · 4、15

> Hitting the boundary told us to widen the search. We tested six values from 0.01 to 1,000. Across two baselines, two budgets and three seeds, the selected C never changed. At 10 percent, TF-IDF’s validation F1 fell from 0.541 at C ten to 0.522 at C one thousand.

*六个候选值是 0.01、0.1、1、10、100、1,000，跨度为五个数量级。12 组只指两种基线。更大的 C 对部分特征变体有帮助，不能外推。*

#### Q6 · Why did log counts help while bigrams hurt?　Xie · 4、16

> Log counts reduce the influence of repeated words without changing the vocabulary. With 962 labels (10%) this gained 1.52 validation points. Adding word pairs made the vocabulary about five and a half times larger and lowered validation F1. A plausible reason is that many pairs had too few examples.

*主结果按原始 C 网格，0.5408 → 0.5560，提升 1.52 分。扩展网格 0.5408 → 0.5565，提升 1.57 分。词频变换只对正计数使用 1 + ln(tf)。*

#### Q7 · Why L2 and L-BFGS?　Xie · 2、15

> L2 penalizes large coefficients, which helps control model complexity when we have many features. L-BFGS uses gradient information to approximate curvature. It worked for both representations, and we kept the solver fixed so that the comparison focused on features.

*带未惩罚截距的多分类 softmax 可同时平移所有类别截距而不改变概率，别声称所有参数有唯一的强凸最优解。正式四路网格记录最多 103 次迭代，扩展 C 诊断最多 345 次，配置上限为 1,000。*

### C · MiniLM 和 Hybrid

#### Q8 · Why L6 instead of L12?　Ji · 6、17

> On the same 192-token inputs, L12 improved validation macro F1 by 0.09 to 0.45 points across budgets. Encoding the same training and validation posts took 529 seconds instead of 308. We chose L6 for this CPU setting. We did not evaluate L12 on the test set.

#### Q9 · Why don’t 41,127 word features overwhelm 384 dense features?　Ji · 7、18

> We matched the rows by post ID and L2-normalized each nonzero block. We placed 384 MiniLM features beside 41,127 word features. They can have different lengths because the classifier learns a separate coefficient for each feature and class. At full budget, removing word features cost 4.95 validation points. Removing MiniLM cost 2.89 points.

*词表无匹配时 TF-IDF 是零向量。两块尺度相近不代表贡献各占一半。正式拼接代码按 MiniLM 在前、TF-IDF 在后的顺序横向拼接。第 18 页是独立消融，在训练子集内部三折交叉验证选 C。正式协议在验证集选 C。*

#### Q10 · Did all three samples clear the target at 962 labels (10%)?　Ji · 8、22

> Two did. The three scores were 0.6386, 0.6257 and 0.6351. The mean was 0.6331, only about 0.23 F1 points above the target. We report the first measured budget where the mean passed. A new training sample could fall short.

#### Q11 · What exactly changed on the Mac post?　Ji · 7、25

> In the same hybrid classifier, the Mac-versus-PC margin was negative 0.064 using the MiniLM block and intercept alone. All word features together moved it to positive 0.013. The model name alone contributed positive 0.400, but other words offset most of that contribution.

*净变化约 +0.077。这个分解不能直接当作独立 L6 模型的分数。7/10 是 Mac 被判为 PC 的那一组，5/19 是一般宗教被判为基督教的那一组。样本少，不能推广到整个类别。*

### D · 排名翻转、长度与成本

#### Q12 · Why did the ranking reverse?　Jiang · 9、20

> Validation came from the earlier period. The test posts came later. The share of unseen word occurrences rose from 3.01 to 3.44 percent. That could hurt word features, but the two sets also differ in other ways. We can show the reversal without claiming a single cause.

*另一个可能因素是验证集参与了选参，不能把验证与测试的全部差距归因于时间。*

#### Q13 · Why did even short posts change predictions?　Jiang · 10、19

> We changed the training inputs as well as the evaluation inputs. Short posts could be identical in both settings and still receive different predictions from the two fitted models. On validation posts of one to 48 tokens, TF-IDF accuracy rose from 32.2 to 37.6 percent with the longer training limit.

*可选实例：测试帖 38819 在种子 0、962（10%）标签下，两个模型用 48 个 token 都预测 electronics，用 192 个都预测正确的 computer graphics。较长版本出现了 shaders、surfaces 等词。这是配对现象，不能给某个词单独归因。若要隔离推理截断，固定同一个 192-token 模型再分别输入两种长度。*

#### Q14 · Which topics favor each model?　Jiang · 24

> At full budget, MiniLM led in twelve topics and TF-IDF in eight. MiniLM led by about 6.9 F1 points on Middle East politics. TF-IDF led by about 5.1 points on Mac hardware. These are descriptive differences. We didn’t test each topic for significance.

#### Q15 · What do the memory figures mean?　Xie / Jiang · 11、26

> We estimated storage for model weights, the feature matrix for all posts and the classifier coefficients. That’s about 19 MB for TF-IDF and 139 MB for the hybrid. Peak RAM and online latency would need separate measurements. New posts still require encoding.

#### Q16 · What would you do next?　Jiang · 12、14

> I’d start with more training samples and a finer grid between five and ten percent, where the hybrid first crossed the target. I’d also test a newer corpus and compare standard versus log-weighted TF-IDF inside the hybrid. We only tested the standard word block in the hybrid.

### E · 建议加练的三个追问

#### Q17 · If every seed had to pass, would the hybrid still save more labels?　Ji / Jiang · 21、22

> Under that stricter rule, both the hybrid and MiniLM first pass at 25 percent. The hybrid still saves 75 percent against TF-IDF, but it no longer crosses earlier than MiniLM. The 90 percent figure uses our original rule based on the mean.

*这是补充敏感性分析。25% 时，Hybrid 三次最低为 0.6532，L6 最低为 0.6400，均高于目标。三次达标仍不是未来必然达标的保证。*

#### Q18 · Does the 95% interval prove the hybrid cleared 0.6308?　Jiang · 21、22

> No. At 962 labels (10%), that interval measures the hybrid’s lead over MiniLM, from 1.42 to 2.16 F1 points. We resampled the same test posts for both methods, keeping the fitted models fixed. The three-seed spread reflects a different source of uncertainty.

*配对 Bootstrap 重采样单位是帖子，2,000 次，种子 4450。第 21 页是逐预算的模型差值区间，第 22 页是训练抽样的样本标准差。两者都不能直接充当对固定阈值的置信区间。*

#### Q19 · Why do the timing tables elsewhere report 18 runs?　Xie · 11、26

> Five budgets times three seeds gave fifteen runs per method at 192 tokens. Each baseline also ran the ten percent budget at 48 tokens with three seeds, bringing its total to eighteen. For timing, we compared only the fifteen shared runs. The full time includes the classifier grid. The faster grid matters when we already have the features.

*不要把 0.16 秒缓存重载时间说成完整预测时间。4.7 倍指全流程耗时比，6.5 倍指特征就绪后分类器网格的速度比。*

## 三、案例与实验次数速查

- 五档训练预算按训练池占比标注，分别为 481 (5%)、962 (10%)、2,404 (25%)、4,808 (50%)、9,616 (100%)。训练与验证合计时，占比单独以 TF-IDF 的 11,314 个标签为基准。

- 第 3、5、7 页均用验证帖 51676，9,616 篇训练帖（100%）、种子 0、192 个子词上限。三路输入的文本摘要相同，真实标签为 Mac hardware。TF-IDF 和 Hybrid 判对，MiniLM-L6 判为 PC hardware。
- 第 3 页中 IIsi 和 memory 在该帖中各出现一次。按训练文档频率计算，平滑 IDF = 1 + ln((9,616 + 1) / (df + 1))，分别为 6.99 和 4.82。这是归一化前的词频权重，分类器另外学习各词的类别系数。
- 第 7 页将同一帖子的 384 个语义特征和 41,127 个词项特征横向拼成一行，共 41,511 维。全量词表只适用于该训练预算。183 + 155 = 338 是两个基线中恰好一方正确的帖子数，123 − 46 = 77 是 Hybrid 相对 L6 的净增加数。
- 第 4、11、15 页的 192-token 实验使用 5 档预算（5%、10%、25%、50%、100%）× 3 个种子（0、1、2），每种方法 15 个条件。两个基线各加做 48-token 的 10% 档 × 3 个种子，各有 18 个条件。扩展网格另取 2 个基线 × 2 档预算（10%、100%）× 3 个种子，共 12 个条件，每个条件 6 个 C，共 72 次候选拟合。

## 四、核对依据

- [共享前缀](../prepare_data.py)、[MiniLM 编码](../minilm_features.py)、[正式拼接](../experiments/plan_b_candidates.py)及三路验证预测（[TF-IDF](../outputs/tfidf_validation/predictions.csv)、[MiniLM](../outputs/minilm_validation/predictions.csv)、[Hybrid](../outputs/tfidf_minilm_l6_validation/predictions.csv)）。

- [当前 PPT](./team07_d2.pptx) 的 13 页主讲、13 页隐藏页、页内链接和演讲者备注。
- [课程项目说明](../IntroML-FinalProject.pdf)和[演讲评分表](../ML-Presentation-Grading.pdf)。
- [锁定目标](../outputs/tfidf_validation/lock.json)、[逻辑回归与 TF-IDF 参数](../validation_models.py)、[扩展网格](../outputs/regularization_grid_validation/grid_results.csv)、[词特征消融](../outputs/tfidf_feature_ablation/conditions.csv)、[独立拼接消融](../experiments/minilm_ablation.py)、[同机计时](../outputs/same_machine_timing/)。
- 正式评估的[达标预算](../outputs/final_evaluation/target_budgets.csv)、[逐种子结果](../outputs/final_evaluation/conditions.csv)、[配对区间](../outputs/final_evaluation/paired_bootstrap.csv)和[截断实例](../outputs/final_evaluation/length_examples.csv)。Q4 和 Q17 是用现有得分改换判定规则的补充检查，未重新训练模型。
