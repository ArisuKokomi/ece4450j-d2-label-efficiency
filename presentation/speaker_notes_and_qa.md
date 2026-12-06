# Team 07 presentation rehearsal

The seven slides allow 6 minutes 45 seconds at the suggested pace, leaving 15 seconds for transitions before the 3-minute Q&A. Youchen presents slides 3–5. The English script is also embedded in the PowerPoint speaker notes.

## Slide 1 · Zhuoyang Xie · 0:00–0:35

Imagine a new forum with thousands of posts and only a few hundred tagged by its moderators. We want to predict the topic of the next post. Should we label more examples or reuse a pretrained encoder? We measured the number of labels that two representations need to reach a target chosen in advance. We then checked what happens when only a short prefix is available and what the encoder costs on a CPU.

## Slide 2 · Zhuoyang Xie · 0:35–1:38

The task has twenty possible topics. We strip headers, footers and quotes so that sender information and quoted threads provide fewer shortcuts. From the official training data, we set aside a fixed stratified validation set. Within each of three sampling seeds, the five training subsets are nested. Each method gets the exact same IDs and subword prefix. TF-IDF gives weight to words that distinguish a document from the rest of the labeled subset. Frozen MiniLM maps that prefix to a reusable dense vector. The classifier family and the validation grid are shared. Macro-F1 gives each topic equal weight. After selecting the settings on validation, we saved each model’s predictions before joining any official test labels. Youchen will show what those predictions say about label cost.

## Slide 3 · Youchen Jiang · 1:38–2:44

We score all twenty topics on the same 7,532 test posts. Each point averages the three sampling seeds. The short bars show the sample standard deviation across those seeds. At full budget all seeds share the same training set. The dashed line was locked before scoring, at the mean validation score of TF-IDF using twenty-five percent of the training pool. On test, the first observed crossing was 2,404 training labels for MiniLM and 9,616 for TF-IDF. The difference is 7,212 labels, or 75% of the lexical baseline. Adding the common 1,698 validation labels gives 4,102 versus 11,314 total labels, a 63.7 percent reduction. Points between the five measured budgets were never tested, so the exact minimum remains unknown. At full budget the two scores are 0.666 for MiniLM and 0.652 for TF-IDF.

## Slide 4 · Youchen Jiang · 2:44–3:28

We next paired the 48-token run with the 192-token run at the same 962 labels. Shrinking the cap actually removed input from 5,946 of the 7,532 test posts. TF-IDF gained 14.90 Macro-F1 points from the longer prefix. MiniLM gained 6.89. Extra text can expose topic-specific words that a lexical representation can use. That explanation is plausible, but the experiment changes both the examples the classifier learns from and the text it reads at test time. Even a short post whose prefix stays the same can switch predictions because its fitted classifier changed.

## Slide 5 · Youchen Jiang · 3:28–4:35

Consider this Mac hardware post about a memory upgrade. TF-IDF got the topic right. MiniLM chose IBM PC hardware. The post names a particular Mac model, the IIsi. In the combined classifier the word iisi alone contributed +0.400 to the Mac-versus-PC decision margin. The other post asks about a recurring hernia. Despite the repeated medical terms, TF-IDF chose baseball. MiniLM and sublinear TF-IDF both recovered the medical topic. A stronger conclusion would require systematically removing the cues and measuring what changes. Cases like these help interpret disagreements, but two examples alone cannot establish a general rule. An especially clear failure occurs when stripping leaves an empty body. Forty-four validation posts share that problem. With no words left, a body-only model has no way to distinguish their topics. Chenkai will show how the two kinds of features work together.

## Slide 6 · Chenkai Ji · 4:35–5:29

We selected two follow-ups using validation. Sublinear term frequency gives diminishing weight to repeating the same word. The combined model concatenates the baseline TF-IDF vector with the frozen MiniLM vector, so logistic regression can use both. Both candidates use the same split, prefixes, five budgets and three-seed protocol. At 481 labels the combined test Macro-F1 was 0.605. At the full budget it was 0.689, compared with 0.652 for the lexical baseline and 0.666 for the encoder alone. The candidates answer a separate question about representation design. We kept the original threshold comparison between the two proposed methods. A deeper L12 encoder was examined only on validation.

## Slide 7 · Chenkai Ji · 5:29–6:45

The hardware comparison used one Ryzen 9 processor, four threads and an encoding batch of thirty-two. Each main pipeline has the same eighteen conditions. The recorded stage totals are 116.2 seconds for TF-IDF and 606.8 for MiniLM. About 592.9 seconds went to MiniLM's first encoding passes across the two caps and the required splits. Once we had the vectors, fitting the classifier grid took only 10.3 seconds. By comparison, fitting the TF-IDF classifiers took 66.3 seconds. Downloads, model loading and shared text preparation were outside these totals. The conditional choice is clear: when annotation is scarce and vectors can be reused, the measured label saving can justify the initial cost. The same calculation could change with a different target, a different corpus or new posts that still need encoding. Our experiment measures annotation counts and CPU seconds. The monetary trade-off would require annotator wages and time. Thank you.
## Individual Q&A rehearsal

**How did you keep test information out of model selection?** The training IDs, corresponding text prefixes, validation choice of C and target were locked before scoring. The two extra candidates also exported blind test predictions in advance. The evaluation checks file hashes and condition keys before joining labels by post ID. The test file contains 7,532 distinct posts. Across methods, budgets, seeds and caps they contribute 497,112 predictions in 66 conditions.

**Why does Macro-F1 measure the claim?** The classifier assigns one of twenty topics to each post. We compute precision and recall for each topic, combine them into its F1 score and average the twenty scores equally. Accuracy measures the fraction of posts classified correctly. At 481 labels, MiniLM reaches 0.5896 Macro-F1 and 60.92% accuracy. TF-IDF reaches 0.3910 and 40.90%.

**Where did 75% come from?** The target, 0.6307808362002119, was fixed at the mean 25%-budget TF-IDF validation score. On test, TF-IDF first cleared it at 9,616 training labels and MiniLM at 2,404. Divide the difference of 7,212 by 9,616. For the total annotation budget, add 1,698 validation labels to each side. The denominator becomes 11,314, reducing the saving to 63.74%. The grid only identifies the smallest *tested* budget.

**Does the encoder advantage persist as the budget grows?** At 481 labels MiniLM leads by 19.86 Macro-F1 points. By 9,616 that margin falls to 1.39 points. The paired 95% bootstrap intervals are approximately [19.04, 20.68] and [0.33, 2.45] points. The validation ranking at full budget favored TF-IDF. Test and validation can rank close methods differently.

**What does the learning curve’s error bar measure?** Sample standard deviation across three labeled-subset seeds. At 100% each seed uses the entire pool, so the identical predictions give zero spread. There is still uncertainty from evaluating on a finite set of posts.

**Why bootstrap post IDs?** The same post appears in all conditions and seeds. For each of 2,000 draws, sample 7,532 test post IDs with replacement and apply the same counts to every condition. Recompute the 20-topic Macro-F1 for each run and average paired score differences across seeds. The percentile interval describes test-post sampling conditional on these frozen fits. It does not estimate uncertainty across new training datasets.

**What does the length intervention establish?** At 962 labels, 5,946 of 7,532 test posts lost words or word pieces when the cap went from 192 to 48 subword tokens. Moving from short to long raised mean test Macro-F1 by 14.90 points for TF-IDF and 6.89 for MiniLM. Training, validation selection and inference all followed the new cap. A fixed classifier tested under varying inference lengths would address a different question.

**Can you walk through one error?** Validation post 51676, a Mac hardware question, contains the model name IIsi. At full budget, seed 0 and cap 192, TF-IDF chose Mac and MiniLM chose IBM PC. In the combined classifier the term iisi adds +0.400 to the Mac-minus-PC score. Other terms also contribute. On another validation post, 58976, the text repeatedly mentions a hernia. TF-IDF chose baseball at 10% while MiniLM and sublinear TF-IDF both chose medicine. These cases illustrate distinct outcomes at their recorded budgets.

**What about the extra methods?** The two validation-selected Plan B candidates entered the same frozen test evaluation. At cap 192 the hybrid first crossed the target with 962 labels. Sublinear TF-IDF first crossed with 9,616. The original proposal's 75% compares the two primary pipelines only. The L12 encoder and bigram variant were validation diagnostics.

**How can a slower representation have a faster classifier fit?** The 384-dimensional vectors are dense and reusable. The MiniLM LR grid took 10.28 seconds in total, compared with 66.34 seconds for the sparse lexical grid. Across both caps and the required splits, first-pass embedding took 592.88 seconds. Each method had 18 formal conditions. The totals of 606.80 versus 116.19 seconds exclude downloads, model loading and shared preparation. A single post's latency and a single training run would require separate measurements.

**What evidence would you need to choose a model in deployment?** Collect a representative target-domain sample, set a meaningful target before evaluation, measure labeling time and input volume, and rerun CPU timings on the intended hardware. The current evidence covers one historical English dataset, one shared validation split, five budgets and one timed machine. Stripping leaves 215 test posts empty, so body text alone cannot distinguish their topics.

**What technical artifacts can you show?** Open the shared split and sample manifests to show the experimental unit. Trace a frozen prediction through the scorer and seed-level results into the learning curve and paired interval. Then open the timing summary and the validation error case rows. The group must describe the actual authorship and AI assistance in its contribution record.

## Evidence for rehearsal

- The shared split, labels and training counts are in [the data summary](../data/prepared/summary.json).
- The common target and its origin are in [the validation lock](../outputs/tfidf_validation/lock.json).
- The curve, first crossings and cap effects are in [the test curve](../outputs/final_evaluation/learning_curve.csv), [the target table](../outputs/final_evaluation/target_budgets.csv) and [the paired length summary](../outputs/final_evaluation/length_summary.csv).
- The bootstrap design and full-precision intervals are in [the scoring record](../outputs/final_evaluation/evaluation.json) and [the paired interval table](../outputs/final_evaluation/paired_bootstrap.csv).
- Run times and post counts are in [the same-machine summary](../outputs/same_machine_timing/summary.csv) and [the encoding log](../outputs/same_machine_timing/encoding_timings.csv).
- The two cases use validation IDs `train/comp.sys.mac.hardware/51676` and `train/sci.med/58976`. The original lexical ablation records the medical excerpt in [its error analysis](../outputs/tfidf_feature_ablation/error_analysis.json). The Mac margin breakdown is documented in the [project README](../README.md).
