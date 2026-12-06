# Where the representations make different errors

Each comparison pairs the same 1,698 validation posts by ID. The main methods are unigram TF-IDF and frozen MiniLM L6, each with logistic regression. Means give equal weight to the three training-subset seeds. The full-budget runs share the same training posts and produce identical predictions across seeds.

## What the longer prefix changes

At 962 training labels, extending the cap from 48 to 192 subword tokens raised validation Macro-F1 by **16.71 percentage points for TF-IDF and 8.62 for MiniLM**. The prefix actually changed on 1,344 of 1,698 posts (79.15%). The largest accuracy gains occurred on posts longer than 192 tokens. Among those 529 posts, the longer training and inference condition recovered a net 119 correct calls for TF-IDF and 69 for MiniLM per seed.

| Original body length | Unique posts | TF-IDF accuracy, 48 → 192 | MiniLM accuracy, 48 → 192 | TF-IDF lost / gained at 48 | MiniLM lost / gained at 48 |
|---|---:|---:|---:|---:|---:|
| Empty | 44 | 5.30% → 6.06% | 5.30% → 5.30% | 0.3 / 0.0 | 0.0 / 0.0 |
| 1–48 | 310 | 32.15% → 37.63% | 47.53% → 48.60% | 31.0 / 14.0 | 18.0 / 14.7 |
| 49–192 | 815 | 39.88% → 59.39% | 59.39% → 67.93% | 198.0 / 39.0 | 110.3 / 40.7 |
| Over 192 | 529 | 42.72% → 65.22% | 62.57% → 75.61% | 147.3 / 28.3 | 101.3 / 32.3 |

“Lost” counts posts correct at 192 and wrong at 48. “Gained” counts the reverse. Each cell averages three integer counts on the same posts. Among the 310 nonempty posts of up to 48 tokens, the model sees identical input at either cap. Their predictions can change because the training prefixes, fitted features or classifier, and validation-selected regularization can change. For longer posts, the observed differences combine those training changes with exposure to additional words at inference.

The 49–192 and over-192 groups account for 278.0 of TF-IDF's 295.3 net additional correct calls and 138.7 of MiniLM's 142.0, averaged by seed. These counts explain the **accuracy** gain. Macro-F1 averages nonlinear, per-class ratios across all posts, so the bucket scores cannot be added to recover the overall F1 change. For TF-IDF, medicine had the largest net increase in correct predictions at 192 (+28.3 posts). For L6, the largest was gun politics (+16.0). The per-class table includes true support, prediction count and F1 at both caps in every bucket. Each bucket uses the same 20-class order and assigns zero F1 when its denominator is zero. [Integer transitions](length_bins_by_seed.csv) · [F1 by length and topic](length_class_f1.csv) · [Accuracy figure](length_accuracy.png)

## Which topics separate the methods

At 10% and 192 tokens, L6 alone classified an average **315.7** posts correctly per seed and TF-IDF alone classified **157.3** correctly. Both methods succeeded on 791.0 and both missed 434.0. The largest per-class F1 gains for L6 were baseball (+24.26 points) and medicine (+22.12). TF-IDF led on for-sale posts (+10.47 points) and Mac hardware (+3.51). At the full budget the balance changed. TF-IDF alone recovered **183** posts and L6 alone recovered **155**, with 1,072 shared successes and 288 shared errors. TF-IDF's largest per-class leads were atheism (+12.02 points) and miscellaneous politics (+11.96). L6 retained an advantage on electronics (+6.34 points). [Paired outcomes](paired_outcomes.csv) · [Individual posts at seed 0](paired_posts.csv) · [Topic comparison](class_f1.png)

Religious discussion crossed the same category boundary for both systems. At the full budget, TF-IDF assigned 15 true `talk.religion.misc` posts to `soc.religion.christian`, and L6 assigned 19. Other frequent confusions differed. TF-IDF called 15 motorcycle posts automobiles. L6 called 11 PC hardware posts Mac hardware, and 10 Mac hardware posts PC hardware. The heatmaps normalize each row by the number of posts in the true topic and then average across seeds. The CSV retains the counts and row fractions before averaging. [Heatmaps](confusion_matrices.png) · [Confusion counts and rates](confusion_by_seed.csv) · [Per-topic F1](class_f1_by_seed.csv)

## Eight cases checked against the input text

Every case uses validation seed 0. The first six revisit two types of changes documented by the model owners before test scoring. For sublinear TF, we selected the first medical correction in Xie's list and the regression whose most repeated token was “atheism.” For feature joining, we used Ji's named Mac model, car model, desktop rebuild, and religious-language examples. For truncation, we selected the lexicographically first post ID in each of the space and baseball topics with length 49–192 for which both main methods were wrong at 48 and correct at 192. The cases illustrate these outcomes. Their frequency is measured by the complete paired tables.

| Validation post | Budget | Evidence in the prefix | Predictions and interpretation |
|---|---:|---|---|
| sci.med/58976 | 10% | “a hernia in my right groin was discovered.” | L6 recognized medicine. TF-IDF predicted baseball. Sublinear TF and the joined features both recovered medicine. |
| alt.atheism/53267 | 10% | “Correction: _hard_ atheism is a faith.” | Both main methods predicted atheism. The word recurs amid discussion of faith and God. Sublinear TF changed the call to Christianity. |
| comp.sys.mac.hardware/51676 | 100% | “I have a IIsi” | TF-IDF and the joined model recovered Mac hardware. L6 chose PC hardware. The model name identifies a platform in a question about SIMMs. |
| rec.autos/103203 | 100% | “my '90 MX-6.” | TF-IDF and the joined model recognized an automobile. L6 chose motorcycles on a short repair question. |
| comp.sys.mac.hardware/51620 | 100% | “desktop rebuild” | TF-IDF chose Windows and L6 chose PC hardware. The joined model recovered Mac hardware from the support request. |
| talk.religion.misc/83561 | 100% | “But Jesus died and took it all upon Him” | L6 recovered miscellaneous religion. TF-IDF and the joined model chose Christianity. The two groups share religious vocabulary. |
| sci.space/60162 | 10% | “build a space station system” | The short prefix is mostly a residual reply attribution. TF-IDF chose motorcycles and L6 chose Mideast politics at 48. Both recovered space at 192, where the facility is named. |
| rec.sport.baseball/104399 | 10% | “to catch a ball in his gloved hand.” | An opening aside mentions food poisoning. TF-IDF chose motorcycles and L6 chose medicine at 48. The longer prefix continues the baseball description, and both recovered baseball. |

For the official Plan B conditions, sublinear TF corrected 67 raw TF-IDF errors and introduced 43 at 10% in seed 0. At 100%, feature joining corrected 123 L6 errors and introduced 46. The net changes were +24 and +77 correct posts. These totals include the gains and regressions highlighted above. [Candidate transitions](candidate_transitions.csv) · [Case IDs, hashes and all four predictions](cases.csv)

## Reproduction

Run `python -m experiments.validation_diagnostics` in the repository root. Numerical tables and figures use the committed validation predictions and the split manifest. The case table pairs fixed, reviewed excerpts with the prediction rows at their recorded conditions. When `data/prepared/prefixes_validation.jsonl.gz` is present, the script also checks the exact SHA-256 and matches each excerpt after whitespace normalization. Running `python prepare_data.py` restores the prefixes on another machine. Supply `--output-dir` to compare a fresh run in a separate directory.
