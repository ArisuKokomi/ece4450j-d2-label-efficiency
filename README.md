# How many labeled posts does a topic classifier need?

**ECE4450J · Introduction to Machine Learning · Team 07 · Project D2**

Zhuoyang Xie, Chenkai Ji and Youchen Jiang

[Final report](report/Team07_D2.pdf) · [Individual contributions and AI use, p. 9](report/Team07_D2.pdf#page=9) · [Test results](outputs/final_evaluation/) · [Validation error analysis](outputs/validation_diagnostics/analysis.md)

On 20 Newsgroups, frozen MiniLM-L6 reached our target with **2,404 training labels (25%)**. TF-IDF needed **9,616 (100%)**. This saves 7,212 training labels (75%). Counting the same 1,698 validation labels for both methods reduces the saving to **63.74%**. We measured label counts. Annotation time may vary across posts.

## 1. Verify the submitted results

Run commands from the directory containing this README. The project uses Python scripts throughout. A CPU is sufficient. After environment setup, the following check works offline with the submitted files alone.

```shell
conda env create -f environment.yml
conda activate ece4450j-d2
python verify_submission.py
```

[environment.yml](environment.yml) pins Python 3.10.21, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.6.1, PyTorch 2.6.0 and Transformers 4.49.0, among other dependencies. Use the pinned versions for exact file comparisons.

[verify_submission.py](verify_submission.py) verifies the saved diagnostic and timing files against their locks, checks the nested training samples and text hashes, recomputes validation scores, and compares every selected C with its recorded grid. It then runs the official scorer and validation analysis in a temporary directory. It compares eight evaluation files and nine diagnostic tables byte for byte with the saved outputs. A successful run ends with the following message.

```text
PASS: 497,112 blind predictions scored. All 17 CSV/JSON files match byte for byte.
```

To keep a separate copy of the recalculated tables or export the two baseline figures, use the commands below. Choose fresh replay directories each time. The plotting command reads the archived scores and writes to `report/figures/`. The PDF contains its own figures.

```shell
python score_test.py --output-dir outputs/replay_evaluation
python -m experiments.plot_final_evaluation
python -m experiments.validation_diagnostics --output-dir outputs/replay_validation_diagnostics
```

## 2. Read the results

**Experiment 1 — label budget.** We fixed the target at the mean TF-IDF validation Macro-F1 for 2,404 labels (25%) and 192 tokens, using all three seeds. We compared the unrounded [target](outputs/tfidf_validation/lock.json) of `0.6307808362002119` with mean test Macro-F1. Each row gives the first measured budget to reach it. The last column uses the full training pool for every method.

| Method | Training labels | With validation | Test Macro-F1 at first crossing | Test accuracy at 100% |
|---|---:|---:|---:|---:|
| TF-IDF | 9,616 (100%) | 11,314 | 0.6518 | 66.2% |
| Frozen MiniLM-L6 | 2,404 (25%) | 4,102 | 0.6411 | 68.0% |
| Log TF-IDF | 9,616 (100%) | 11,314 | 0.6592 | 67.0% |
| TF-IDF + MiniLM-L6 | 962 (10%) | 2,660 | 0.6331 | 70.1% |

Log weighting improved TF-IDF at all five budgets but did not reduce the first qualifying budget. The hybrid passed at 962 labels (10%) in only two of three runs. Requiring all three runs to pass moves its first crossing to 2,404 labels (25%). These are the first successful budgets we measured. A smaller, untested budget might also have passed.

**Experiment 2 — input length.** With 962 training labels (10%), reducing the cap from 192 to 48 tokens shortened 5,946 of 7,532 test posts (78.9%). Test Macro-F1 fell by **14.90 points for TF-IDF** and **6.89 for MiniLM**. Both training and evaluation inputs changed. One point equals 0.01 Macro-F1.

| Report evidence | Saved data |
|---|---|
| Label savings and learning curves, pp. 1–3 | [First crossings](outputs/final_evaluation/target_budgets.csv), [means and sample SDs](outputs/final_evaluation/learning_curve.csv), [individual runs](outputs/final_evaluation/conditions.csv) |
| Truncation and uncertainty, pp. 3–4 | [Length comparison](outputs/final_evaluation/length_summary.csv), [paired intervals](outputs/final_evaluation/paired_bootstrap.csv), [validation length bins](outputs/validation_diagnostics/length_bins_mean.csv) |
| Validation experiments, p. 5 | [Wider C grid](outputs/regularization_grid_validation/grid_results.csv), [word features](outputs/tfidf_feature_ablation/conditions.csv), [L12](outputs/minilm_l12_validation/conditions.csv), [feature removal](outputs/minilm_ablation.csv) |
| Errors and split differences, p. 6 | [Validation cases](outputs/validation_diagnostics/cases.csv), [paired outcomes](outputs/validation_diagnostics/paired_outcomes.csv), [test scoring record](outputs/final_evaluation/evaluation.json) |
| CPU cost, p. 7 | [Per-condition times](outputs/same_machine_timing/condition_timings.csv), [encoding passes](outputs/same_machine_timing/encoding_timings.csv), [full workloads](outputs/same_machine_timing/summary.csv) |

Table 7 compares 15 runs per method at 192 tokens. The full workload adds three 48-token runs to each baseline. Timing used one AMD Ryzen 9 8945HX, four CPU threads and batches of 32. First-pass encoding is charged once per cap. Wall time depends on hardware and cache state.

## 3. Data and model selection

[prepare_data.py](prepare_data.py) reads the public [20 Newsgroups by-date corpus](https://people.csail.mit.edu/jrennie/20Newsgroups/) through scikit-learn. It strips headers, footers and quoted replies and keeps empty posts. The official test set contains the later 7,532 posts. A stratified 15% holdout from the 11,314 earlier posts leaves 9,616 training and 1,698 validation posts (seed 42).

- [splits.csv](data/prepared/splits.csv) records post IDs, labels, partitions and body lengths. IDs contain the topic directory and serve only as join keys. Features come from body text alone.
- [samples.csv](data/prepared/samples.csv) fixes nested, stratified samples for seeds 0, 1 and 2. The five budgets are 481 (5%), 962 (10%), 2,404 (25%), 4,808 (50%) and 9,616 (100%). All three full samples coincide.
- [summary.json](data/prepared/summary.json) records versions, class mapping, counts and SHA-256 digests. Both methods receive the same original character spans for the first 48 or 192 MiniLM subword tokens, excluding special tokens.
- [TF-IDF](validation_models.py) learns its vocabulary and IDF within each training subset. [Frozen MiniLM](minilm_features.py) averages non-padding token states and normalizes each 384-dimensional vector. The hybrid concatenates the two feature blocks for each post.
- Each formal run uses L2 logistic regression with L-BFGS, tolerance `1e-4` and at most 1,000 iterations. Validation Macro-F1 selects C from `0.1, 1, 10`. Ties favor the smaller C. The separate feature-removal ablation uses three stratified folds inside training (seed 42).
- TF-IDF chose the largest C in all 18 baseline conditions. A wider grid left all 12 selections in the diagnostic experiment unchanged. We also tested word weighting, bigrams and the deeper L12 encoder on validation data. We retained the original grid and locked two extensions, log TF-IDF and the hybrid, before scoring. L12 has no official test result.

**Test isolation.** Each baseline covers 5 budgets × 3 seeds at 192 tokens plus 3 seeds at 48 tokens and 10%, giving 18 conditions. Each extension covers 15. The four exports contain predictions without a true-label column. [score_test.py](score_test.py) checks the locks, file hashes, selected C values, post IDs and input hashes before joining test labels. This gives (18 + 18 + 15 + 15) × 7,532 = 497,112 predictions. The test set scores locked runs and measures target crossings. We selected C, the features and the target before test scoring. In the repository history, commit `d97cf5e` contains all four blind exports and `11069aa` adds their scores.

Paired 95% intervals use 2,000 bootstrap draws of test post IDs (seed 4450), shared across methods and seeds. They describe test sampling for the fitted models. They exclude retraining uncertainty.

## 4. Restore the text and audit individual experiments

Skip this step for the offline check in Section 1. For training or text-level audits, run the following command in the submitted directory.

```shell
python prepare_data.py
```

The first run requires internet access for the corpus and the pinned [MiniLM-L6 tokenizer](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). If the default archive download fails, the script can retrieve the original MIT archive and check its SHA-256. It verifies the existing manifests before restoring `data/prepared/prefixes_*.jsonl.gz`. No manual download or private dataset is needed.

Training downloads the frozen L6 weights and the depth experiment uses [MiniLM-L12](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2/tree/a50ef00143b4d5391434df20ae11632588ac25be). Downloaded files live in `.cache/` and encoded vectors in `data/embeddings/`. Once the relevant files are cached, `python prepare_data.py --offline` can reconstruct the prefixes. Run `python verify_submission.py` again with the prefixes present to check the eight validation excerpts against the source text.

To audit the saved runs in more detail, use these commands after restoring the prefixes. They cover the initial 962-post pilot, the formal baselines, validation experiments, extension exports and timings.

```shell
python verify_validation.py
python verify_tfidf.py
python export_tfidf.py --verify-only
python run_minilm.py verify-validation
python run_minilm.py verify-export
python -m experiments.minilm_l12 --verify-only
python -m experiments.regularization_grid --verify-only
python -m experiments.tfidf_feature_ablation --verify-only
python -m experiments.plan_b_candidates verify-all
python -m experiments.same_machine_timing --verify-only
```

## 5. Retrain the models

**For a baseline replay in the submitted directory**, first restore the text as in Section 4. These commands match Appendix A. They create new output directories. MiniLM reads the submitted TF-IDF lock for the common target. The standard scorer continues to read the original exports.

```shell
python run_tfidf.py --output-dir outputs/replayTF
python run_minilm.py validate --output-dir outputs/replayL6
python export_tfidf.py --validation-dir outputs/replayTF --output-dir outputs/replayTFout
python run_minilm.py export --validation-dir outputs/replayL6 --output-dir outputs/replayL6out
```

**For a complete rebuild**, start in a separate working directory containing the root Python files, `experiments/`, `environment.yml` and the three manifests under `data/prepared/`. Leave `outputs/` absent in this new directory. This keeps the submitted evidence intact and lets each stage read the preceding stage’s default output paths. The commands below use the activated environment from Section 1.

```shell
# Prepare inputs and run the shared validation pilot.
python prepare_data.py
python run_validation.py

# Fit the baselines. TF-IDF establishes the target used by MiniLM.
python run_tfidf.py
python run_minilm.py validate

# Run validation diagnostics and ablations.
python -m experiments.regularization_grid
python -m experiments.tfidf_feature_ablation
python -m experiments.minilm_l12
python -m experiments.minilm_ablation

# Generate four blind exports. Plan B fits and exports both extensions.
python export_tfidf.py
python run_minilm.py export
python -m experiments.plan_b_candidates run-all

# Measure CPU costs, score the frozen runs and rebuild the analysis.
python -m experiments.same_machine_timing
python score_test.py
python -m experiments.validation_diagnostics
python -m experiments.plot_final_evaluation
```

Compare `outputs/final_evaluation/learning_curve.csv`, `target_budgets.csv` and `length_summary.csv` with the submitted tables. Run times, timestamps and hashes of newly generated run records can change. The submitted `outputs/validation_diagnostics/analysis.md` is a written interpretation of the archived results.

## 6. Regenerate the PDF (optional)

The [report source](report/build_report.py) reads the archived data and draws its own charts. The separate PDF dependency is only required for this step. Use Windows with Calibri, Georgia and Consolas, or set `D2_FONT_DIR` to a directory containing the font files named in the source. Close any PDF viewer that locks the file. Running this command replaces `report/Team07_D2.pdf`.

```shell
python -m pip install reportlab==4.4.10
python report/build_report.py
```

The builder checks the main results before writing the report. The narrative, case interpretations and references describe the submitted runs. Review them if using different data or settings.
