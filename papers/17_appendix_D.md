# Appendix D · Evidence and reproducibility

## D.1 · Subject heterogeneity (companion to C.1)

![Sorted paired accuracy differences on ISRUC-S1](figures/figC1_subjects.png)

**Figure C1.** Paired change in accuracy for each of the 100 ISRUC-S1 test subjects, sorted by gain. Each bar compares Linear-BIM with its own frozen parent. The dashed line is the equally weighted mean (+3.56 pp). The ordering conveys no temporal or subject identity information.

S1 had 62,786 epochs correct under both models, 13,913 errors under both, 6,236 corrections and 3,132 harms. The net 3,104 extra correct classifications divided by 86,067 epochs gives the pooled gain. The source-level no-context result (69.47%) differs from Z0 (77.13%) because Z0 removes the current portions of temporal blocks as well. The N1-specific support interval in §4.3 covers 95 subjects with corrected N1 events. These attribution figures come from the frozen S1 explanation report.

## D.2 · Worked example

S20, fold 0, entry 0, epoch index 60. The reference label is N1. All entries are contributions to the N1 minus Wake logit margin. Values are rounded for display.

|Source|Pole 0|Pole 1|Pole 2|Total|
|---|---:|---:|---:|---:|
|Past|0.078962|0.081554|0.649163|0.809679|
|Future|0.138651|0.352299|0.748457|1.239407|
|Local aggregate|—|—|—|−0.456692|
|Bias|—|—|—|0.072343|

Start with −0.243013. Adding local and bias gives −0.627362. Adding past alone to this subtotal gives approximately +0.182316. Adding future as well gives +1.421723. The negative subtotal in Figure 2 removes **both directions**. Deleting only past from the full margin would give approximately +0.612. This resolves the ambiguous wording of the original PDF caption. The figure illustrates one selected correction.

## D.3 · Version reconciliation for editors

|Issue|Editorial decision|
|---|---|
|Original Table I vs older TeX|Use the PDF's self-trained matched parents. Earlier official-weight comparisons give +1.13/+2.65 pp on S20/S78 and lack S3. Never subtract these gains from the matched rows.|
|FLOPs|The PDF states 7.89M Sleep-EDF parent FLOPs. The ledger gives 3,498,352 MACs or 6,996,704 FLOPs at two per MAC. The discrepancy remains unresolved. Report dense head MACs separately (3,088 / 4,624 / 6,160 for D=128 / 224 / 320), plus 96 scalar IIR updates.|
|Parameter totals|Parent + head = 13,337 + 3,112 = 16,449 on Sleep-EDF, 19,481 + 4,648 = 24,129 on S1, 25,625 + 6,184 = 31,809 on S3.|
|S1 version|Use only the 7-channel validation-selected clean run. The author-style and channel-ablation folders refer to other protocols. S1 does not appear in the original PDF.|
|S1 interval|The local rebuttal v2 reports [2.75, 4.45] pp without the resampling seed in that text. The draft uses the independently computed [2.78, 4.44] pp with seed 32. Do not describe this as an exact reproduction of the rebuttal interval.|
|Original Table II|New Table 3 is a subset. See C.3 for every original intervention, including masking each scale.|
|Legacy files|The original PDF, historical scripts, large reports and old figure variants are local inputs. The new Markdown manuscript is an editorial reconstruction. No complete original TeX project was available.|

## D.4 · Sources and verification

All paths below are relative to the repository root at base revision `cb23fe9`. The [audit](../review_evidence/README.md) and [review bundle](../review_evidence/paper_v1.json) link the original PDF to source paths and SHA-256 hashes. The [supplement](supplement.json) adds hashes for the S1 and sensitivity analyses.

|Evidence|Local source|What is checked|
|---|---|---|
|Original matrices, counts, bootstrap summaries, example|[export_review_evidence.py](../scripts/export_review_evidence.py) lists 11 inputs|[check_review_evidence.py](../scripts/check_review_evidence.py) recomputes metrics, subject intervals, margin arithmetic and optional hashes|
|Training histories|artifacts/frozen/{s20,s78,s3}/report.json|[export.py](export.py) reads each last update, multiplies held-out ACC by fold support and rounds to integer correct counts|
|S20/S78 events|attrib_s20, attrib_s78 paths in paper_v1.sources|export.py recomputes pooled medians and post-allocation completeness from saved source vectors|
|S1 scores|artifacts/frozen/sleep_ulw_isruc_s1/reports/isruc-s1-clean-2026-08-30/|export.py verifies the NPZ hash, subject partitions and six confusion matrices against report.json|
|S1 source audit|Same S1 directory, bim-explain/report.json|Report fields copied to supplement.s1_audit. Attribution generation is not replayed.|
|S1 interval and paired test|supplement.paired_counts rows contain fold, n, parent correct, BIM correct|[build.py](build.py) recomputes pooled counts, subject gains, interval, Wilcoxon and Figure C1|
|S20/S78/S3 protocol|[configs](../configs/paper/) and [recipes](../experiments/recipes/), local data/{s20/cache-author-literal,s78/cache,s3/cache/isruc_s3_source}/manifest.json|Check inclusion and channels against cache metadata before changing the description.|

In the full local workspace only, refresh the derived supplement from frozen sources using the following commands. The first command replaces supplement.json. The second replaces Appendix C and figure files.

```bash
uv run --no-project --with numpy python papers/export.py
uv run --no-project --with numpy --with scipy --with matplotlib python papers/build.py
```

For a compact checkout use the two commands in [README](README.md) instead. A missing source count is expected without local artifacts. No training or preprocessing is performed by these checks.

## D.5 · Scope of the code release

The supported package trains heads over prepared embeddings and evaluates supplied frozen outputs. Historical training authorities under the local archive/legacy directory are sleep_ulw_author_literal_bim/run_experiment.py, sleep_ulw_s78_author/run.py, sleep_cvan_matched_benchmark/run_linear_bim.py and sleep_ulw_isruc_s1/run.py. The S1 data and explanation routines are in the same historical package. The S20 attribution runner is sleep_ulw_bim_explain_88/run_full_leaky.py. Other exploratory backbones, spike models, pilot folds, joint training, official-weight forensics and cVAN runs are outside these tables. Do not pool results across these runs.

A reproduction from raw signals additionally requires the authorized data releases, the original cache and split rules, compatible software, training scripts and weights or a full retraining run. The portable numerical package contains derived statistics and figures. It does not redistribute raw polysomnography.
