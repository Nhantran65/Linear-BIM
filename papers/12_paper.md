# Linear-BIM: Auditing Temporal Corrections in Lightweight Sleep Stage Scoring

## Abstract

A temporal model can correct an ambiguous sleep stage using neighboring epochs, yet the same context can overturn a correct prediction. We introduce Linear-BIM, a bidirectional temporal residual head for a frozen multimodal epoch classifier. Three shared exponential decay factors produce memories and innovations. BIM-Explain separates their overlapping current-epoch content from past and future evidence, yielding eight terms that sum exactly to the added logit correction in real arithmetic. On ISRUC-S1, with separate training, validation and test subjects, the 4,648-parameter head raises pooled accuracy from 76.59% to 80.20% and macro-F1 from 74.44% to 77.65%. Accuracy improves for 87 of 100 subjects. Three additional comparisons reuse held-out labels for checkpoint selection and show varying sensitivity to checkpoint choice. Across corrected S1 epochs, the median share of positive margin support from context is 95.65%, falling to 46.81% among corrected N1 epochs. Exact accounting makes this heterogeneity visible and confines the explanation to the temporal correction.

## 1. Introduction

Consider a 30-second epoch scored as Wake by an epoch classifier and as N1 after temporal refinement. To understand the reversal, it is useful to know whether the new classifier simply reweighted the same epoch or relied on adjacent sleep stages. A recurrent memory usually mixes both sources. Zeroing its output therefore changes both at once.

Sequence models such as DeepSleepNet and SeqSleepNet incorporate context in sleep staging [1,2]. Lightweight classifiers such as TinySleepNet and ULW-SleepNet motivate a complementary engineering question [3,4]. How much temporal information can a small additional module exploit once an epoch classifier has been trained? Attention-based sleep staging and feature attribution methods address related questions about model decisions [5–7]. Here the object of explanation is deliberately narrow, the change in a class margin introduced by the added module.

We make three contributions. First, we design a bidirectional residual head with three decay factors shared across directions and feature dimensions. Second, we derive an additive separation of current, past, future and bias terms and use it to audit fixed-checkpoint decisions. Third, we compare matched predictions on disjoint test subjects and examine when context supports corrections, when it supports errors and how checkpoint choice affects the comparison.

## 2. Method

![Two paths from a frozen classifier to the final logits and the eight-term residual audit](figures/fig1_model.png)

**Figure 1.** A frozen multimodal ULW-SleepNet supplies embeddings and base logits. Two scans share three decay factors. The affine head reads the current projection, six memories and six innovations. The lower row partitions its residual by temporal source.

For epoch $t$, let $e_t$ and $z_t^0$ denote the frozen embedding and logits. We project the embedding to 16 dimensions and parameterize stable decay factors by

$$p_t=\tanh(Pe_t+a),\qquad \lambda_k=\sigma(\beta_k),\quad k=0,1,2. \tag{1}$$

We initialize the e-folding times to 2, 4 and 8 epochs. With $s=-1$ for the past scan and $s=+1$ for the future scan, the boundary states outside each recording are zero. We compute

$$m_{tk}^s=\lambda_k m_{t+s,k}^s+(1-\lambda_k)p_t,\qquad d_{tk}^s=p_t-m_{tk}^s. \tag{2}$$

Stacking poles within each direction gives

$$q_t=[p_t;m_t^-;m_t^+;d_t^-;d_t^+],\quad z_t=z_t^0+Wq_t+b. \tag{3}$$

The 208-dimensional readout starts with zero weights and bias, preserving the parent at initialization. We optimize only the head on fixed parent outputs. The scans have linear cost in sequence length and require offline access to the recording.

**BIM-Explain.** For a single pole and direction, write $n$ for the adjacent state, and $M,I$ for the readout blocks applied to memory and innovation. Substitution gives

$$Mm+Id=[(1-\lambda)M+\lambda I]p+\lambda(M-I)n. \tag{4}$$

The first term depends solely on the current epoch. The adjacent state contains only preceding or only following epochs. Collecting all current terms, including the direct projection block, into $L_t$ gives

$$z_t-z_t^0=L_t+\sum_{k=0}^2(H_{tk}^-+H_{tk}^+)+b,\qquad H_{tk}^s=\lambda_k(M_k^s-I_k^s)m_{t+s,k}^s. \tag{5}$$

For a class pair, each source contributes the difference of its two logit entries. Removing sources subtracts their five-dimensional contributions before classification. Appendix B derives this operation and distinguishes it from masking feature blocks.

## 3. Experimental design

We score Wake, N1, N2, N3 and REM in 30-second epochs. For ISRUC-S1 [9], we use seven channels and ten rotating splits of 80 training, 10 validation and 10 test subjects. We select both the self-trained ULW parent and the head on validation accuracy and evaluate frozen checkpoints on the test subjects. We compare a current-only head, a bidirectional GRU and a fixed-pole version using the same parent.

For Sleep-EDF [8] we also follow recording-wise protocols with subject overlap. ISRUC-S3 uses subject-disjoint folds. In all three secondary comparisons the reported fold also selects checkpoints. We measure sensitivity by substituting the final head update while retaining the selected parent. Appendices A and C document exclusions and fold counts.

We fit the parent for 50 epochs and train the residual head by full-batch cross-entropy for 200 Adam updates at a learning rate of 0.001. We report accuracy (ACC), macro-F1 (MF1), N1 F1 and Cohen's κ from pooled confusion counts. For S1 we also bootstrap paired subject accuracy differences with 10,000 subject resamples.

## 4. Results

### 4.1. Matched performance

**Table 1.** ISRUC-S1 outer-test performance on 86,067 epochs. Parameter counts cover the added head. Scores except κ are percentages.

|Head|Parameters|ACC|MF1|N1 F1|κ|
|---|---:|---:|---:|---:|---:|
|Parent alone|0|76.59|74.44|46.73|0.697|
|Current only|3,685|78.14|75.08|44.60|0.716|
|Bidirectional GRU|23,397|79.44|76.69|46.50|0.733|
|BIM, fixed poles|4,648|80.17|77.61|49.23|0.743|
|Linear-BIM|4,648|80.20|77.65|49.30|0.743|

Linear-BIM improved pooled accuracy by 3.61 percentage points (pp) and macro-F1 by 3.21 pp. Gains were positive in all ten folds. The mean subject gain was 3.56 pp (95% bootstrap interval 2.78 to 4.44 pp, two-sided Wilcoxon signed-rank p < 0.001). Figure C1 shows the spread. The current-only head recovered part of the gain. Fixed poles yielded accuracy within 0.04 pp of learned poles, giving little evidence that adapting the time constants was essential here.

**Table 2.** Secondary comparisons with held-out selection. Arrows show matched parent and selected head. The last column uses the same parent with head update 200. Positive fold counts refer to selected ACC.

|Protocol|Epochs|ACC (%)|MF1 (%)|Δ ACC (pp)|Folds|Δ final (pp)|
|---|---:|---|---|---:|---:|---:|
|S20|32,843|87.07 → 88.00|80.91 → 82.59|+0.93|9/10|+0.22|
|S78|195,099|82.18 → 84.04|75.22 → 78.31|+1.86|10/10|+1.69|
|S3|8,589|82.08 → 83.12|80.80 → 81.77|+1.04|6/10|−3.42|

The final S78 head retained gains in all folds. On S3 the final head reduced accuracy in eight folds, tied in one and improved in one. The favorable selected comparison therefore depends strongly on checkpoint choice. Fixing only the head update leaves parent selection unchanged.

### 4.2. What changed the prediction?

![N1 versus Wake margin falls with local evidence and rises with past and future evidence](figures/fig2_margin.png)

**Figure 2.** One corrected S20 epoch. Dark bars are margin levels. Colored bars are signed increments. Removing both past and future leaves an N1–Wake margin of −0.627. The full margin is +1.422.

The parent favored Wake by 0.243 logits. Local evidence further favored Wake (−0.457) and the bias added +0.072. Past and future evidence contributed +0.810 and +1.239, reversing the ordering. Across S20 and S78 the maximum errors in reconstructing saved residuals after floating-point reconciliation were respectively 1.33×10⁻¹⁵ and 8.88×10⁻¹⁶ (Appendix B).

**Table 3.** Fixed-weight S20 interventions (%). Source deletions preserve all local terms. Coordinate masks can also remove local information.

|Intervention|ACC|MF1|N1 F1|
|---|---:|---:|---:|
|Full|88.00|82.59|52.91|
|Delete past and future|85.91|80.36|47.86|
|Delete past|86.19|80.59|47.50|
|Delete future|87.35|81.86|51.64|
|Mask memory|87.78|82.15|51.33|
|Mask innovations|87.37|81.56|49.97|

Deleting both directions reduced ACC by 2.09 pp. Removing past evidence had a larger effect than removing future evidence on S20. The single-scale coordinate masks reduced accuracy by 0.21–0.27 pp (Appendix C). These interventions describe dependence of the fitted model and do not predict performance after retraining.

### 4.3. Context also supports mistakes

For corrections, we compare the true stage against the parent's wrong prediction. For harms, we compare the new wrong prediction against the true stage. We measure the portion of positive residual margin contributions supplied by the six context groups (Eq. 7, Appendix B).

S1 had 6,236 corrections and 3,132 harms. Median contextual support was high for both (95.65% and 95.47%). Among 991 corrected N1 events the median was only 46.81%. The mean of per-subject medians for corrected N1 was 51.51% (95% interval 46.05–57.16%). The example in Figure 2 therefore cannot establish that most N1 corrections rely predominantly on context across datasets.

On S20 and S78, median contextual support was 75.81% and 81.92% for corrections, compared with 65.42% and 78.00% for harms. We additionally measured the absolute share of the final winner–runner-up coordinate margin carried by innovations, excluding bias. The mean within-subject transition-minus-stable difference was 0.1001 [0.0751, 0.1244] on S20 and 0.1180 [0.1059, 0.1303] on S78. This association uses neighboring reference labels and a specific feature parameterization.

## 5. Discussion and conclusion

The strongest evidence for transfer to unseen subjects comes from S1. Its separately trained current-only head improves accuracy over the parent, yet leaves a gap of 2.05 pp to Linear-BIM. Conversely, removing all temporal sources from the trained S1 head leaves only 69.47% accuracy. A model optimized jointly over local and contextual terms can rely on cancellation between them. Deleting one component after fitting can thus produce a poor stand-alone predictor.

The head adds 3,112 parameters for four channels, 4,648 for seven and 6,184 for ten. These counts do not establish device latency or energy use. Our experiments cover one backbone family and offline scoring. Sleep-EDF subject overlap, secondary checkpoint selection and differences in channel sets limit comparisons across cohorts. The decomposition accounts for the added logits exactly under the stated grouping. It leaves the frozen classifier unexplained. A useful next experiment would compare a retrained past-only head with the bidirectional model on the same disjoint subjects.

[References](16_references.md) · [Appendix A](13_appendix_A.md) · [Appendix B](09_methods.md) · [Appendix C](15_appendix_C.md) · [Appendix D and Figure C1](17_appendix_D.md)
