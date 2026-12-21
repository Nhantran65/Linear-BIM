# Appendix A · Data, training and statistical design

## A.1 · Analysis populations

All experiments classify 30-second epochs in the order Wake, N1, N2, N3, REM. Dataset nicknames identify protocols. Use the actual support below in text and captions.

|Protocol|Input channels|D|Evaluated epochs|Partition and checkpoint rule|
|---|---:|---:|---:|---|
|ISRUC-S1|7|224|86,067|100 subjects, rotating 80/10/10 train/validation/test. Both stages validation-selected.|
|Sleep-EDF-20|4|128|32,843|First 30 of 39 ordered recordings, 3 held out per fold. Subject overlap.|
|Sleep-EDF-78|4|128|195,099|First 150 of 153 Sleep Cassette entries, 15 held out per fold. Subject overlap.|
|ISRUC-S3|10|320|8,589|Ten subjects, one held out per fold. Subject-disjoint.|

All protocols use ten folds. In the last three rows both parent and head use the reported fold for checkpoint selection. These comparisons are conditional on selection. Even the update-200 sensitivity analysis retains the selected parent. Sleep-EDF cohorts should not be counted as two independent replications.

**S1.** The NEMAR v1.0.1 cache uses scorer 1, removes the final 30 epochs per subject and unknown labels, and retains scorer disagreements. The seven channels are C3-A2, O1-A2, C4-A1, O2-A1, LOC-A2, ROC-A1 and chin EMG X1. Reference aliases were harmonized with re-referencing for subject 40. Signals go from 200 to 100 Hz without additional bandpass or normalization. The report describes 86,067 valid epochs. Avoid substituting the 87,187 count from a different processing protocol.

**Sleep-EDF.** Use Fpz-Cz, Pz-Oz, horizontal EOG and submental EMG, aligned to 3,000 samples per epoch at 100 Hz. The native EMG rate differs. Remove movement and unknown stages, pool deep sleep into N3, and retain up to 30 minutes of Wake on each edge around sleep. The cache specifies no additional bandpass or normalization. Integer division in the author-compatible generator leaves 9 and 3 recordings unused. Transition analyses cover 16 and 77 subjects. One S20 subject contributes no corrected events to the subject-median analysis.

**S3.** Cohort III extracted channels C3_A2, C4_A1, F3_A2, F4_A1, O1_A2, O2_A1, LOC_A2, ROC_A1, X1 and X2 are resampled to 3,000 points per epoch. The first scorer's label file loses its last 30 rows, with label 5 mapped to index 4. Preserve chronological order for BIM. The repaired shuffled cVAN comparison view has its own seed and does not define the BIM sequence.

## A.2 · Model fitting

Use a shared channel encoder with separable convolution blocks of widths 8, 16, 32, temporal mean pooling, concatenation, feature dropout, a linear 64-unit layer and a five-logit classifier. The head sees the concatenated features before dropout. Each fold trains its own parent. Historical parent histories contain 50 epochs. The S1 recipe uses batch size 32, seed 32 + fold, cross-entropy with a 0.001 separable-kernel L2 penalty and Adam with AMSGrad, ε=1e−7. Cosine restarts start at 0.001, first period 10 optimizer steps, doubling the period without shrinking its amplitude.

Freeze the selected parent. Cache embeddings and logits, then train a fresh residual head for 200 full-batch updates with Adam (0.001, β₁=0.9, β₂=0.999, ε=1e−8, AMSGrad off), gradient norm clipping at 5 and Eq. 8. S1 keeps the first strictly best validation accuracy at each stage. Outer test evaluation follows checkpoint freezing. The S1 report records one opening per fold. The export checks subject sets and pooled scores, while this timing relies on the historical manifest.

|Variant|Definition|S1 head parameters|
|---|---|---:|
|U0|Frozen self-trained ULW parent|0|
|C0|Separately fitted current-only projection and readout|3,685|
|T0|Bidirectional GRU, 16 units per direction, affine residual|23,397|
|BFIX|BIM with initial poles frozen|4,648 stored, 4,645 trainable|
|B0|Linear-BIM with learned poles|4,648|
|Z0|B0 with all 12 temporal coordinate blocks zeroed after training|same weights as B0|

Z0 retains only the direct projection block and bias. Source deletion also retains the local portions inside memory and innovation. C0 is fitted independently. Mixing these controls changes the question.

## A.3 · Statistical unit

For S1 compute each subject's paired accuracy difference in percentage points from their test predictions. Resample 100 subject differences with replacement 10,000 times using NumPy default_rng(32). Report the 2.5th and 97.5th percentiles of the means and the two-sided paired Wilcoxon signed-rank test against zero. The mean weights subjects equally. Pooled accuracy weights epochs equally. The interval is conditional on the fitted folds and omits training-seed and fold-fitting variability. This is a secondary analysis of saved predictions. No preregistration or multiplicity adjustment is assumed.

For Sleep-EDF resample eligible subject summaries in the same way using the original seeds in Appendix C.4. Fold win counts are descriptive. Correlated epochs, overlapping training folds and selection preclude treating fold wins as independent trials. Generalization across sites, backbones, channel subsets or clinical workflows requires separate evaluation.
