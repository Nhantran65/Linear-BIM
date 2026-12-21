# Appendix B · Linear-BIM and BIM-Explain

## B.1 · Frozen interface and temporal map

For each recording of length $T$, epoch $t$ yields an embedding $e_t\in\mathbb R^D$ and logits $z_t^0\in\mathbb R^5$. Each channel contributes 32 pooled features before the parent's dense layer. The parent remains in evaluation mode. With $h=16$, $P\in\mathbb R^{h\times D}$ and three scalar parameters $\beta_k$,

$$
p_t=\tanh(Pe_t+a),\qquad \lambda_k=\sigma(\beta_k),\qquad
\tau_k=-1/\log\lambda_k. \tag{1}
$$

Initialize $\beta_k=\mathrm{logit}(\exp(-1/\tau_k))$ with $\tau=(2,4,8)$ epochs, equivalent to 1, 2 and 4 minutes. Sharing is across directions and features within a pole. There is no ordering constraint during learning.

$$
m_{tk}^s=\lambda_k m_{t+s,k}^s+(1-\lambda_k)p_t,\qquad
d_{tk}^s=p_t-m_{tk}^s,\quad s\in\{-1,+1\}. \tag{2}
$$

Use $m_{0k}^-=m_{T+1,k}^+=0$. For $s=-1$ scan in increasing time, for $s=+1$ in decreasing time. Each state includes the current epoch. An innovation measures deviation from this smoothed representation. The bidirectional result requires future samples.

$$
q_t=[p_t;m_t^-;m_t^+;d_t^-;d_t^+],\quad
r_t=Wq_t+b,\quad z_t=z_t^0+r_t. \tag{3}
$$

Stack each direction in pole order 0,1,2. The 208 coordinates feed $W\in\mathbb R^{5\times208}$. Both readout parameters start at zero, so the initial predictions equal the parent. “Linear” describes the readout and temporal scans at fixed poles. The projection contains a nonlinearity. For fixed width and pole count the scan cost grows linearly with recording length.

## B.2 · Why deleting memory does not isolate time

Suppress $t,k,s$. Let $n$ denote the adjacent state $m_{t+s,k}^s$. Then $d=\lambda(p-n)$. For corresponding memory and innovation weight blocks $M,I\in\mathbb R^{5\times16}$,

$$
Mm+Id=\underbrace{[(1-\lambda)M+\lambda I]p}_{\text{local}}
+\underbrace{\lambda(M-I)n}_{\text{context}}. \tag{4}
$$

In the past direction, $n=(1-\lambda)\sum_{j=1}^{t-1}\lambda^{j-1}p_{t-j}$. In the future direction the sum runs to $T-t$ and uses $p_{t+j}$. Neither sum includes $p_t$. This also proves that an empty side contributes zero in exact arithmetic. For $T=1$ only local and bias terms remain.

$$
L_t=W_p p_t+\sum_{s,k}[(1-\lambda_k)M_k^s+\lambda_k I_k^s]p_t,
\quad H_{tk}^s=\lambda_k(M_k^s-I_k^s)m_{t+s,k}^s,
\quad r_t=L_t+\sum_{s,k}H_{tk}^s+b. \tag{5}
$$

There are eight source groups. In contrast, the coordinate view has 13 feature blocks plus bias. Since $d=p-m$, the coordinate basis is redundant. Adding $A$ to $M$ and $I$ and subtracting $A$ from $W_p$ leaves $r$ and the source split unchanged but can change a coordinate mask. Consequently, innovation masking measures reliance in this fitted parameterization. It cannot establish the necessity of innovation features after retraining.

## B.3 · Estimands

For class pair $(a,b')$ and source vectors $c_g$, define

$$
u_g=c_g[a]-c_g[b'],\quad
z[a]-z[b']=z^0[a]-z^0[b']+\sum_g u_g,\quad
z^{\setminus S}=z-\sum_{g\in S}c_g. \tag{6}
$$

Take the argmax again across all five logits after deletion. A pairwise sign change alone only establishes a reversal between those two classes. For a correction use (truth, parent prediction), for a harm use (final prediction, truth). With $[x]_+=\max(x,0)$,

$$
R=\frac{\sum_{g\in H}[u_g]_+}{\sum_{g\in\{L,H_0^-,H_1^-,H_2^-,H_0^+,H_1^+,H_2^+,\mathrm{bias}\}}[u_g]_+},
\qquad
J=\frac{\sum_{j=7}^{12}|v_j|}{\sum_{j=0}^{12}|v_j|}. \tag{7}
$$

$H$ means the six separate context terms. Rectify each before summing. $v_j$ is the coordinate margin for the final winner versus runner-up. $J$ excludes bias. Return zero for a zero denominator. $R$ is a fraction of supporting evidence, not the fraction of correct decisions caused by context.

A transition is an epoch whose true stage differs from either available neighbor within the same ordered entry. Both sides of a change count. For subjects with both subsets, compute $D_i=\overline J_{i,transition}-\overline J_{i,stable}$ and average subjects equally. The separate correction analysis averages subject medians of $R$ among subjects with corrections. Its interval does not apply to the pooled event median.

## B.4 · Optimization and metrics

$$
\mathcal L=-\frac{1}{|V|}\sum_{(i,t)\in V}\log\mathrm{softmax}(z_{it})_{y_{it}},
\qquad N_{head}=16(D+1)+3+5(208+1). \tag{8}
$$

$V$ indexes real training epochs. Pad sequences only within a batch, reset states per recording, mask invalid features and exclude padding from loss and metrics. Dense MACs per epoch equal $16D+1040$ plus 96 scalar state updates counted separately. This excludes nonlinearities, elementwise additions, memory traffic and data preparation.

With confusion counts $C$ (true rows), row and column totals $r_i,c_i$, and $N=\sum C$, report $A=\mathrm{tr}(C)/N$, $F_i=2C_{ii}/(r_i+c_i)$, $MF1=\sum_i F_i/5$, $p_e=\sum_i r_ic_i/N^2$, $\kappa=(A-p_e)/(1-p_e)$. Pool matrices before computing metrics. Compute differences before rounding.

## B.5 · Implementation and precision

|Operation|Source relative to src/linear_bim|
|---|---|
|Embedding before linear Dense-64|[models/backbone.py](../src/linear_bim/models/backbone.py), LinearPaperULW.forward|
|Projection, scan, masks, initialization|[models/bim.py](../src/linear_bim/models/bim.py), BIM.features, direct_memories, masked_memories|
|Masked head objective|[training/head.py](../src/linear_bim/training/head.py)|
|Coordinate blocks and deletions|[explain/core.py](../src/linear_bim/explain/core.py), GROUP_SLICES, DELETION_GROUPS|
|Source split, outcomes, transitions|[explain/full_core.py](../src/linear_bim/explain/full_core.py), pure_local_history_decomposition, outcome_codes, transition_mask|
|Frozen input and scoring|[data/npz.py](../src/linear_bim/data/npz.py), [evaluation/frozen.py](../src/linear_bim/evaluation/frozen.py)|

For saved features, recover $n=(m-(1-\lambda)p)/\lambda$ in float64. The implementation assigns the difference between saved residual and summed source terms to $L$. Maximum allocations were 1.71e−6 (S20), 6.73e−6 (S78) and 1.52e−6 (S1). Post-allocation completeness measures bookkeeping precision. The identity itself follows from Eq. 4. The coordinate implementation separately allocates current and temporal rounding differences to block 0 and block 1. Neither operation explains the parent logits, attributes individual raw samples or identifies a physiological mechanism.
