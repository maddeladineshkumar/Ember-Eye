# Complete Scientific Methodology (`AMDR-HN`, `METHODOLOGY.md`)

This specification defines the complete mathematical formulation of **Asymmetric Multi-Detector Disagreement Reliability and Targeted Hard-Negative Suppression (`AMDR-HN`)** on `20 m` Sentinel-2 L1C imagery, ensuring every design choice is physically motivated, free of ad-hoc bloat, and grounded strictly in **training-split information**.

---

## 1. Core Physical Observation: Why Symmetric Consensus Fails Active-Fire Segmentation

On Sentinel-2 `20 m` bands $(R_{B12}, R_{B11}, R_{B8A})$, the three physical detectors shipped/defined in Fusioka (`2024`) occupy opposite ends of the precision–recall frontier (`results_5folds.ipynb` Cell 8):

| Physical Mask | Verified Precision | Verified Recall | Operational Failure Mode |
|---|---:|---:|---|
| **`KatoNakamura` (2017)** | **`97.03%`** | **`27.05%`** | Radiance `L12 > 0.3` + tight ratios isolate hot flaming cores cleanly, but miss **`73%`** of cooler smoldering/sub-pixel fire fronts |
| **`Murphy` (2016)** | `64.65%` | **`91.46%`** | High sensitivity to cooler fronts (`SWIR2/NIR >= 1.4`) + `3×3` dilation captures fire edges, but commits **`35.3%` FPs** on warm bare soil, roofs, and seamlines |
| **`Liu` (2021)** | `52.50%` | `87.35%` | `15×15` contextual `TAI` recovers fringes (`87.4%` R) but produces **`47.5%` FPs**, explicitly vulnerable to cloud/granule **seamlines** |
| **`Intersection (3/3)`** | High | Low | Amputates cool perimeters |
| **`Voting (>=2/3)`** | Medium | High | Retains `2/3` commission false alarms (`Murphy ∧ Liu` overlap on roofs/glint/seamlines, forcing manual cleaning in `Gao et al., 2025`) |

---

## 2. Stage 1 — Asymmetric Multi-Detector Disagreement Reliability (`AMDR`, Training Splits Only)

Given a training patch `(256 × 256)` with valid pixel mask $V_{\text{img}}(x) = \mathbb{I}[\min_{b}(DN_b(x)) > 0]$, TOA reflectance $R_b(x) = \max(DN_b(x)/10000.0, 0.0)$, binary detector outputs $M_{\text{Kato}}(x), M_{\text{Murphy}}(x), M_{\text{Liu}}(x) \in \{0, 1\}$, and pixel vote sum $V(x) = M_{\text{Kato}}(x) + M_{\text{Murphy}}(x) + M_{\text{Liu}}(x) \in \{0, 1, 2, 3\}$:

### 2.1 Planck SWIR Monotonicity Filter
For daytime `500–1200 K` wildfire combustion, thermal emission plus vegetation reflectance suppression produces monotonically rising reflectance from NIR (`0.865 µm`) to SWIR1 (`1.61 µm`) to SWIR2 (`2.19 µm`):
$$\Phi_{\text{fire}}(x) = \mathbb{I}\Big[\, R_{B12}(x) > R_{B11}(x) \;\land\; R_{B12}(x) > R_{B8A}(x) \;\land\; V_{\text{img}}(x) = 1 \,\Big]$$
Conversely, Sentinel-2 L1C odd/even sub-detector **parallax seamlines** misalign `B12` vs `B8A` edges over bright clouds without sustained SWIR emission (`frequently failing B12 > B11` or `B12 > B8A`).

### 2.2 Decomposition Into Disjoint Supervision Strata
Every valid training pixel $x$ ($V_{\text{img}}(x) = 1$) is assigned deterministically at dataset/batch preparation (`or` dynamically per epoch for $S_{\text{cand}}$) to one of **five mutually exclusive strata**:

1. **Stratum $C$ — High-Confidence Core Anchors (`target` $\tilde{y}=1.0$, weight $w=1.0$):**
   $$C(x) = \Big(\big(M_{\text{Kato}}(x) = 1 \;\lor\; V(x) = 3\big) \land \Phi_{\text{fire}}(x)\Big)$$
   *(In `1–3`-scene hybrid supervision mode, `mask1(x) = 1` pixels inside designated annotated scenes enter $C$ with $\tilde{y}=1.0, w=1.0$, and `mask1(x) = 0` valid pixels enter reliable negatives.)*

2. **Stratum $C_{\text{sec}}$ — Cool/Small-Fire Consensus Anchor Fallback:**
   In patches containing small or smoldering fires where `Kato = 0` across the entire patch (`C = ∅`), requiring `Kato` alone would collapse all detections into unanchored singletons! Therefore, whenever $C = \emptyset$ in a connected component of $\{x : V(x) \ge 2 \land \Phi_{\text{fire}}(x)\}$ whose area $\ge 2$ px (or high SWIR ratio $R_{B12}/(R_{B8A}+\epsilon) > \tau_{\text{swir}}$ calibrated on `train_clusters`), promote that component to **Secondary Consensus Anchor $C_{\text{sec}}$** with conservative soft target $\tilde{y} = 0.85$ and weight $w = 0.75$, supplying a valid geodesic seed $S_{\text{seed}} = C \cup C_{\text{sec}}$! *(Phase 1 EDA Gate verifies the exact threshold behavior across all `18` small scenes in `train_clusters` before freezing $\tau_{\text{swir}}$.)*

3. **Stratum $F_{\text{conn}}$ — Geodesically Connected Fire-Perimeter Fringes:**
   Compute multi-source BFS geodesic pixel distance $d_{\text{geo}}(x; S_{\text{seed}})$ restricted strictly inside the **valid physical candidate graph** $\{x' : V(x') \ge 1 \land \Phi_{\text{fire}}(x')\}$. Any candidate $x \notin S_{\text{seed}}$ with $d_{\text{geo}}(x; S_{\text{seed}}) \le r_{\max}$ (default $r_{\max} = 4$ px $= 80\text{ m}$; ablated over $r_{\max} \in \{1, 3, 5\}$) is classified as a connected fire fringe with distance- and agreement-calibrated continuous target and reliability weight:
   $$\tilde{y}(x) = \mathrm{clip}\!\Big(\big(0.65 + 0.15\,\mathbb{I}[V(x)=2]\big)\exp\big(-\lambda_d\,(d_{\text{geo}}(x)-1)\big),\; 0.55,\; 0.90\Big)$$
   $$w(x) = \mathrm{clip}\!\Big(\big(0.55 + 0.15\,\mathbb{I}[V(x)=2]\big)\exp\big(-\lambda_w\,(d_{\text{geo}}(x)-1)\big),\; 0.40,\; 0.80\Big)$$
   *(Default decay coefficients $\lambda_d = 0.08$, $\lambda_w = 0.12$; verified monotonic decreasing away from flaming cores.)*

4. **Stratum $S_{\text{iso}}$ — Disconnected Singletons ($V(x) \ge 1$ outside $S_{\text{seed}} \cup F_{\text{conn}}$):**
   Partition $S_{\text{iso}}$ cleanly by physical validity:
   - **Parallax / Physics Violators ($S_{\text{viol}}$):** $\neg\Phi_{\text{fire}}(x)$ (`B12 <= B11` or `B12 <= B8A`) → deterministically **reclassified as Hard Negative ($H_{\text{neg}}$)** with $\tilde{y}=0.0$.
   - **Plausible Disconnected Candidates ($S_{\text{cand}}$):** $\Phi_{\text{fire}}(x) = 1$ (e.g., isolated 1–2 px `Murphy` spots, either genuine tiny ignitions or bright warm soil). For epochs $e < E_{\text{warm}}$ (`8`), assign weight **$w(x) = 0.0$** (`ignore_mask`, preventing premature false-alarm memorization!). For $e \ge E_{\text{warm}}$, an **EMA teacher** ($\bar{\theta}_t = 0.99\,\bar{\theta}_{t-1} + 0.01\,\theta_t$) selectively labels only confident pixels:
     - $p_{\text{ema}}(x) \ge \tau_{\text{hi}} = 0.75 \implies \tilde{y}=1.0, \; w = 0.60$
     - $p_{\text{ema}}(x) \le \tau_{\text{lo}} = 0.25 \implies \tilde{y}=0.0, \; w = 0.60$
     - Ambiguous middle $(\tau_{\text{lo}}, \tau_{\text{hi}}) \implies w = 0.0$ (remains safely masked).
   *(Dedicated ablation `AMDR w/o EMA` holds $w(S_{\text{cand}}) = 0$ for all epochs to verify whether EMA arbitration adds real recall without raising seamline FPs.)*

5. **Reliable Negatives ($B_{\text{easy}} \cup H_{\text{neg}}$):** Every valid pixel with $V(x) = 0$ plus $S_{\text{viol}}$ has $\tilde{y}(x) = 0.0$.

---

## 3. Stage 2 — Targeted Hard-Negative Suppression (`HN`) & Loss Formulation

Within reliable negatives ($\tilde{y}(x) = 0$), isolate **three physically meaningful hard-negative sub-types ($H_{\text{neg}}$)** rather than generic `OHEM`:
1. **Near-Fire Halo Ring ($H_{\text{halo}}$):** Morphological dilation band of width `[2, 8]` pixels (`40–160 m`) outside $S_{\text{seed}} \cup F_{\text{conn}} \cup S_{\text{cand}}$ where $V(x) = 0$ (or specifically pixels flagged as `V=0` within `2–6` px of anchor boundaries), punishing thermal halo blooming.
2. **Spectral-Parallax Violators ($S_{\text{viol}}$):** Disconnected detections failing $R_{B12} > R_{B11} > R_{B8A}$, directly penalizing granule/cloud seamline edges in training scenes.
3. **Top-Quantile High-SWIR Background ($H_{\text{swir}}$):** Among background $V(x) = 0$ pixels outside $H_{\text{halo}}$, select pixels exceeding the **`95th` percentile of `train_clusters` non-fire $R_{B12}$** (or top-$5\%$ high-$R_{B12}$ valid background pixels per patch when $R_{B12} > \tau_{\text{bg},90}$), targeting bright roofs, barren soils, solar arrays, and sunlit cloud tops.

### 3.1 Mathematically Sound Confidence-Weighted Loss
Over all valid pixels $x \in \Omega_{\text{valid}}$ (`w(x) > 0` for soft-BCE/focal; `valid` excluding masked $w=0$ for Tversky), let $p_x = \sigma(z_x)$ computed in `float32`:

1. **Masked Confidence-Weighted Hard-Negative Focal Loss ($\mathcal{L}_{\text{AMDR-Focal}}$):**  
   $$\ell_{\text{pos}}(x) = -\tilde{y}(x)\,(1 - p_x)^{\gamma_+}\log(p_x + \epsilon), \qquad \ell_{\text{neg}}(x) = -(1 - \tilde{y}(x))\,p_x^{\gamma_x}\log(1 - p_x + \epsilon)$$
   where for positive/fringe strata ($w(x) > 0, \tilde{y}(x) > 0$), focal weight uses $\alpha_+ = 0.75, \gamma_+ = 2.0, \gamma_x = \gamma_- = 2.0$, and for negative pixels:
   $$\lambda(x) = \begin{cases} \lambda_{\text{HN}} \in [1.5, 3.0] \;\;(\text{default } 2.0), & x \in H_{\text{neg}} \\ 1.0, & x \in B_{\text{easy}} \end{cases}, \qquad \gamma_x = \begin{cases} \gamma_{\text{HN}} = 1.5 \le \gamma_-, & x \in H_{\text{neg}} \\ \gamma_- = 2.0, & x \in B_{\text{easy}} \end{cases}$$
   *(Notice the mathematical correction: because $p_x^{1.5} > p_x^{2.0}$ on $p_x \in (0, 1)$, setting $\gamma_{\text{HN}} \le \gamma_-$ alongside $\lambda_{\text{HN}} = 2.0$ strictly **amplifies** gradient pressure against hard-negative false alarms rather than accidentally suppressing hard-negative gradients via a larger $\gamma$!)*
   Normalize cleanly over active weights: $\mathcal{L}_{\text{Focal}} = \frac{\sum_{x \in \Omega_{\text{active}}} w_{\text{eff}}(x)\,\big[\alpha_+ \ell_{\text{pos}}(x) + (1-\alpha_+)\ell_{\text{neg}}(x)\big]}{\sum_{x \in \Omega_{\text{active}}} w_{\text{eff}}(x) + \epsilon}$.

2. **Masked Soft Reliability-Weighted Tversky Loss ($\mathcal{L}_{\text{Masked-Tversky}}$):**  
   On the same active pixel set $\Omega_{\text{active}} = \{x \in \Omega_{\text{valid}} : w(x) > 0\}$, compute weighted batch soft counts in `float32`:
   $$\text{TP}_w = \sum w(x)\,p_x\,\tilde{y}(x), \qquad \text{FP}_w = \sum \lambda_{\text{eff}}(x)\,p_x\,(1 - \tilde{y}(x)), \qquad \text{FN}_w = \sum w(x)\,(1 - p_x)\,\tilde{y}(x)$$
   $$\mathcal{L}_{\text{Tversky}} = 1 - \frac{\text{TP}_w + \epsilon}{\text{TP}_w + \alpha_T\,\text{FP}_w + \beta_T\,\text{FN}_w + \epsilon} \qquad (\alpha_T = 0.4, \; \beta_T = 0.6)$$
   $$\mathcal{L}_{\text{total}} = 0.5\,\mathcal{L}_{\text{Focal}} + 0.5\,\mathcal{L}_{\text{Tversky}}$$

---

## 4. Calibration & Uncertainty Methodology (`Inner-Val Temperature Scaling + AURC`)

Because each outer cluster-disjoint fold reserves `~4` non-test tiles (`~18` scenes total outside test, leaving too few independent scenes for valid Split Conformal finite-sample coverage guarantees at $\alpha = 0.05/0.10$), we adopt **mathematically defensible calibration**:
- Optimize single scalar **Temperature $T^* > 0$** (`z_cal = z / T*`) minimizing Negative Log-Likelihood on the cluster-disjoint **`inner_val_clusters`** (`Guo et al., 2017`).
- Tune optimal binary decision threshold **`τ*`** on **`inner_val_clusters`** (never touching the outer test fold).
- Evaluate probability quality on unseen test folds via **Expected Calibration Error (`ECE`)**, **Brier Score**, and **Selective Prediction Risk-Coverage Curve (`AURC`)** (`showing false-alarm risk reduction when abstaining on the most uncertain p_cal pixels near τ*`).
