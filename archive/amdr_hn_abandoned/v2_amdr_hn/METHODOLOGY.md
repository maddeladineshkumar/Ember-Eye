# Methodology Specification — AMDR-HN v2

> **Version Change Notice:** This specification replaces the v1 design (`~30` heuristic scalars, strict un-exempted `B12>B11` physics gate, mandatory BFS dilation, mandatory EMA flipping, and aggressive `H_halo` negative penalty) with a clean, falsifiable **3-Stratum Saturation-Safe Positive–Unlabeled & Physics-Trapped Hard-Negative (`AMDR-HN v2`)** formulation with **4 tunable core hyperparameters**.

---

## 1. Pre-Scaling Radiometric Hygiene (`Strict Invariant`)
Before dividing raw `uint16` Sentinel-2 L1C digital numbers (`dn`) by `10000.0`, compute strictly in `uint16`:
$$\text{valid\_mask}(x) = \bigwedge_{b \in \mathcal{B}} (\text{dn}_b(x) \ne 0), \qquad \text{sat}_{\text{SWIR}}(x) = (\text{dn}_{\text{B11}}(x) = 65535) \lor (\text{dn}_{\text{B12}}(x) = 65535)$$
Scale reflectance as $R_b(x) = \text{float32}(\text{dn}_b(x)) / 10000.0$ **with NO `[0, 1]` upper clipping**, preserving high-radiance fire peaks (`R_B12 > 1.0`, up to `6.5535`). Exclude `~valid_mask(x)` from every loss term and evaluation metric (`fixes tl_l8_s2` `==65535` post-scaling bug and `metrics.py` `NO_DATA` bug).

*(For `Track B` external CalFire `S2-25Fires` `uint8` stretched L2A chips `[0..255]`, mark high-end SWIR saturation natively as `uint8_B11 == 255 | uint8_B12 == 255` and `valid_mask` via non-255 ignore labels per chip metadata.)*

---

## 2. Corrected Radiative Physics Condition ($\Phi_{\text{fire}}^{\text{sat}}$)
To prevent dual-saturated megafire cores (`B11` and `B12` both saturating near/above `1.0`, causing $R_{\text{B12}} \le R_{\text{B11}}$) from being falsely classified as physics violations:
$$\Phi_{\text{fire}}^{\text{sat}}(x) = \Phi_{\text{sat}}(x) \;\lor\; \Phi_{\text{monotone}}(x)$$
where:
$$\Phi_{\text{sat}}(x) = \Big[\text{sat}_{\text{SWIR}}(x) \lor \big(R_{\text{B12}}(x) \ge 1.0 \land R_{\text{B11}}(x) \ge 1.0\big)\Big] \land \big(R_{\text{B12}}(x) > R_{\text{B8A}}(x)\big)$$
$$\Phi_{\text{monotone}}(x) = \big(R_{\text{B12}}(x) > R_{\text{B11}}(x)\big) \land \big(R_{\text{B12}}(x) > R_{\text{B8A}}(x)\big) \land \left(\frac{R_{\text{B12}}(x)}{\max(R_{\text{B8A}}(x), \epsilon)} \ge \rho_{\text{nir}}\right)$$
with $\epsilon = 10^{-4}$ and baseline NIR contrast floor $\rho_{\text{nir}} = 1.4$ (matching `Murphy 2016` minimum contrast; Phase 1 EDA verifies empirical `mask1` core percentiles before locking).

---

## 3. Clean 3-Stratum Asymmetric Partitioning (`Training Only`)
Let $K(x), L(x), M(x) \in \{0, 1\}$ be binary detections from **Kato–Nakamura**, **Liu**, and **Murphy** (verified from `tl_l8_s2/src/active_fire/general.py`), $V(x) = K(x) + L(x) + M(x)$, and $D_{\text{any}}(x) = \mathbb{I}[V(x) \ge 1]$. Partition all pixels $x \in \Omega_{\text{valid}}$ into **three disjoint training strata** *(never used at test time!)*:

### Stratum 1 — Confirmed Positive Fire Anchors ($\mathcal{P}$)
$$\mathcal{P} = \Big\{ x \in \Omega_{\text{valid}} \;:\; \big(K(x) = 1\big) \;\lor\; \big(V(x) = 3 \land \Phi_{\text{fire}}^{\text{sat}}(x)\big) \Big\}$$
- **Weight:** $w(x) = 1.0$, target $y(x) = 1$.
- **Ablated Optional Expansions (Kept ONLY if `+F1 >= 0.3%` without raising zero-fire FP):**
  - `Opt-1 (C_sec_ratio)`: Add `M(x)=1 ∧ L(x)=1` ONLY when `(R_B12 >= 0.25) ∧ (R_B12 / max(R_B8A, ε) >= 2.5)` (`w = 0.75`) to prevent correlated glint/roof FPs.
  - `Opt-2 (F_geo_rad)`: Single-parameter radiance-weighted geodesic growth from $\mathcal{P}$ inside $D_{\text{any}}$ using edge cost $c(u, v) = \frac{1}{\max(R_{\text{B12}}(v), \epsilon)}$ and cutoff $d_{\text{geo}} \le \tau_{\text{geo}}$ (`w = 0.60`), replacing v1's redundant binary BFS.

### Stratum 2 — Ambiguous / Positive–Unlabeled Transition Zone ($\mathcal{U}$)
$$\mathcal{U} = \Big\{ x \in \Omega_{\text{valid}} \setminus \mathcal{P} \;:\; \big(D_{\text{any}}(x) \land \Phi_{\text{fire}}^{\text{sat}}(x)\big) \;\lor\; x \in \text{Dilate}_{3\times 3}(\mathcal{P}) \Big\}$$
- **Scientific Justification:** Captures (a) single-detector low-confidence detections (`Murphy`-only / `Liu`-only satisfying valid spectral ordering) and (b) the immediate `1 px` (`20 m`) thermal boundary halo around $\mathcal{P}$ (`Mitra 2026` glow margin).
- **Clean Default Handling (`w(x) = 0` PU Masking):** Excluded from naive BCE negative penalty so genuine small/cool fires missed by `Kato` are NOT forced toward `0`.
- **Two Formal Treatment Variants Tested Directly:**
  - **`AMDR-HN v2 (Masked Focal+HN)`:** Ignore $\mathcal{U}$ (`w(x) = 0`) cleanly in supervision; let spatial inductive bias + verified clean negatives separate real fires from clutter.
  - **`AMDR-PU` (`nnPU + HN`):** Apply non-negative Positive–Unlabeled risk estimator (`Kiryo et al., 2017`) over $\mathcal{P} \cup \mathcal{U}$ with inner-val estimated prior $\hat{\pi}_p$ while applying full negative weighting on $\mathcal{N}_{\text{easy}} \cup \mathcal{N}_{\text{HN}}$.
  - *(`Opt-3 EMA Mean Teacher` is demoted to an explicit ablation arm with `15`-epoch warmup and `τ >= 0.85`, evaluated against clean `AMDR-HN v2` & `AMDR-PU` to guard against `Ulman 2023` confirmation bias.)*

### Stratum 3 — Physics-Validated Hard Negatives ($\mathcal{N}_{\text{HN}}$) vs Standard Background ($\mathcal{N}_{\text{easy}}$)
Partition all remaining pixels $\Omega_{\text{valid}} \setminus (\mathcal{P} \cup \mathcal{U})$ cleanly:
1. **Non-Saturated Rule Contradictions ($\mathcal{S}_{\text{viol}}^{\text{clean}}$):**
   $$\mathcal{S}_{\text{viol}}^{\text{clean}} = \big\{ x \in \Omega_{\text{valid}} \setminus (\mathcal{P} \cup \mathcal{U}) \;:\; D_{\text{any}}(x) = 1 \;\land\; \neg \Phi_{\text{fire}}^{\text{sat}}(x) \;\land\; \neg \text{sat}_{\text{SWIR}}(x) \big\}$$
   Captures rule false alarms (parallax fringes, cool clouds, edge noise) **without ever corrupting saturated fire cores**.
2. **Unsupervised High-SWIR Glint / Roof / Soil Traps ($\mathcal{H}_{\text{swir}}$):**
   $$\mathcal{H}_{\text{swir}} = \Big\{ x \in \Omega_{\text{valid}} \setminus \text{Dilate}_{9\times 9}(\mathcal{P} \cup D_{\text{any}}) \;:\; R_{\text{B12}}(x) \ge 0.25 \;\land\; \frac{R_{\text{B12}}(x)}{\max(R_{\text{B8A}}(x), \epsilon)} < 2.0 \Big\}$$
   Matches the specular glint/bright roof regime empirically verified in `Mitra (2026 CalFire)` (`B12/B8A = 0.76–1.33`) and `Gao (2025 DAFDM)` while the `9×9` (`±4 px = 80 m`) exclusion radius ensures no near-fire pixel falls into $\mathcal{H}_{\text{swir}}$.
3. **Combined Hard Negatives:** $\mathcal{N}_{\text{HN}} = \mathcal{S}_{\text{viol}}^{\text{clean}} \cup \mathcal{H}_{\text{swir}}$ (`y = 0`), while $\mathcal{N}_{\text{easy}} = \Omega_{\text{valid}} \setminus (\mathcal{P} \cup \mathcal{U} \cup \mathcal{N}_{\text{HN}})$ (`y = 0`).
*(Note: v1 `H_halo` is removed from default $\mathcal{N}_{\text{HN}}$ and tested strictly as negative ablation `Opt-4`.)*

---

## 4. Clean 4-Parameter Objective Function (`AMDR-HN v2`)
Let $p(x) = \sigma(z(x)) \in (0, 1)$ be predicted fire probability, clipped numerically to $[\delta, 1-\delta]$ (`δ = 1e-6`). Over $\Omega_{\text{valid}}$:
$$\mathcal{L}_{\text{AMDR-HN-v2}} = \frac{1}{|\mathcal{P}| + \epsilon} \sum_{x \in \mathcal{P}} \big[-\alpha_+ \, (1 - p(x))^{\gamma_+} \log p(x)\big] + \frac{1}{|\mathcal{N}_{\text{easy}} \cup \mathcal{N}_{\text{HN}}| + \epsilon} \left[ \sum_{x \in \mathcal{N}_{\text{easy}}} -(1-\alpha_+) p(x)^{\gamma_-} \log(1 - p(x)) + \sum_{x \in \mathcal{N}_{\text{HN}}} -\lambda_{\text{HN}} (1-\alpha_+) p(x)^{\gamma_{\text{HN}}} \log(1 - p(x)) \right] + \beta_{\text{dice}} \, \mathcal{L}_{\text{Dice}}(\mathcal{P}, \mathcal{N}_{\text{easy}} \cup \mathcal{N}_{\text{HN}})$$
with **only `4` tuned hyperparameters**:
- $\alpha_+ = 0.75$ (class-balance positive alpha; $\gamma_+ = 2.0$, $\gamma_- = 2.0$ fixed from Focal Loss `Lin 2020`),
- $\lambda_{\text{HN}} \in \{1.5, 2.0\}$ (hard-negative multiplier),
- $\gamma_{\text{HN}} = 1.5 \le \gamma_-$ (relaxes easy-negative suppression on hard traps),
- $\beta_{\text{dice}} \in \{0.0, 0.5\}$ (clean masked Dice over confident set $\mathcal{P} \cup \mathcal{N}$, dropping v1's soft-$\tilde{y}$ Tversky `FP_w` distortion). All parameters are selected strictly inside inner CV folds (`Train \ Val`), never tuned on test folds.

---

## 5. Inference & Post-Hoc Calibration
- **Zero-Oracle Inference:** At test time (`Fusioka Test`, `Seamline OOD`, `CalFire 233`), only raw Sentinel-2 bands (`3`-band `(B12, B11, B8A)` or `6`-band `[B5, B6, B7, B8A, B11, B12]`) enter the network. `Kato`, `Liu`, `Murphy`, $\mathcal{U}$, and $\mathcal{N}_{\text{HN}}$ are **never** computed at test time.
- **Inner-Val Temperature Scaling (`T`):** Fit single scalar $T > 0$ on inner validation logits (`L-BFGS` minimizing masked NLL) to compute calibrated $p_{\text{cal}}(x) = \sigma(z(x) / T)$, reporting `ECE`, `NLL`, and **Selective Risk–Coverage (`AURC`)**. Optimal F1 threshold $\tau^*$ is tuned strictly on inner validation folds (not fixed blindly or leaked from test).
