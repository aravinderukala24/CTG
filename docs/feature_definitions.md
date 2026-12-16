# Phase 3B Protocol: Feature Definitions & Mathematical Formulas

> **Educational Research Prototype:** These feature definitions are used strictly for transparent signal analysis and academic research. They are not diagnostic criteria and must never be used for clinical decisions.

This protocol defines every feature implemented in `src/features.py`. All thresholds are centralized and configurable in `src/config.py`.

---

## 0. Configurable Analysis Window & Recording Coverage

- **Analysis Window (`ANALYSIS_WINDOW_MINUTES`):** Default **`60.0` minutes** (configurable; set `None` for the full recording), measured **backward from the end of the signal**:
  $$t \in \left[\max\left(0,\; t_{\max} - 60 \cdot W\right),\; t_{\max}\right]$$
  If the recording is shorter than `60` minutes, the entire recording is analyzed.
- **Valid Duration (`valid_minutes`, unit: `minutes`):**
  $$\text{valid\_minutes} = \frac{\sum_{t \in W_{\text{analysis}}} \mathbb{I}\left(\text{FHR}_{\text{clean}}(t) \text{ is finite}\right)}{60 \cdot f_s}$$
  where $f_s$ is the sampling rate (`4.0 Hz` in CTU-UHB).
- **Header Timing Context (`Sig2Birth`, unit: `minutes`):**
  Preserved directly from the WFDB `.hea` `#Sig2Birth` field (time from end of signal to birth; `NaN` if absent).

---

## 1. Baseline FHR (`baseline_fhr_bpm`)

- **Units:** Beats per minute (`bpm`).
- **Window Length:** Full analysis window (default last `60` minutes) for the scalar baseline, plus a `10.0`-minute (`BASELINE_SMOOTH_WINDOW_MIN`; `15.0` minutes documented as a sensitivity option only) rolling median track for local baseline during event detection.
- **Two-Pass Method & Exclusion of Accelerations/Decelerations:**
  Adapted from Mantel et al. (1990) and FIGO (2015):
  1. Collect finite samples $S_0 = \{t : \text{FHR}_{\text{clean}}(t) \text{ is finite}\}$.
  2. Initialize $B_0 = \text{median}(\text{FHR}_{\text{clean}}[S_0])$.
  3. Repeat for $k = 1, \dots, K$ (`BASELINE_TRIM_ITERATIONS = 3`):
     - Exclude excursions (accelerations/decelerations) beyond $\pm \Delta_{\text{trim}}$ (`BASELINE_TRIM_BAND_BPM = 15.0 bpm`):
       $$S_k = \left\{ t \in S_0 : \left|\text{FHR}_{\text{clean}}(t) - B_{k-1}\right| \le \Delta_{\text{trim}} \right\}$$
     - Update $B_k = \text{mean}(\text{FHR}_{\text{clean}}[S_k])$ (falling back to $B_{k-1}$ if $S_k$ is empty).
  4. **Pass 1 Local Baseline & Preliminary Events:** Compute a centered `10`-minute rolling median over $S_K$, then run preliminary event detection.
  5. **Pass 2 Event-Masked Baseline (`baseline_fhr_bpm` & `baseline_series` + `baseline_flag`):** Mask all preliminary accelerations/decelerations plus a configurable margin (`BASELINE_EVENT_MASK_MARGIN_SEC = 10.0 s` on both sides).
     - If more than `BASELINE_MAX_MASKED_FRACTION` (`0.50` = `50%`) of valid samples are masked, keep Pass 1's baseline and events, log a warning, and set `baseline_flag = "heavily_masked"`.
     - Otherwise, anchor the Pass 2 $\pm 15\text{ bpm}$ iterative trim to **Pass 1's baseline** (instead of `median(unmasked)`), recompute the scalar baseline and centered `10`-minute rolling median over unmasked stable samples (falling back to the last valid / global baseline and logging if a `10`-min window has `< BASELINE_WINDOW_MIN_VALID_FRAC = 10%` valid samples).
     - If `|baseline_2 - baseline_1| > BASELINE_MAX_PASS_SHIFT_BPM` (`15.0 bpm`), keep Pass 1's baseline and events, log a warning, and set `baseline_flag = "pass2_shift_limited"`.
     - Otherwise, re-detect events against the Pass 2 local baseline and set `baseline_flag = "ok"`.

---

## 2. Variability Decomposition (3 Separate Measures)

Three separate variability measures are computed on valid segments outside detected accelerations and decelerations (`VARIABILITY_EXCLUDE_EVENTS = True`, configurable).

### Partially Invalid Window Rule (Applies to STV, LTV, and Window Variability)
- **Parameter:** `MIN_VALID_WINDOW_FRACTION = 0.80` (`80%`, configurable).
- A window is **included** only if at least `80%` of its samples are finite (non-poor-quality) **and** outside excluded events (when event exclusion is enabled). Windows with $< 80\%$ valid non-event samples are skipped rather than dropped at a single sample or extrapolated.

### 2A. Short-Term Variability (`stv_ms`)
- **Units:** Milliseconds (`ms`).
- **Window Length:** Non-overlapping **60-second (1-minute)** windows partitioned into **16 epochs of 3.75 seconds** ($15$ samples/epoch at $4\text{ Hz}$).
- **Formula (Dawes–Redman epoch method):**
  1. Convert valid FHR (`bpm`) to pulse interval (`ms`):
     $$T(t) = \frac{60\,000}{\text{FHR}_{\text{clean}}(t)}$$
  2. For each 60-second window $m$ meeting `MIN_VALID_WINDOW_FRACTION` ($\ge 80\%$ valid non-event samples):
     - Compute the mean pulse interval $\bar{T}_{m,e}$ for each 3.75-s epoch $e \in \{1,\dots,16\}$ that contains at least one valid non-event sample (`NaN` otherwise).
     - Compute absolute differences $\left|\bar{T}_{m,e+1} - \bar{T}_{m,e}\right|$ over valid adjacent epoch pairs; require at least `80%` (`12` of `15`) valid adjacent pairs in the minute, and average them to obtain $\text{STV}_m$.
  3. Recording `stv_ms` = mean of $\text{STV}_m$ across valid 1-minute windows.

### 2B. FIGO / SisPorto 1-Minute Long-Term Variability Bandwidth (`ltv_figo_1min_bpm`)
- **Units:** Beats per minute (`bpm`).
- **Distinction from Dawes–Redman LTV:** This feature implements the **FIGO (2015) / SisPorto (2000) 1-minute peak-to-peak bandwidth in `bpm`**, which differs from the **Dawes–Redman LTV** computed as pulse-interval epoch range in **milliseconds (`ms`)**.
- **Window Length:** Non-overlapping **60-second (1-minute)** windows (`LTV_WINDOW_SEC = 60.0`).
- **Formula:**
  1. For each 60-second window $m$ where at least `MIN_VALID_WINDOW_FRACTION` (`80%`) of samples are valid and outside excluded events:
     $$\text{LTV}_m = \max_{t \in W_m^{\text{valid}}} \text{FHR}_{\text{clean}}(t) - \min_{t \in W_m^{\text{valid}}} \text{FHR}_{\text{clean}}(t)$$
  2. Recording `ltv_figo_1min_bpm` = mean of $\text{LTV}_m$ across included 1-minute windows.

### 2C. Window-Based Variability (`window_var_mean_bpm`, `window_var_std_bpm`)
- **Units:** Beats per minute (`bpm`).
- **Window Length:** Sliding **30-second** windows (`VAR_SLIDING_WINDOW_SEC = 30.0`) with **15-second** step (`VAR_SLIDING_STEP_SEC = 15.0`).
- **Formula:**
  1. For each 30-second sliding window $w_k$ meeting `MIN_VALID_WINDOW_FRACTION` ($\ge 80\%$ valid non-event samples), compute the sample standard deviation over valid samples in $w_k$:
     $$\sigma_k = \sqrt{\frac{1}{|w_k^{\text{valid}}|} \sum_{t \in w_k^{\text{valid}}} \left(\text{FHR}_{\text{clean}}(t) - \mu_k\right)^2}$$
  2. Summarize across valid windows:
     - `window_var_mean_bpm` = $\text{mean}(\sigma_k)$
     - `window_var_std_bpm` = $\text{std}(\sigma_k)$

---

## 3. Accelerations (`n_accelerations`, `accel_per_hour`)

- **Units:** `n_accelerations` (`count`), `accel_per_hour` (`events/hour`, computed as `n_accelerations / (valid_minutes / 60.0)`).
- **Criteria (FIGO 2015, term fetus):**
  - Excursion **above** $B_{\text{local}}(t)$ exceeding `EVENT_ENTRY_THRESHOLD_BPM = 5.0 bpm` to mark start/end boundaries, with peak excursion $\ge$ `ACCEL_MIN_AMPLITUDE_BPM = 15.0 bpm`.
  - Duration `ACCEL_MIN_DURATION_SEC = 15.0 s` $\le d <$ `ACCEL_MAX_DURATION_SEC = 600.0 s` (10 minutes).
  - Events break at `NaN` poor-quality gaps so missing signal is never bridged into an event.
- **Event Safeguards (Split-Dip Merging & Artifact Filtering):**
  - **Split-event merging:** Same-type excursions separated by $\le$ `EVENT_MERGE_GAP_SEC = 5.0 s` (`10.0 s` documented sensitivity option) are merged into one event **only if** there is no poor-quality `NaN` gap between them **and** FHR does not cross to the opposite side of `local_baseline` by more than `EVENT_MERGE_CROSS_TOLERANCE_BPM = 0.0 bpm` (`2.0–3.0 bpm` documented as a sensitivity option).
  - **Overlap guarantee:** After merging, no acceleration may overlap a deceleration; if any overlap still occurs, keep the event with the larger `amplitude_bpm` and log it.
  - **Interpolation filter:** Candidate events with `interpolated_fraction >= EVENT_MAX_INTERPOLATED_FRACTION (0.50)` are rejected as straight-line interpolation artifacts.
  - **Poor-quality gap trapping vs. one-sided adjacency:** Candidate events bounded on **both** sides within `EVENT_POOR_GAP_BUFFER_SEC = 2.0 s` by poor-quality gaps are excluded; events touching a poor-quality gap on **only one** side are kept and flagged with `touches_poor_quality_gap = True`.

---

## 4. Decelerations — Detection Only (`n_decelerations`, `decel_per_hour` + Events Table)

> **Phase 3B Scope:** Detection only (`start_sec`, `end_sec`, `nadir_or_peak_sec`, `amplitude_bpm`, `duration_sec`, `interpolated_fraction`, `touches_poor_quality_gap`). No early/late/variable classification yet (Phase 3C).

- **Units:** `n_decelerations` (`count`), `decel_per_hour` (`events/hour`, computed as `n_decelerations / (valid_minutes / 60.0)`).
- **Configurable Depth Threshold:**
  - **Default:** `DECEL_MIN_DEPTH_BPM = 15.0 bpm` (standard FIGO / ACOG / NICHD threshold).
  - **Sensitivity option:** `DECEL_SENSITIVITY_DEPTH_BPM = 10.0 bpm` (pass `decel_min_depth_bpm=10.0`).
  - **Clinical/Signal Caveat:** Using a strict `15 bpm` depth threshold can **miss shallow late decelerations** (drops of `10–15 bpm`, particularly when baseline variability is reduced or absent; noted in physiological CTG / FIGO 2015 teaching).
- **Guideline Criteria Summary (Depth & Duration):**
  - **FIGO (2015):** Depth $> 15\text{ bpm}$ below baseline, lasting $> 15\text{ s}$ (prolonged deceleration if $> 3\text{ min}$, acute hypoxia concern if $> 5\text{ min}$; note on shallow `10–15 bpm` late decelerations in low-variability traces).
  - **NICHD / ACOG (2008/2009):** Depth $\ge 15\text{ bpm}$ below baseline, lasting $\ge 15\text{ s}$ and $< 2\text{ min}$ (prolonged deceleration if $\ge 2\text{ min}$ and $< 10\text{ min}$; baseline change if $\ge 10\text{ min}$).
  - **NICE (NG229 / CG190):** *Not directly verified from full-text primary source in this session* — commonly aligns on transient drops below baseline relative to contractions, with prolonged decelerations defined around $\ge 3\text{ min}$.

---

## 5. Poor-Quality Signal (`poor_quality_pct`, `interpolated_pct`)

- **Units:** Percentage (`%`).
- **Formula:** Computed over the configured analysis window using Phase 3A's `is_poor_quality` and `is_interpolated` flags.

---

## 6. Reference & Verification Table

| Reference | Specific Claim Supported in Protocol | Source Verification Status |
|---|---|---|
| **Ayres-de-Campos, D., Spong, C. Y., Chandraharan, E. (2015).** *FIGO consensus guidelines on intrapartum fetal monitoring: Cardiotocography.* Int J Gynaecol Obstet, 131(1), 13–24. | 15 bpm / 15 s rule for accelerations & decelerations; 10-min limit separating baseline change; 1-minute variability bandwidth in `bpm`; shallow (`10–15 bpm`) late decelerations in reduced-variability traces. | Verified via secondary guideline summaries & physiological-ctg.com excerpts; **full primary PDF not directly read in this session** (prolonged cutoff `>3 min` vs `>=2 min` should be cross-checked if exact FIGO prolonged boundary is needed). |
| **Macones, G. A., Hankins, G. D., Spong, C. Y., et al. (2008) / ACOG Practice Bulletin No. 106 (2009).** *NICHD / ACOG Electronic Fetal Monitoring definitions.* Obstet Gynecol. | `>= 15 bpm` amplitude and `>= 15 s` to `< 2 min` duration for standard decelerations (`>= 2 min` and `< 10 min` for prolonged). | Verified via NICHD/ACOG summary references (`nih.gov`, `wustl.edu`); **full primary PDF not directly read in this session**. |
| **Dawes, G. S., Moulden, M., & Redman, C. W. G. (1991) / Pardey et al. (2002).** *System 8000 / Dawes-Redman computerized FHR analysis.* | Pulse interval conversion `60000 / FHR` (ms); 60-second window partitioned into 16 epochs of `3.75 s`; STV as mean absolute difference between adjacent epoch averages (`ms`); differs from FIGO `bpm` LTV. | Verified via computerized CTG literature summaries (`nih.gov`, `uni-muenchen.de`); **full primary 1991 paper not directly read in this session**. |
| **Mantel, R., van Geijn, H. P., et al. (1990).** *Computer analysis of antepartum FHR: 1. Baseline determination.* Int J Bio-Med Comput, 25(4), 261–272. | Iterative trimming around an initial FHR anchor to exclude accelerations/decelerations when estimating baseline FHR. | Verified concept & citation via PubMed/review summaries (`nih.gov`); **exact implementation details/step constants in the original 1990 paper not directly read in this session** (our `±15 bpm`, `3` iterations are an explicit transparent adaptation). |
| **Ayres-de-Campos, D., Bernardes, J., et al. (2000).** *SisPorto 2.0: a program for automated analysis of cardiotocograms.* J Matern Fetal Med. | Computerized 1-minute variability bandwidth aligned with FIGO criteria in `bpm`. | Verified via PubMed/abstract summaries (`nih.gov`); **full primary paper not directly read in this session**. |
| **Signorini, M. G., Magenes, G., Cerutti, S., & Arduini, D. (2003).** *Linear and nonlinear parameters for the analysis of FHR signal.* IEEE Trans Biomed Eng, 50(3), 365–374. | Short sliding-window time-domain dispersion (standard deviation across sub-minute windows) for quantifying FHR variability. | **Could not verify exact window length or parameter constants from the primary IEEE paper in this session**; `30 s` window / `15 s` step is our explicit configurable prototype choice. |
| **Chudáček, V., et al. (2014).** *Open access intrapartum CTG database.* BMC Pregnancy and Childbirth, 14, 16 & PhysioNet `ctu-uhb-ctgdb/1.0.0`. | 4 Hz sampling rate, `FHR` (`bpm`) and `UC` (`nd`) channels, `.hea` clinical fields (`pH`, `Sig2Birth`, etc.), zero-value dropout behavior. | **Directly verified** from PhysioNet `1001.hea` and downloaded dataset files in `data/raw/`. |
