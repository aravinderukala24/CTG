# CTG Through AI

> **Disclaimer:** This is an **educational research prototype**. It must never be used for clinical diagnosis, prognosis, or medical treatment decisions.

An interactive, transparent Cardiotocography (CTG) research prototype exploring:
1. **Explainable AI (SHAP):** Feature attributions for model predictions.
2. **Deceleration Classification:** Rule-based labeling (Early, Late, Variable) relative to uterine contractions.
3. **Variability Decomposition:** Separate Short-Term (STV), Long-Term (LTV), and Window-based variability metrics.

---

## Phase 1: Animated Landing Page (Completed)

Built the responsive medical-tech landing page (`frontend/landing/`) using semantic HTML, CSS (dark teal & white palette), and JavaScript with **GSAP + ScrollTrigger**:

- **Hero:** Title, tagline, continuous animated ECG-style heartbeat trace with moving pulse marker, and "Scroll to explore" cue.
- **What is CTG:** Dual synchronized FHR and Uterine Contraction (TOCO) SVG traces that draw themselves on scroll.
- **The Problem:** Explains subjective interpretation and illustrates a black-box AI module outputting `?`.
- **Three Solution Cards:** Explainable AI (SHAP), Deceleration Classification, and Variability Breakdown.
- **How It Works:** Five-stage pipeline (`Data -> Cleaning -> Features -> Model -> Explanation`) lighting up sequentially on scroll.
- **App Preview:** Mock research dashboard sliding in on scroll.
- **Limitations & Disclaimer:** Prominent non-clinical research prototype notice.
- **Call to Action:** "Sign in / Get started" trigger (currently previews Phase 2 sign-in).

### How to Run Phase 1 Locally

From the project root (`CTG/`), start a simple static server using Python:

```bash
python -m http.server 8000 --directory frontend/landing
```

Then open `http://localhost:8000` in your browser.

---

## Phase 2: Sign-in & Guest Flow (Completed)

Built the responsive demo sign-in page (`frontend/login/`), placeholder app page (`frontend/app/`), and root redirect (`frontend/index.html`) matching the dark teal and white theme:

- **Root Redirect (`/`):** `frontend/index.html` automatically redirects to `/landing/`.
- **Demo Sign-in (`/login/`):**
  - Email + password form with format/empty validation and clear error messages.
  - Browser-only demo account (`demo@ctg.edu` / `demo1234`, shown as a hint) plus `"Continue as guest"` button.
  - Visible notice: *"Demo login only. Do not use a real password."* and educational prototype disclaimer.
- **Landing Page Integration:** Connected all `"Sign in / Get started"` buttons on `/landing/` directly to `/login/` and removed the Phase 1 preview modal.
- **App Placeholder (`/app/`):** Checks `sessionStorage` (`ctg_session_mode` = `demo` or `guest`), redirects to `/login/` if missing, displays the active mode, `"Dashboard coming in Phase 5"` notice, disclaimer, and `"Sign out"` button returning to `/landing/`.

> **Security Note:** This Phase 2 login runs entirely in the browser for prototyping and is **NOT secure** (credentials are checked client-side and session state is stored in `sessionStorage`). It will be replaced by a proper FastAPI authentication flow in **Phase 4**.

### How to Run Phase 2 Locally

Serve the entire `frontend` directory as the web root:

```bash
python -m http.server 8000 --directory frontend
```

Then open `http://localhost:8000` (redirects to `http://localhost:8000/landing/`):
- Landing page: `http://localhost:8000/landing/`
- Sign-in page: `http://localhost:8000/login/`
- App placeholder: `http://localhost:8000/app/`

---

## Python Environment Setup

Create and activate a virtual environment, then install dependencies from `requirements.txt`:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## Phase 3A: Data Loading, Inspection & Preprocessing (Completed)

Built the Python data ingestion and preprocessing foundation (`src/`), exploration notebook (`notebooks/01_explore.ipynb`), and unit tests (`tests/test_preprocessing.py`):

- **Dataset (`CTU-UHB Intrapartum Cardiotocography Database`, PhysioNet `ctu-uhb-ctgdb/1.0.0`):**
  - **Channels:** `FHR` (bpm) and `UC` (`nd` — non-dimensional relative uterine contraction units).
  - **Sampling Rate:** `4.0` Hz (up to 90 minutes before delivery).
  - **Documented `.hea` Outcome & Clinical Fields:** `#pH`, `#BDecf`, `#pCO2`, `#BE`, `#Apgar1`, `#Apgar5`, fetus/neonate descriptors (`Gest. weeks`, `Weight(g)`, `Sex`), maternal risk factors, delivery descriptors, and `#dbID`. Note: neonatology outcome fields (`NICU days`, `Seizures`, `HIE`, `Intubation`, `Main diag.`, `Other diag.`) are marked `!NotReadyYet!` in the official headers, and no per-event deceleration labels exist in `.hea` files.
- **Modules:**
  - `src/config.py`: Centralized paths and documented thresholds (`FHR_MIN_BPM = 50.0`, `FHR_MAX_BPM = 210.0`, `MAX_SHORT_GAP_SECONDS = 15.0`, `POOR_QUALITY_RECORDING_THRESHOLD_PCT = 20.0`).
  - `src/download_data.py`: Downloads a configurable subset (default 20 records) into `data/raw/`.
  - `src/data_loader.py`: `load_recording()` returns `(df, metadata)` with `time_sec`, `fhr`, `uc`; `load_outcome_table()` parses `.hea` clinical fields.
  - `src/preprocessing.py`: Marks invalid FHR values (`<= 0`, `< 50`, `> 210`, `NaN`), linearly interpolates only bounded short gaps (`<= 15 s`), flags long/edge gaps as `is_poor_quality`, and computes recording quality percentages.
- **Inspection & Tests:**
  - `notebooks/01_explore.ipynb` inspects outcomes, summarizes signal quality, and plots 3 recordings before and after preprocessing.
  - `tests/test_preprocessing.py` tests invalid value detection, short-gap interpolation, long-gap flagging, edge gaps, and sampling-rate validation.
  - `.gitignore` excludes `data/raw/*`, `data/processed/*`, `data/real_test/*`, `.dat`, and `.hea` files so raw/patient data is never committed.

### How to Run Phase 3A

```powershell
# 1. Download a 20-recording subset into data/raw/
.venv\Scripts\python -m src.download_data --limit 20

# 2. Run preprocessing unit tests
.venv\Scripts\pytest -v

# 3. Open the exploration notebook to inspect 3 recordings before/after
.venv\Scripts\jupyter notebook notebooks/01_explore.ipynb
```

---

## Phase 3B: Interpretable Feature Extraction (Completed)

Implemented the approved feature extraction protocol (`docs/feature_definitions.md`) in `src/features.py` with all thresholds configurable in `src/config.py`:

- **Configurable Analysis Window:** Default `ANALYSIS_WINDOW_MINUTES = 60.0` (last 60 minutes from signal end), plus `valid_minutes` and `Sig2Birth` from `.hea` headers.
- **Baseline FHR (`baseline_fhr_bpm`, `baseline_flag`):** Two-pass iterative trimmed baseline (`±15 bpm`, 3 passes) with a `10.0`-minute rolling median track (`15.0 min` sensitivity option). Pass 2 masks preliminary events plus a `10.0 s` margin (`BASELINE_EVENT_MASK_MARGIN_SEC`), anchors its `±15 bpm` trim to Pass 1's baseline, keeps Pass 1 if `> 50%` of valid samples are masked (`heavily_masked`) or if Pass 2 shifts by `> 15.0 bpm` (`pass2_shift_limited`), otherwise uses Pass 2 (`ok`).
- **Variability Decomposition (3 separate measures, requiring `>= 80%` valid non-event samples per window):**
  - `stv_ms`: Dawes–Redman 3.75 s epoch differences (`ms`).
  - `ltv_figo_1min_bpm`: FIGO / SisPorto 1-minute peak-to-peak bandwidth (`bpm`, distinct from Dawes–Redman LTV in `ms`).
  - `window_var_mean_bpm`, `window_var_std_bpm`: 30 s sliding-window standard deviation (`15 s` step).
- **Event Detection (Detection Only — No Early/Late/Variable Labels Yet):**
  - Accelerations (`n_accelerations`, `accel_per_hour`) and decelerations (`n_decelerations`, `decel_per_hour`) saved per event to `data/processed/events.csv`.
  - Deceleration depth threshold defaults to `15.0 bpm` with a `10.0 bpm` sensitivity option (`DECEL_SENSITIVITY_DEPTH_BPM`).
  - **Safeguards:** Merges same-type excursions separated by `<= 5.0 s` (`10.0 s` sensitivity option) only when no poor-quality gap lies between them and FHR does not cross past `local_baseline` beyond `EVENT_MERGE_CROSS_TOLERANCE_BPM` (`0.0 bpm` default; `2.0–3.0 bpm` sensitivity option). Resolves any remaining accel/decel overlap by keeping the larger-amplitude event. Rejects events with `interpolated_fraction >= 0.50`, excludes events trapped between poor-quality gaps on both sides within `2.0 s`, and flags one-sided gap-adjacent events with `touches_poor_quality_gap = True`.
- **Outputs, Tests & Inspection:**
  - Feature matrix saved to `data/processed/features.csv` (ignored by `.gitignore`).
  - Synthetic-signal unit tests in `tests/test_features.py`.
  - Visual verification notebook in `notebooks/02_features.ipynb` plotting detected accelerations and decelerations on 3 recordings.

### How to Run Phase 3B

```powershell
# 1. Extract features and events to data/processed/
.venv\Scripts\python -m src.features

# 2. Run all unit tests (preprocessing + feature extraction)
.venv\Scripts\pytest -v

# 3. Inspect detected accelerations & decelerations visually
.venv\Scripts\jupyter notebook notebooks/02_features.ipynb
```



