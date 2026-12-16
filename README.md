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

