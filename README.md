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
