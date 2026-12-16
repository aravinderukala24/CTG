/**
 * CTG Through AI - Landing Page Animations & Interactions (Phase 1)
 *
 * Uses GSAP + ScrollTrigger to animate physiological traces and section reveals.
 * Each animation is isolated into a small helper function so it is easy to
 * inspect and explain during a viva.
 */

document.addEventListener("DOMContentLoaded", () => {
  initMobileMenu();
  initSignInPreviewModal();

  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const gsapAvailable = typeof window.gsap !== "undefined" && typeof window.ScrollTrigger !== "undefined";

  if (prefersReducedMotion || !gsapAvailable) {
    // Fallback: ensure all pipeline steps look active if animations are disabled.
    document.querySelectorAll(".pipeline-step").forEach((step) => step.classList.add("is-lit"));
    return;
  }

  gsap.registerPlugin(ScrollTrigger);

  animateHeroHeartbeat();
  animateCtgTracesOnScroll();
  animateBlackBoxSection();
  animateSolutionCards();
  animatePipelineSteps();
  animateDashboardPreview();
});

/**
 * Prepares an SVG <path> for a "draw itself" animation by setting
 * strokeDasharray and strokeDashoffset equal to its total path length.
 */
function prepareSvgDraw(pathElement) {
  if (!pathElement) return 0;
  const length = pathElement.getTotalLength();
  pathElement.style.strokeDasharray = `${length}`;
  pathElement.style.strokeDashoffset = `${length}`;
  return length;
}

/**
 * Section 1: Continuous ECG-style heartbeat drawing in the Hero section,
 * with a glowing dot following the tip of the waveform.
 */
function animateHeroHeartbeat() {
  const path = document.getElementById("hero-ecg-path");
  const dot = document.getElementById("hero-ecg-dot");
  if (!path || !dot) return;

  const totalLength = prepareSvgDraw(path);
  const progress = { value: 0 };

  gsap.to(progress, {
    value: 1,
    duration: 4.5,
    ease: "none",
    repeat: -1,
    onUpdate: () => {
      const currentDist = progress.value * totalLength;
      path.style.strokeDashoffset = `${totalLength - currentDist}`;

      const point = path.getPointAtLength(currentDist);
      dot.setAttribute("cx", point.x.toFixed(1));
      dot.setAttribute("cy", point.y.toFixed(1));
    },
  });
}

/**
 * Section 2: Draws the Fetal Heart Rate (FHR) and Uterine Contraction (TOCO)
 * graphs on scroll using ScrollTrigger.
 */
function animateCtgTracesOnScroll() {
  const fhrPath = document.getElementById("fhr-draw-path");
  const tocoPath = document.getElementById("toco-draw-path");
  const triggerEl = document.querySelector(".ctg-graphs-card");
  if (!fhrPath || !tocoPath || !triggerEl) return;

  prepareSvgDraw(fhrPath);
  prepareSvgDraw(tocoPath);

  const tl = gsap.timeline({
    scrollTrigger: {
      trigger: triggerEl,
      start: "top 75%",
      end: "bottom 60%",
      toggleActions: "play none none reverse",
    },
  });

  tl.to(fhrPath, {
    strokeDashoffset: 0,
    duration: 1.8,
    ease: "power2.out",
  }).to(
    tocoPath,
    {
      strokeDashoffset: 0,
      duration: 1.8,
      ease: "power2.out",
    },
    "<0.2"
  );
}

/**
 * Section 3: Reveals the problem cards and pulses the Black-Box "?" output
 * to highlight the lack of explainability.
 */
function animateBlackBoxSection() {
  gsap.from(".problem-card", {
    y: 26,
    opacity: 0,
    duration: 0.7,
    stagger: 0.18,
    ease: "power2.out",
    scrollTrigger: {
      trigger: "#the-problem",
      start: "top 75%",
    },
  });

  gsap.from(".blackbox-diagram", {
    scale: 0.95,
    opacity: 0,
    duration: 0.8,
    ease: "power2.out",
    scrollTrigger: {
      trigger: ".blackbox-diagram",
      start: "top 80%",
    },
  });

  gsap.to("#black-box-output .bb-qmark", {
    scale: 1.08,
    duration: 1.1,
    repeat: -1,
    yoyo: true,
    ease: "sine.inOut",
  });
}

/**
 * Section 4: Staggers the three core solution cards (Explainable AI,
 * Deceleration Classification, Variability Breakdown) into view.
 */
function animateSolutionCards() {
  gsap.from(".solution-card", {
    y: 32,
    opacity: 0,
    duration: 0.75,
    stagger: 0.16,
    ease: "power2.out",
    scrollTrigger: {
      trigger: ".solutions-grid",
      start: "top 78%",
    },
  });
}

/**
 * Section 5: Lights up each step of the pipeline (Data -> Cleaning ->
 * Features -> Model -> Explanation) sequentially as the section scrolls in.
 */
function animatePipelineSteps() {
  const steps = gsap.utils.toArray(".pipeline-step");
  if (!steps.length) return;

  ScrollTrigger.create({
    trigger: "#pipeline-track",
    start: "top 78%",
    onEnter: () => {
      steps.forEach((step, index) => {
        setTimeout(() => {
          step.classList.add("is-lit");
        }, index * 220);
      });
    },
    onLeaveBack: () => {
      steps.forEach((step) => step.classList.remove("is-lit"));
    },
  });
}

/**
 * Section 6: Slides the mock research dashboard in from below.
 */
function animateDashboardPreview() {
  gsap.from("#mock-dashboard", {
    y: 48,
    opacity: 0,
    duration: 0.9,
    ease: "power3.out",
    scrollTrigger: {
      trigger: "#mock-dashboard",
      start: "top 80%",
    },
  });
}

/**
 * Toggles the mobile navigation drawer on smaller screens.
 */
function initMobileMenu() {
  const button = document.querySelector(".mobile-menu-btn");
  const nav = document.querySelector(".nav-links");
  if (!button || !nav) return;

  button.addEventListener("click", () => {
    const isOpen = nav.classList.toggle("is-open");
    button.setAttribute("aria-expanded", String(isOpen));
  });

  nav.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      nav.classList.remove("is-open");
      button.setAttribute("aria-expanded", "false");
    });
  });
}

/**
 * Shows an informational modal for Sign-in buttons during Phase 1.
 * In Phase 2, these triggers will navigate directly to ../login/index.html.
 */
function initSignInPreviewModal() {
  const modal = document.getElementById("phase-modal");
  const closeBtn = document.getElementById("modal-close-btn");
  const okBtn = document.getElementById("modal-ok-btn");
  const triggers = document.querySelectorAll(".js-signin-trigger");
  if (!modal) return;

  const openModal = (event) => {
    event.preventDefault();
    modal.hidden = false;
    modal.setAttribute("aria-hidden", "false");
  };

  const closeModal = () => {
    modal.hidden = true;
    modal.setAttribute("aria-hidden", "true");
  };

  triggers.forEach((el) => el.addEventListener("click", openModal));
  if (closeBtn) closeBtn.addEventListener("click", closeModal);
  if (okBtn) okBtn.addEventListener("click", closeModal);

  modal.addEventListener("click", (event) => {
    if (event.target === modal) closeModal();
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !modal.hidden) closeModal();
  });
}
