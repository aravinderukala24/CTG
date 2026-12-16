/**
 * CTG Through AI - Demo Sign-in & Guest Access (Phase 2)
 *
 * IMPORTANT: This is a browser-only demo flow for Phase 2.
 * It does NOT store personal data or real passwords, and will be replaced
 * by a FastAPI authentication flow in Phase 4.
 */

const SESSION_MODE_KEY = "ctg_session_mode";
const APP_URL = "/app/";

// Demo account credentials kept solely in browser memory for Phase 2 testing.
const DEMO_EMAIL = "demo@ctg.edu";
const DEMO_PASS = "demo1234";

document.addEventListener("DOMContentLoaded", () => {
  initDemoForm();
  initGuestButton();
  initFillDemoButton();
});

/**
 * Validates an email string using a standard format check.
 */
function isValidEmail(email) {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
}

/**
 * Displays or clears a field-level validation message.
 */
function setFieldError(inputEl, errorEl, message) {
  if (!inputEl || !errorEl) return;
  errorEl.textContent = message;
  inputEl.classList.toggle("is-invalid", Boolean(message));
}

/**
 * Displays or hides the form-level alert message (e.g., wrong credentials).
 */
function setFormAlert(alertEl, message) {
  if (!alertEl) return;
  if (!message) {
    alertEl.hidden = true;
    alertEl.textContent = "";
    return;
  }
  alertEl.textContent = message;
  alertEl.hidden = false;
}

/**
 * Saves only the session mode ("demo" or "guest") in sessionStorage
 * and navigates to the placeholder app page.
 */
function startSessionAndRedirect(mode) {
  sessionStorage.setItem(SESSION_MODE_KEY, mode);
  window.location.href = APP_URL;
}

/**
 * Handles demo email + password validation and login submission.
 */
function initDemoForm() {
  const form = document.getElementById("login-form");
  const emailInput = document.getElementById("email");
  const passwordInput = document.getElementById("password");
  const emailError = document.getElementById("email-error");
  const passwordError = document.getElementById("password-error");
  const formAlert = document.getElementById("form-alert");

  if (!form || !emailInput || !passwordInput) return;

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    setFormAlert(formAlert, "");

    const email = emailInput.value.trim();
    const password = passwordInput.value;
    let hasError = false;

    if (!email || !isValidEmail(email)) {
      setFieldError(emailInput, emailError, "Please enter a valid email address.");
      hasError = true;
    } else {
      setFieldError(emailInput, emailError, "");
    }

    if (!password) {
      setFieldError(passwordInput, passwordError, "Password cannot be empty.");
      hasError = true;
    } else {
      setFieldError(passwordInput, passwordError, "");
    }

    if (hasError) return;

    const matchesDemo = email.toLowerCase() === DEMO_EMAIL && password === DEMO_PASS;
    if (!matchesDemo) {
      setFormAlert(
        formAlert,
        "Invalid demo credentials. Use demo@ctg.edu / demo1234 or continue as guest."
      );
      return;
    }

    startSessionAndRedirect("demo");
  });
}

/**
 * Handles the "Continue as guest" button without requiring credentials.
 */
function initGuestButton() {
  const guestBtn = document.getElementById("guest-btn");
  if (!guestBtn) return;

  guestBtn.addEventListener("click", () => {
    startSessionAndRedirect("guest");
  });
}

/**
 * Convenience helper so evaluators can autofill the demo credentials.
 */
function initFillDemoButton() {
  const fillBtn = document.getElementById("fill-demo-btn");
  const emailInput = document.getElementById("email");
  const passwordInput = document.getElementById("password");
  if (!fillBtn || !emailInput || !passwordInput) return;

  fillBtn.addEventListener("click", () => {
    emailInput.value = DEMO_EMAIL;
    passwordInput.value = DEMO_PASS;
    emailInput.focus();
  });
}
