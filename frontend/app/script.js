/**
 * CTG Through AI - Placeholder App Page Script (Phase 2)
 *
 * Reads the session mode from sessionStorage ("demo" or "guest"),
 * redirects unauthenticated visitors back to /login/, and handles sign-out.
 */

const SESSION_MODE_KEY = "ctg_session_mode";
const LOGIN_URL = "/login/";
const LANDING_URL = "/landing/";

document.addEventListener("DOMContentLoaded", () => {
  const mode = getValidSessionMode();
  if (!mode) {
    window.location.replace(LOGIN_URL);
    return;
  }

  renderSessionInfo(mode);
  initSignOutButton();
});

/**
 * Returns "demo" or "guest" if present in sessionStorage, otherwise null.
 */
function getValidSessionMode() {
  const mode = sessionStorage.getItem(SESSION_MODE_KEY);
  return mode === "demo" || mode === "guest" ? mode : null;
}

/**
 * Updates the page UI to reflect the active user mode ("demo" or "guest").
 */
function renderSessionInfo(mode) {
  const modeBadge = document.getElementById("mode-badge");
  const modeLabel = document.getElementById("mode-label");
  const welcomeHeading = document.getElementById("welcome-heading");

  const formattedMode = mode === "demo" ? "demo" : "guest";

  if (modeBadge) {
    modeBadge.textContent = `Mode: ${formattedMode}`;
  }
  if (modeLabel) {
    modeLabel.textContent = formattedMode;
  }
  if (welcomeHeading) {
    welcomeHeading.textContent =
      mode === "demo"
        ? "Welcome, Demo Researcher"
        : "Welcome, Guest Explorer";
  }
}

/**
 * Clears sessionStorage state and returns the user to the landing page.
 */
function initSignOutButton() {
  const signOutBtn = document.getElementById("signout-btn");
  if (!signOutBtn) return;

  signOutBtn.addEventListener("click", () => {
    sessionStorage.removeItem(SESSION_MODE_KEY);
    window.location.href = LANDING_URL;
  });
}
