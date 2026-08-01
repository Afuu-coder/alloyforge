"use strict";
/* ============================================================
   AlloyForge — shared client utilities (nav, theme, API, store)
   ============================================================ */

const API_BASE = window.API_BASE || "";

// 14 features in canonical model order.
const FEATURES = [
  { key: "Fe", symbol: "Fe", name: "Iron" },
  { key: "c",  symbol: "C",  name: "Carbon" },
  { key: "mn", symbol: "Mn", name: "Manganese" },
  { key: "si", symbol: "Si", name: "Silicon" },
  { key: "cr", symbol: "Cr", name: "Chromium" },
  { key: "ni", symbol: "Ni", name: "Nickel" },
  { key: "mo", symbol: "Mo", name: "Molybdenum" },
  { key: "v",  symbol: "V",  name: "Vanadium" },
  { key: "n",  symbol: "N",  name: "Nitrogen" },
  { key: "nb", symbol: "Nb", name: "Niobium" },
  { key: "co", symbol: "Co", name: "Cobalt" },
  { key: "w",  symbol: "W",  name: "Tungsten" },
  { key: "al", symbol: "Al", name: "Aluminium" },
  { key: "ti", symbol: "Ti", name: "Titanium" },
];

const TARGET_COLORS = {
  yield_strength: "var(--c1)",
  tensile_strength: "var(--c2)",
  elongation: "var(--c3)",
};
const RAW_TARGET_COLORS = {
  "yield strength": "var(--c1)",
  "tensile strength": "var(--c2)",
  "elongation": "var(--c3)",
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

// ---- theme ----
function initTheme() {
  const stored = localStorage.getItem("af-theme");
  const prefersDark = window.matchMedia &&
    window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(stored || (prefersDark ? "dark" : "light"));
}
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const btn = $("#themeToggle");
  if (btn) {
    const dark = theme === "dark";
    btn.innerHTML = (dark ? "&#9788; Light" : "&#9789; Dark");
  }
}
function toggleTheme() {
  const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
  localStorage.setItem("af-theme", next);
  applyTheme(next);
}

// ---- navigation (rendered into <header id="nav">) ----
const NAV_LINKS = [
  { href: "index.html",    label: "Predictor" },
  { href: "models.html",   label: "How it works" },
  { href: "insights.html", label: "Insights" },
  { href: "docs.html",     label: "Docs" },
  { href: "history.html",  label: "History" },
  { href: "about.html",    label: "About" },
];
function renderNav(active) {
  const el = $("#nav");
  if (!el) return;
  el.className = "nav";
  el.innerHTML = `
    <div class="nav-inner">
      <a class="brand" href="index.html" style="text-decoration:none;color:inherit">
        <span class="mark" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="20" height="20" fill="none"
               stroke="currentColor" stroke-width="1.6"
               stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 3.2 19 7.2v9.6L12 20.8 5 16.8V7.2z" opacity=".85"/>
            <path d="M12 3.2 12 12M12 12 19 7.2M12 12 5 7.2M12 12 12 20.8"/>
            <circle cx="12" cy="12" r="1.7" fill="currentColor" stroke="none"/>
            <circle cx="12" cy="3.2" r="1.35" fill="currentColor" stroke="none"/>
            <circle cx="19" cy="7.2" r="1.35" fill="currentColor" stroke="none"/>
            <circle cx="5" cy="7.2" r="1.35" fill="currentColor" stroke="none"/>
            <circle cx="19" cy="16.8" r="1.35" fill="currentColor" stroke="none"/>
            <circle cx="5" cy="16.8" r="1.35" fill="currentColor" stroke="none"/>
            <circle cx="12" cy="20.8" r="1.35" fill="currentColor" stroke="none"/>
          </svg>
        </span>
        <span><b>AlloyForge</b><span>Steel property predictor</span></span>
      </a>
      <button class="nav-burger" id="navBurger" aria-label="Menu">&#9776;</button>
      <nav class="nav-links" id="navLinks">
        ${NAV_LINKS.map(l => `<a href="${l.href}" class="${l.href === active ? "active" : ""}">${l.label}</a>`).join("")}
        <button class="theme-toggle" id="themeToggle" type="button" aria-label="Toggle theme">&#9789; Dark</button>
      </nav>
    </div>`;
  $("#themeToggle").addEventListener("click", toggleTheme);
  const burger = $("#navBurger");
  if (burger) burger.addEventListener("click", () => $("#navLinks").classList.toggle("open"));
  applyTheme(document.documentElement.getAttribute("data-theme") || "light");
}

function renderFooter() {
  const el = $("#footer");
  if (!el) return;
  el.className = "footer";
  el.innerHTML = `<div class="wrap">
    <div>AlloyForge — steel mechanical-property prediction. Built with
      <b>scikit-learn</b> · FastAPI · vanilla JS.</div>
    <div>Cluster-wise NSGA-II model selection · 5 specialist clusters · 15 models</div>
  </div>`;
}

// ---- API helpers ----
async function apiGet(path) {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}
async function apiPost(path, body) {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { const e = await res.json(); if (e.detail)
      detail = typeof e.detail === "string" ? e.detail : JSON.stringify(e.detail); } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

// ---- formatting ----
function fmt(value, unit) {
  let digits = 1;
  if (unit === "MPa") digits = Math.abs(value) >= 100 ? 0 : 1;
  return Number(value).toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
function pct(x) { return (x * 100).toFixed(1) + "%"; }
function confClass(r2) { if (r2 == null) return "md"; return r2 >= 0.85 ? "hi" : r2 >= 0.6 ? "md" : "lo"; }
function confLabel(r2) { if (r2 == null) return "—"; return pct(r2) + " R²"; }

// ---- history store (localStorage) ----
const HIST_KEY = "af-history";
function histLoad() { try { return JSON.parse(localStorage.getItem(HIST_KEY) || "[]"); } catch { return []; } }
function histSave(list) { localStorage.setItem(HIST_KEY, JSON.stringify(list.slice(0, 50))); }
function histAdd(entry) {
  const list = histLoad();
  list.unshift({ ...entry, id: Date.now() + "-" + Math.random().toString(36).slice(2, 7), ts: Date.now() });
  histSave(list);
}
function histClear() { localStorage.removeItem(HIST_KEY); }

// init on every page
initTheme();
document.addEventListener("DOMContentLoaded", () => {
  renderNav(document.body.dataset.page || "");
  renderFooter();
});
