"use strict";
/* ============================================================
   AlloyForge — runtime API endpoint configuration
   ------------------------------------------------------------
   When the frontend and backend share an origin (running the
   whole app on Render, or locally via `uvicorn app:app`), leave
   this empty — API calls resolve against the same host.

   When the frontend is hosted separately (e.g. static build on
   Vercel/Netlify/GitHub Pages) and the API lives elsewhere
   (e.g. Render), set the full backend origin here, no trailing
   slash:

       window.API_BASE = "https://alloyforge-api.onrender.com";

   common.js reads window.API_BASE and prefixes every /api/*,
   /health, and /api/* request with it.
   ============================================================ */
window.API_BASE = window.API_BASE || "";
