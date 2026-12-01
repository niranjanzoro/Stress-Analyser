# Privacy Notice (`PRIVACY.md`)

**Student Stress & Burnout Predictor** is an educational wellbeing-support tool. It is **not** a medical or psychological diagnostic system.

---

## 1. What Data Is Collected & Why
- **Assessment inputs (stress & burnout questionnaires):** Used in-memory to compute an educational model estimate, SHAP factor explanations (when installed), and rule-based wellbeing suggestions.
- **Optional saved history:** Assessments run **without saving by default**. Only if you explicitly opt in via the consent checkbox will summary results (`created_utc`, `target`, `predicted_label`, `class_probabilities`, `acceptance_status`, and an optional short note) be saved locally.
- **No accounts, no analytics, no trackers:** There are no user accounts, no third-party analytics, no advertising SDKs, and no external network transmission of your inputs or notes.

---

## 2. Where Data Is Stored & Retention
- **Local only:** Saved history and consent records are stored on your own machine in a local SQLite database (`data/local_wellbeing.sqlite3`, excluded from git via `.gitignore`).
- **Encryption notice:** The local SQLite file is **unencrypted at rest**. Protect your device with an OS login password and full-disk encryption (e.g., Windows BitLocker / macOS FileVault) if you choose to save history.
- **Retention (`RETENTION_DAYS`):** Defaults to `365` days (configurable via `RETENTION_DAYS` env var or user preference). A saved record is expired when its age is strictly greater than the retention period (`age > retention_days`). Expired records are hidden immediately from list and export endpoints and purged at application startup.

---

## 3. Your Controls
- **Opt-in & consent withdrawal:** Explicit opt-in consent is required before saving any assessment. If you withdraw consent, all new saves stop immediately while existing history and exports remain available until you explicitly choose **Delete Everything** (with confirmation); nothing is deleted silently on withdrawal.
- **View & edit:** Inspect saved summaries and edit optional notes locally.
- **Export:** Download your own local data as JSON (`GET /api/user/export?format=json`) or CSV (`GET /api/user/export?format=csv`).
- **Delete everything:** Permanently remove all saved assessments, consent records, and settings via the UI or `DELETE /api/user/data`.

---

## 4. Logging & Security Practices
- Application logs record request metadata (HTTP method, path, status code) and internal error types only — **never** assessment answers, free-text notes, or personal data.
- All SQL queries use parameterized statements.
- All rendered text in the web UI uses safe DOM text APIs (`textContent`) to prevent XSS.
- FastAPI binds to `127.0.0.1` (localhost) by default, enforces explicit `CORS_ORIGINS`, applies request body size limits, and adds standard security headers.
