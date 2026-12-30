# LifeLine AI — Explainable Health Risk Screening Platform

> **Medical Disclaimer:** LifeLine AI is an educational machine learning demonstration trained on public and synthetic tabular datasets. It is **not** a certified medical device and must **not** be used to diagnose, treat, or replace professional medical advice.

LifeLine AI is a full-stack health risk screening web application built with **FastAPI**, **XGBoost**, exact native **TreeSHAP** explainability, **SQLAlchemy 2.0** (SQLite default, MySQL 9.4 ready), PDF/TXT/CSV report parsing, ReportLab PDF export, DB-backed session authentication, and a server-side **OpenRouter** AI Q&A assistant.

---

## Key Features

- **3 Reproducible ML Risk Models** (`Alzheimer's`, `Diabetes`, `Cancer`):
  - 5-fold stratified cross-validation comparing `LogisticRegression`, `RandomForest`, `XGBoost`, and `LightGBM` (`ml/train_all.py`)
  - Zero data leakage (imputation/scaling fit strictly inside training folds)
  - Portable JSON XGBoost boosters + pure-JSON preprocessing metadata (zero pickle version warnings)
- **Exact Per-Prediction Explainability (TreeSHAP):**
  - Computed natively via XGBoost `pred_contribs=True` (no heavy extra dependencies)
  - Diverging red/blue waterfall bar visualization on every screening result page
- **Real Lab Report Parsing (PDF / TXT / CSV):**
  - In-memory extraction via `pypdf` + `pdfplumber` fallback (max 5 MB, sanitized filenames)
  - Auto-computes BMI from height/weight and offers one-click form prefill
  - Honest rejection (`HTTP 415`) for image files where OCR is unavailable
- **Real-Data Dashboard & Exports:**
  - Light & Dark Clinical Precision UI (`Plus Jakarta Sans` + `Inter` + `JetBrains Mono`)
  - Theme-aware Chart.js visualizations (Risk Trend, Condition Distribution, Model Benchmarks, 2×2 Confusion Matrix)
  - Searchable/filterable History, Side-by-Side Comparison with input diff highlights
  - Formula-injection-safe **CSV** export and **ReportLab PDF** clinical summary reports
- **Self-Contained Authentication & User Isolation:**
  - Salted stdlib `scrypt` password hashing with constant-time verification
  - Server-side opaque DB sessions (`auth_sessions`) storing SHA-256 hashes only in `HttpOnly`, `SameSite=Lax` cookies
  - Registration requires explicit sign-in afterward (no auto-login)
  - User-scoped history, reports, exports, and chat sessions (IDOR-protected)
- **MediAssist AI Chat (`/chat`):**
  - Server-side OpenRouter proxy (`/api/chat`) keeping API keys off the browser
  - Zero-dependency, XSS-safe DOM Markdown renderer (headings, lists, tables, code blocks, links, copy button)
  - DB-backed conversation history with inline **Rename** & **Delete**

---

## Architecture

```mermaid
flowchart LR
    U[Browser UI<br/>Jinja2 + Chart.js + Safe Markdown] --> API[FastAPI Backend<br/>app/main.py]
    API --> AUTH[Auth Service<br/>scrypt + HttpOnly DB Sessions]
    API --> ML[ML Service<br/>XGBoost JSON + Native TreeSHAP]
    API --> REP[Report Service<br/>pypdf / pdfplumber / CSV]
    API --> EXP[Export Service<br/>ReportLab PDF + Safe CSV]
    API --> LLM[LLM Service<br/>OpenRouter Proxy]
    AUTH --> DB[(SQLAlchemy 2.0<br/>SQLite / MySQL 9.4)]
    ML --> MOD[(models/*.json)]
    API --> DB
    LLM --> OR[OpenRouter API]
```

---

## Real Model Benchmarks (Held-Out 20% Stratified Test Split)

Full CV tables, confusion matrices, and dataset notes: [`ml/MODEL_CARD.md`](ml/MODEL_CARD.md)

| Disease | Selected Model | Artifact | Dataset Rows | CV ROC-AUC | Test ROC-AUC | PR-AUC | F1 | Recall | Precision | Brier |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Alzheimer's** | `xgboost` | `alzheimers_model.json` | 74,283 | 0.7933 | **0.8000** | 0.7228 | 0.6922 | 0.7340 | 0.6549 | 0.1768 |
| **Diabetes** *(synth)* | `xgboost` | `diabetes_model.json` | 50,000 | 0.8071 | **0.8090** | 0.7891 | 0.7418 | 0.7610 | 0.7236 | 0.1780 |
| **Cancer** | `xgboost` | `cancer_model.json` | 1,500 | 0.9496 | **0.9663** | 0.9614 | 0.9352 | 0.9099 | 0.9619 | 0.0531 |

> **Transparency Note:** `PIMA_diabetes_dataset_synthv2.0.csv` is synthetic data and contained 29 physiologically impossible `0` values in Glucose/BMI, median-imputed strictly inside training folds. Alzheimer's and Diabetes use compact 4-feature subsets aligned with the screening form.

---

## Project Structure

```text
lifeline-ai/
├── app/
│   ├── config.py                  # pydantic-settings (.env + OS env vars)
│   ├── db.py                      # SQLAlchemy engine (SQLite + MySQL 9.4 pooling)
│   ├── models.py                  # 6 ORM tables (users, auth_sessions, predictions, ...)
│   ├── schemas.py                 # Strict Pydantic v2 request/response validation
│   ├── main.py                    # FastAPI app, pages, REST APIs, /health, /favicon.ico
│   └── services/
│       ├── auth_service.py        # scrypt hashing + opaque DB session management
│       ├── ml_service.py          # Portable model loader + exact TreeSHAP inference
│       ├── llm_service.py         # OpenRouter client + resilient JSON insight parser
│       ├── report_service.py      # PDF / TXT / CSV parsing + metric extraction
│       └── export_service.py      # Formula-safe CSV + ReportLab PDF generator
├── data/                          # Datasets (local SQLite DB created here as lifeline.db)
├── ml/
│   ├── train_all.py               # Unified 5-fold CV training & JSON export pipeline
│   ├── train_*.py                 # Thin per-disease CLI wrappers
│   └── MODEL_CARD.md              # Evaluation report & caveats
├── models/                        # Portable XGBoost JSON boosters, metadata & metrics.json
├── sql/mysql_schema.sql           # Ready-to-run MySQL 9.4 schema script
├── static/
│   ├── styles.css                 # Unified Clinical Precision design system (Light + Dark)
│   ├── ui.js                      # Theme toggle, toasts, dropdowns, session helper
│   └── favicon.svg                # Brand DNA mark
├── templates/                     # landing, auth, index (dashboard), result, settings, chat
├── tests/                         # Automated pytest suite (10 tests)
├── main.py                        # Root ASGI entrypoint (`uvicorn main:app`)
├── .env.example                   # Environment variable template
└── requirements.txt               # Pinned dependencies
```

---

## Local Setup (Quick Start)

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/<YOUR_USERNAME>/lifeline-ai.git
cd lifeline-ai
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Set your OpenRouter key in `.env` (or as an OS environment variable):

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=openrouter/free
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
COOKIE_SECURE=false
```

*(Predictions, TreeSHAP, Auth, DB History, Analytics, Report Upload, and PDF/CSV Export all work offline even without an LLM key; health insights gracefully use structured fallbacks.)*

### 3. Run the Server

```bash
uvicorn main:app --reload
```

Open:
- Landing Page: `http://127.0.0.1:8000/`
- Dashboard: `http://127.0.0.1:8000/dashboard`
- Sign In / Register: `http://127.0.0.1:8000/get-started`
- MediAssist AI Chat: `http://127.0.0.1:8000/chat`
- Interactive API Docs (Swagger): `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

---

## Optional: Switch from SQLite to MySQL 9.4

SQLite (`data/lifeline.db`) works automatically with zero setup. To use **MySQL 9.4**:

1. Run [`sql/mysql_schema.sql`](sql/mysql_schema.sql) inside MySQL 9.4 CLI:
   ```sql
   SOURCE sql/mysql_schema.sql;
   ```
2. Install PyMySQL (`cryptography` is already listed in `requirements.txt` for MySQL 8+/9.4 auth):
   ```bash
   pip install pymysql
   ```
3. Add `DATABASE_URL` to `.env`:
   ```env
   DATABASE_URL=mysql+pymysql://root:YOUR_PASSWORD@127.0.0.1:3306/lifeline_ai?charset=utf8mb4
   ```

---

## Key API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Model, database, auth mode & LLM readiness probe |
| `GET` | `/api/v1/models/metrics` | Full CV comparison, test metrics & confusion matrices |
| `POST` | `/api/v1/auth/register` | Create user account (requires explicit login afterward) |
| `POST` | `/api/v1/auth/login` | Authenticate & issue `HttpOnly` DB session cookie |
| `POST` | `/api/v1/auth/logout` | Revoke session & clear cookie |
| `GET` | `/api/v1/auth/me` | Active session status (`authenticated`, `user`) |
| `PUT` | `/api/v1/auth/profile` | Update username/email (auth required) |
| `PUT` | `/api/v1/auth/preferences` | Update notification preferences (auth required) |
| `PUT` | `/api/v1/auth/password` | Change password & revoke other sessions (auth required) |
| `DELETE` | `/api/v1/auth/account` | Cascade-delete user & all records (auth required) |
| `POST` | `/api/v1/predict/{alzheimers\|diabetes\|cancer}` | Run inference + TreeSHAP + persist record |
| `GET` / `DELETE` | `/api/v1/history` (`/{id}`) | List/filter or delete user-scoped predictions |
| `GET` | `/api/v1/analytics` | KPI totals, disease distribution & recent trend series |
| `GET` | `/api/v1/compare?id1=&id2=` | Side-by-side comparison + probability delta |
| `POST` | `/api/v1/reports/upload` | Parse PDF/TXT/CSV report & extract metrics |
| `GET` / `DELETE` | `/api/v1/reports` (`/{id}`) | List or delete uploaded reports |
| `GET` | `/api/v1/export/csv` | Formula-safe CSV export of user history |
| `GET` | `/api/v1/export/pdf` (`/{id}`) | ReportLab PDF report (full history or single record) |
| `POST` | `/api/chat` | Server-side OpenRouter chat proxy + DB persistence |
| `GET` | `/api/v1/chat/sessions` | List saved chat sessions |
| `PUT` / `DELETE` | `/api/v1/chat/sessions/{session_id}` | Rename or delete a chat session |
| `GET` | `/api/v1/chat/history?session_id=` | Retrieve messages for a saved session |

---

## Retraining Models & Running Tests

```bash
# Retrain all 3 models & regenerate models/*.json + ml/MODEL_CARD.md
python -m ml.train_all

# Run automated test suite (isolated temp SQLite DBs)
python -m pytest -v
```

---

## Deployment (Render Free Web Service)

Because LifeLine AI serves both frontend templates and ML APIs from one FastAPI app (exceeding Vercel's 250 MB serverless limit due to `xgboost`/`scikit-learn`/`pandas`), deploy as a single Web Service on **Render** (or Railway / Fly.io):

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/health`
- **Environment Variables:** `PYTHON_VERSION=3.11.9`, `OPENROUTER_API_KEY`, `OPENROUTER_MODEL=openrouter/free`, `ENVIRONMENT=production`, `COOKIE_SECURE=true`, `ALLOWED_ORIGINS=https://<your-service>.onrender.com`

---

## License

Built for educational and portfolio demonstration purposes.
