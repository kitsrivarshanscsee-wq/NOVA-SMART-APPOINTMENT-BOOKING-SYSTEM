# NOVA: Smart Appointment Booking Assistant

> **Disclaimer:** NOVA is an **educational prototype** built for learning and demonstration. It is **not** a production medical, financial, or enterprise booking service.

NOVA is a Streamlit web application backed by SQLite (`sqlite3`) and `scikit-learn` models persisted with `joblib`.

## Features

- **Accounts & Authentication**: Registration and sign-in using PBKDF2-HMAC-SHA256 (`200,000` iterations, random 16-byte per-user salt, constant-time `hmac.compare_digest` verification), email normalization, password strength validation, and session-scoped login rate limiting (5 failures -> 60s lockout).
- **Appointment Scheduling**: Configurable business hours (`config.py`, default Monday–Friday `09:00`–`17:00`, 30-minute steps), double-booking prevention via both an in-transaction overlap check and a SQLite partial unique index (`uniq_active_start`), and stub email/SMS notification interfaces.
- **NLP Intent Classifier (Synthetic Data)**: TF-IDF + Logistic Regression trained on synthetic templates across six intents (`book`, `cancel`, `check_availability`, `view_appointments`, `greeting`, `other`), stored in `ai_models/data/intent_dataset.csv`.
- **Slot Suitability Model (Demonstration Ranking)**: Random Forest classifier trained on synthetic labels generated from a documented heuristic rule with noise (`ai_models/data/slot_dataset.csv`). Ranks available slots and presents the top 3 suggested times with suitability scores.
- **AI Assistant (Demo)**: Combines the intent classifier with a regex/`datetime` parser (`backend/nlp_parser.py`) to extract dates and times, asks clarifying questions when details are missing, and always requires an explicit confirmation click before booking or cancelling.
- **Admin View**: Role-gated in both the backend and UI, showing all users, all appointments, status/service counts, and the ability to cancel any active booking.

## Setup and Run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m ai_models.train_model
streamlit run app.py
pytest
```

> **Note:** On first launch, `app.py` automatically trains any missing ML models, initializes the SQLite database (`database/nova.db`), seeds default services (`Consultation`, `Checkup`, `Follow-up`), and idempotently seeds the demo administrator (`admin@nova.local` / `NovaDemo123!`). Running `python -m ai_models.train_model` beforehand is recommended so you can inspect the synthetic evaluation metrics in the terminal and ensure fast startup. **Change the demo administrator password (or set `NOVA_ADMIN_PASSWORD` in your environment) before any public or real use.**

## Public Hosting (Streamlit Community Cloud & Render)

Before hosting NOVA publicly, remember that it is an **educational prototype** (not hardened for production medical, financial, or enterprise workloads). Always set a strong `NOVA_ADMIN_PASSWORD` environment variable / secret before deploying so the default demo password is not active.

### Option A: Streamlit Community Cloud (Free)

1. Push the `nova/` folder contents to a GitHub repository (`.gitignore` excludes `.venv/` and local `database/*.db`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. Under **Advanced settings -> Secrets** (or environment variables), set `NOVA_ADMIN_PASSWORD = "<strong-password>"`.
5. Click **Deploy**. Note that Streamlit Community Cloud's filesystem is ephemeral across container restarts, so SQLite bookings reset on redeploy/sleep.

### Option B: Render (`render.yaml` included)

1. Push the `nova/` folder contents to a GitHub repository.
2. In the Render dashboard, choose **New + -> Blueprint** and connect the repository (`render.yaml` configures `pip install -r requirements.txt && python -m ai_models.train_model` and `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`).
3. When prompted for `NOVA_ADMIN_PASSWORD`, enter a strong password.
4. Note that Render's free tier uses an ephemeral disk; attach a persistent disk (or migrate to PostgreSQL) if you need bookings to persist across restarts.

## Project Structure

```text
nova/
├── app.py                    # Streamlit UI (entry point)
├── config.py                 # Configurable business hours, limits, and paths
├── requirements.txt          # Pinned Python dependencies
├── README.md
├── database/
│   ├── __init__.py
│   ├── schema.sql            # SQLite schema and partial unique index
│   └── db.py                 # Connection, init, seeding, and persistence
├── ai_models/
│   ├── __init__.py
│   ├── train_model.py        # CLI: generates synthetic data, trains, saves models
│   ├── generate_data.py      # Synthetic dataset generators
│   ├── intent_classifier.py  # Inference for NLP intent classification
│   └── slot_model.py         # Inference for demonstration slot ranking
├── backend/
│   ├── __init__.py
│   ├── security.py           # PBKDF2 hashing, validation, session rate limiting
│   ├── booking.py            # Availability, booking, cancellation, notification stubs
│   └── nlp_parser.py         # Regex and datetime date/time/service parser
└── tests/
    ├── test_security.py
    ├── test_booking.py
    ├── test_nlp_parser.py
    └── test_models.py
```

## Demonstration Models & Synthetic Data Notice

- **All metrics reported in the CLI and in the UI's "Model details" expander are measured on synthetic data.** They do not establish real-world accuracy.
- The **slot suitability model** is a **demonstration ranking model** trained on synthetic labels (derived from time-of-day, weekday, adjacency, daily load, lead time, and service duration with Gaussian noise), **not** a scheduling engine.

## Known Limitations & Design Notes

- **Synthetic data**: Reported intent and slot scores are evaluated solely on synthetic held-out splits and do not represent real-world performance.
- **Demo ranking vs. scheduling engine**: The Random Forest slot scorer only ranks already-valid open slots for demonstration purposes; it does not solve multi-resource constraint scheduling.
- **Single-resource schema alignment**: Section 4.2 mentions a unique index on `(provider_or_resource, start_time)`, while Section 5 specifies the exact `appointments` schema without a `provider_or_resource` column and defines `uniq_active_start ON appointments(start_time) WHERE status = 'booked'`. This prototype follows Section 5's exact schema for a single booking calendar; multi-staff scheduling would add a `provider_id` column and composite unique index.
- **Time zones & availability**: Appointment timestamps are stored as ISO 8601 strings in naive local time. Production scheduling needs real staff calendars, service-duration buffers, explicit IANA time-zone/UTC handling, and robust interval-overlap checks.
- **Production hardening**: Production deployment requires HTTPS, server-side rate limiting (instead of Streamlit session-only tracking), structured audit logs, automated backups, real email/SMS provider credentials behind the `NotificationProvider` interface, a production RDBMS such as PostgreSQL, and a dedicated secrets manager.
