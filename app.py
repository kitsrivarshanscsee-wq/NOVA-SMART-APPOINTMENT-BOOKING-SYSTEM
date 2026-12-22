"""Streamlit UI entry point for NOVA: Smart Appointment Booking Assistant.

Educational prototype only. Not for real medical, financial, or enterprise use.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
import streamlit as st

import config
from ai_models.intent_classifier import predict_intent
from ai_models.slot_model import get_top_suggested_slots
from ai_models.train_model import ensure_models_ready
from backend.booking import (
    BookingError,
    admin_get_counts,
    admin_list_appointments,
    admin_list_users,
    book_appointment,
    cancel_appointment,
    get_available_slots,
    get_user_dashboard_appointments,
)
from backend.nlp_parser import parse_booking_text
from backend.security import LoginRateLimiter, ValidationError, validate_text_length
from database.db import (
    AuthorizationError,
    DuplicateEmailError,
    SlotUnavailableError,
    authenticate_user,
    create_user,
    get_service_by_name,
    init_db,
    is_default_admin_password_active,
    list_services,
)


def _bootstrap_app() -> dict[str, Any] | None:
    """Initialize SQLite schema/seeds and ensure ML models are trained on first launch."""
    if not st.session_state.get("nova_initialized"):
        init_db()
        st.session_state["nova_initialized"] = True
    if "model_metrics" not in st.session_state:
        st.session_state["model_metrics"] = ensure_models_ready()
    return st.session_state.get("model_metrics")


def _next_business_day(start_date: date) -> date:
    candidate = start_date
    while candidate.weekday() not in config.BUSINESS_WEEKDAYS:
        candidate += timedelta(days=1)
    return candidate


def _render_banner_and_warnings() -> None:
    st.info(config.DISCLAIMER_BANNER)
    if is_default_admin_password_active():
        st.warning(
            "Security notice: The seeded demo administrator password is still active. "
            "Change the demo password before any real use."
        )
    flash_msg = st.session_state.pop("flash_success", None)
    if flash_msg:
        st.success(str(flash_msg))


def _render_model_details(metrics: dict[str, Any] | None) -> None:
    with st.expander("Model details (synthetic data)"):
        st.caption(
            "All metrics below are measured on synthetic data for educational demonstration only. "
            "They do not establish real-world accuracy."
        )
        if not metrics:
            st.write("Model metrics are not available yet.")
            return

        intent_info = metrics.get("intent_classifier", {})
        slot_info = metrics.get("slot_model", {})

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("NLP Intent Classifier (synthetic data)")
            st.metric(
                "Held-out Accuracy (synthetic data)",
                f"{intent_info.get('accuracy', 0.0):.2%}",
            )
            st.caption(
                f"Rows (synthetic): {intent_info.get('dataset_rows', 0)} | "
                f"Test split: {intent_info.get('test_rows', 0)}"
            )
            if intent_info.get("classification_report_text"):
                st.text(intent_info["classification_report_text"])

        with col2:
            st.subheader("Slot Suitability Random Forest (synthetic data)")
            st.metric(
                "Held-out Accuracy (synthetic data)",
                f"{slot_info.get('accuracy', 0.0):.2%}",
            )
            st.caption(
                f"Rows (synthetic): {slot_info.get('dataset_rows', 0)} | "
                f"Test split: {slot_info.get('test_rows', 0)} | "
                f"Demonstration ranking model"
            )
            if slot_info.get("classification_report_text"):
                st.text(slot_info["classification_report_text"])


def _render_footer() -> None:
    st.divider()
    st.caption(
        "NOVA — Educational prototype for learning and demonstration. "
        "Not a production medical, financial, or enterprise booking service. "
        "Times are stored in local time; email and SMS notifications are local stubs."
    )


def _render_auth_page() -> None:
    st.header("Sign in or Register")
    tab_login, tab_register = st.tabs(["Sign in", "Register"])
    limiter = LoginRateLimiter(state=st.session_state)

    with tab_login:
        locked, remaining = limiter.is_locked()
        if locked:
            st.error(
                f"Too many failed sign-in attempts. Please wait {remaining} seconds before trying again."
            )

        with st.form("login_form", clear_on_submit=True):
            email = st.text_input("Email", max_chars=config.MAX_EMAIL_LENGTH)
            password = st.text_input(
                "Password",
                type="password",
                max_chars=config.MAX_PASSWORD_LENGTH,
            )
            submitted = st.form_submit_button("Sign in")

        if submitted:
            locked, remaining = limiter.is_locked()
            if locked:
                st.error(
                    f"Sign-in temporarily locked for this session. Try again in {remaining}s."
                )
            else:
                try:
                    user = authenticate_user(email, password)
                    if user is None:
                        now_locked, lock_secs = limiter.record_failure()
                        if now_locked:
                            st.error(
                                f"Invalid credentials. Session locked for {lock_secs} seconds."
                            )
                        else:
                            st.error("Invalid email or password.")
                    else:
                        limiter.reset()
                        st.session_state["current_user"] = user
                        st.session_state.pop("assistant_messages", None)
                        st.session_state.pop("assistant_pending", None)
                        st.session_state["flash_success"] = f"Welcome back, {user['name']}."
                        st.rerun()
                except Exception:
                    st.error("Unable to sign in right now. Please check your input.")

        st.caption("Demo administrator account: admin@nova.local (see README for demo setup).")

    with tab_register:
        with st.form("register_form", clear_on_submit=True):
            reg_name = st.text_input("Full name", max_chars=config.MAX_NAME_LENGTH)
            reg_email = st.text_input("Email", max_chars=config.MAX_EMAIL_LENGTH)
            reg_password = st.text_input(
                "Password (min 8 chars, letters + numbers/symbols)",
                type="password",
                max_chars=config.MAX_PASSWORD_LENGTH,
            )
            reg_confirm = st.text_input(
                "Confirm password",
                type="password",
                max_chars=config.MAX_PASSWORD_LENGTH,
            )
            reg_submitted = st.form_submit_button("Create account")

        if reg_submitted:
            if reg_password != reg_confirm:
                st.error("Passwords do not match.")
            else:
                try:
                    user = create_user(reg_name, reg_email, reg_password)
                    st.session_state["current_user"] = user
                    st.session_state["flash_success"] = (
                        f"Account created for {user['email']}. You are now signed in."
                    )
                    st.rerun()
                except (ValidationError, DuplicateEmailError) as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("Could not create account. Please verify your details.")


def _render_book_page(user: dict[str, Any]) -> None:
    st.header("Book an Appointment")
    services = list_services()
    if not services:
        st.error("No services are currently configured.")
        return

    service_labels = {
        f"{svc['name']} ({svc['duration_minutes']} min)": svc for svc in services
    }
    col_svc, col_date = st.columns(2)
    with col_svc:
        selected_label = st.selectbox("Select service", list(service_labels.keys()))
    selected_service = service_labels[selected_label]

    with col_date:
        default_date = _next_business_day(date.today())
        chosen_date = st.date_input(
            "Select date",
            value=default_date,
            min_value=date.today(),
        )

    if chosen_date.weekday() not in config.BUSINESS_WEEKDAYS:
        st.warning("Appointments are available Monday through Friday (09:00–17:00).")
        return

    try:
        available = get_available_slots(chosen_date, int(selected_service["id"]))
    except BookingError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("Unable to load available slots.")
        return

    if not available:
        st.info("No open slots remain for that date and service. Try another date.")
        return

    top_suggestions = get_top_suggested_slots(available, top_k=3)
    st.subheader("Top 3 Suggested Slots (demonstration ranking on synthetic data)")
    cols = st.columns(len(top_suggestions))
    for idx, slot in enumerate(top_suggestions):
        with cols[idx]:
            st.metric(
                label=slot["label"],
                value=f"{slot['suitability_score']:.0%}",
                help="Demonstration suitability score computed on synthetic data.",
            )
            if st.button(
                f"Book {slot['start_dt'].strftime('%H:%M')}",
                key=f"top_book_{slot['start_time']}",
                width="stretch",
            ):
                _execute_booking(user, selected_service, slot["start_dt"])

    st.subheader("All Available Slots")
    slot_options = {slot["label"]: slot for slot in available}
    chosen_slot_label = st.selectbox("Choose a time slot", list(slot_options.keys()))
    if st.button("Book selected slot", type="primary"):
        _execute_booking(user, selected_service, slot_options[chosen_slot_label]["start_dt"])


def _execute_booking(
    user: dict[str, Any],
    service: dict[str, Any],
    start_dt: datetime,
) -> None:
    try:
        booked = book_appointment(
            user_id=int(user["id"]),
            service_id=int(service["id"]),
            start_dt=start_dt,
        )
        st.success(
            f"Confirmed: {booked['service_name']} on "
            f"{start_dt.strftime('%Y-%m-%d at %H:%M')} (stub email/SMS receipt logged)."
        )
    except (BookingError, SlotUnavailableError) as exc:
        st.error(str(exc))
    except Exception:
        st.error("Booking failed unexpectedly. Please try another slot.")


def _render_my_appointments_page(user: dict[str, Any]) -> None:
    st.header("My Appointments")
    try:
        dashboard = get_user_dashboard_appointments(int(user["id"]))
    except Exception:
        st.error("Unable to load your appointments.")
        return

    st.subheader("Upcoming Appointments")
    upcoming = dashboard["upcoming"]
    if not upcoming:
        st.info("You have no upcoming appointments.")
    else:
        for appt in upcoming:
            col1, col2, col3, col4 = st.columns([3, 3, 2, 2])
            col1.write(str(appt["service_name"]))
            col2.write(str(appt["start_time"]).replace("T", " "))
            col3.write(f"{appt['duration_minutes']} min")
            if col4.button("Cancel", key=f"cancel_own_{appt['id']}"):
                try:
                    cancel_appointment(int(appt["id"]), int(user["id"]))
                    st.session_state["flash_success"] = "Appointment cancelled."
                    st.rerun()
                except (BookingError, AuthorizationError) as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("Could not cancel appointment.")

    st.subheader("Past Appointments")
    if not dashboard["past"]:
        st.caption("No past appointments.")
    else:
        past_df = pd.DataFrame(
            [
                {
                    "Service": row["service_name"],
                    "Start": str(row["start_time"]).replace("T", " "),
                    "Duration (min)": row["duration_minutes"],
                    "Status": row["status"],
                }
                for row in dashboard["past"]
            ]
        )
        st.dataframe(past_df, width="stretch", hide_index=True)

    st.subheader("Cancelled Appointments")
    if not dashboard["cancelled"]:
        st.caption("No cancelled appointments.")
    else:
        cancelled_df = pd.DataFrame(
            [
                {
                    "Service": row["service_name"],
                    "Start": str(row["start_time"]).replace("T", " "),
                    "Duration (min)": row["duration_minutes"],
                    "Status": row["status"],
                }
                for row in dashboard["cancelled"]
            ]
        )
        st.dataframe(cancelled_df, width="stretch", hide_index=True)


def _handle_assistant_prompt(user: dict[str, Any], prompt_text: str) -> dict[str, Any]:
    """Run intent classifier + regex parser and build a safe assistant response payload."""
    prediction = predict_intent(prompt_text)
    parsed = parse_booking_text(prompt_text)
    intent = prediction.intent

    # If user explicitly supplied both date and time plus a service, treat ambiguous intent gracefully
    if intent == "other" and parsed.target_date and parsed.target_time:
        intent = "book"

    if intent == "greeting":
        return {
            "reply": (
                "Hello! I am NOVA (demo assistant). You can ask me to book an appointment "
                "(e.g. 'Book a checkup next Tuesday at 3pm'), check availability, view your "
                "appointments, or cancel a booking."
            ),
            "intent": intent,
            "confidence": prediction.confidence,
        }

    if intent == "view_appointments":
        dash = get_user_dashboard_appointments(int(user["id"]))
        upcoming = dash["upcoming"]
        if not upcoming:
            msg = f"You have 0 upcoming appointments and {len(dash['past'])} past appointments."
        else:
            lines = [
                f"- {a['service_name']} on {str(a['start_time']).replace('T', ' ')}"
                for a in upcoming[:5]
            ]
            msg = "Your upcoming appointments:\n" + "\n".join(lines)
        return {"reply": msg, "intent": intent, "confidence": prediction.confidence}

    if intent == "cancel":
        dash = get_user_dashboard_appointments(int(user["id"]))
        upcoming = dash["upcoming"]
        if not upcoming:
            return {
                "reply": "You have no upcoming booked appointments to cancel.",
                "intent": intent,
                "confidence": prediction.confidence,
            }
        return {
            "reply": "Select which upcoming appointment you want to cancel and confirm below:",
            "intent": intent,
            "confidence": prediction.confidence,
            "pending_action": {
                "type": "cancel",
                "appointments": upcoming[:5],
            },
        }

    if intent == "check_availability":
        if parsed.target_date is None:
            return {
                "reply": "Which date would you like me to check availability for? (e.g., tomorrow, next Tuesday, or YYYY-MM-DD)",
                "intent": intent,
                "confidence": prediction.confidence,
            }
        service_name = parsed.service_name or "Consultation"
        service = get_service_by_name(service_name)
        assert service is not None
        slots = get_available_slots(parsed.target_date, int(service["id"]))
        if not slots:
            return {
                "reply": f"There are no available {service['name']} slots on {parsed.target_date.isoformat()}.",
                "intent": intent,
                "confidence": prediction.confidence,
            }
        top3 = get_top_suggested_slots(slots, top_k=3)
        summary = ", ".join(f"{s['label']} (score {s['suitability_score']:.0%})" for s in top3)
        return {
            "reply": (
                f"For {service['name']} on {parsed.target_date.isoformat()}, "
                f"there are {len(slots)} open slots. Top suggested (synthetic score): {summary}."
            ),
            "intent": intent,
            "confidence": prediction.confidence,
        }

    if intent == "book":
        missing: list[str] = []
        if parsed.target_date is None:
            missing.append("date (e.g., tomorrow, next Tuesday, or 2026-12-22)")
        if parsed.target_time is None:
            missing.append("time (e.g., 3pm, 15:00)")
        if missing:
            return {
                "reply": (
                    "I can help book that, but I need the missing "
                    + " and ".join(missing)
                    + ". Please specify so I don't guess."
                ),
                "intent": intent,
                "confidence": prediction.confidence,
            }

        service_name = parsed.service_name
        services = list_services()
        chosen_service = (
            get_service_by_name(service_name) if service_name else services[0]
        )
        assert chosen_service is not None
        assert parsed.target_date is not None and parsed.target_time is not None

        candidate_dt = datetime.combine(parsed.target_date, parsed.target_time)
        available = get_available_slots(parsed.target_date, int(chosen_service["id"]))
        matching = [s for s in available if s["start_dt"] == candidate_dt]

        if matching:
            return {
                "reply": (
                    f"I found an open {chosen_service['name']} slot on "
                    f"{candidate_dt.strftime('%Y-%m-%d at %H:%M')}. "
                    "Please review and click Confirm Booking below."
                ),
                "intent": intent,
                "confidence": prediction.confidence,
                "pending_action": {
                    "type": "book",
                    "service_id": int(chosen_service["id"]),
                    "service_name": chosen_service["name"],
                    "start_time": candidate_dt.isoformat(),
                    "needs_service_choice": service_name is None,
                },
            }

        top3 = get_top_suggested_slots(available, top_k=3)
        if top3:
            return {
                "reply": (
                    f"{candidate_dt.strftime('%Y-%m-%d at %H:%M')} is unavailable "
                    f"for {chosen_service['name']}. Here are the top suggested open slots "
                    "on that day (ranked on synthetic data):"
                ),
                "intent": intent,
                "confidence": prediction.confidence,
                "pending_action": {
                    "type": "suggest_alternatives",
                    "service_id": int(chosen_service["id"]),
                    "service_name": chosen_service["name"],
                    "slots": [
                        {"label": s["label"], "start_time": s["start_time"], "score": s["suitability_score"]}
                        for s in top3
                    ],
                },
            }

        return {
            "reply": (
                f"No slots are available on {parsed.target_date.isoformat()} "
                "(remember business hours are Mon–Fri, 09:00–17:00). Please choose another date."
            ),
            "intent": intent,
            "confidence": prediction.confidence,
        }

    return {
        "reply": (
            "I'm an educational appointment booking assistant. Try asking me to "
            "'Book a checkup next Tuesday at 3pm', 'Check availability tomorrow', or 'Show my appointments'."
        ),
        "intent": intent,
        "confidence": prediction.confidence,
    }


def _render_ai_assistant_page(user: dict[str, Any]) -> None:
    st.header("AI Assistant (Demo)")
    st.caption(
        "Type a request like 'Book a checkup next Tuesday at 3pm'. "
        "NOVA never books or cancels without your explicit confirmation click."
    )

    if "assistant_messages" not in st.session_state:
        st.session_state["assistant_messages"] = []

    for msg in st.session_state["assistant_messages"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    with st.form("assistant_chat_form", clear_on_submit=True):
        user_prompt = st.text_input(
            "Ask NOVA",
            placeholder="e.g., Book a checkup next Tuesday at 3pm",
            max_chars=config.MAX_CHAT_INPUT_LENGTH,
        )
        send_clicked = st.form_submit_button("Send")

    if send_clicked:
        try:
            cleaned = validate_text_length(
                user_prompt,
                config.MAX_CHAT_INPUT_LENGTH,
                "Message",
            )
            st.session_state["assistant_messages"].append(
                {"role": "user", "content": cleaned}
            )
            result = _handle_assistant_prompt(user, cleaned)
            meta = (
                f"Detected intent: {result['intent']} "
                f"(confidence {result['confidence']:.0%} on synthetic model)"
            )
            st.session_state["assistant_messages"].append(
                {"role": "assistant", "content": result["reply"], "meta": meta}
            )
            st.session_state["assistant_pending"] = result.get("pending_action")
            st.rerun()
        except ValidationError as exc:
            st.error(str(exc))
        except Exception:
            st.error("The assistant encountered an error processing your message.")

    pending = st.session_state.get("assistant_pending")
    if not pending:
        return

    st.divider()
    if pending["type"] == "book":
        st.subheader("Confirmation Required")
        services = list_services()
        chosen_service_id = pending["service_id"]
        chosen_service_name = pending["service_name"]
        if pending.get("needs_service_choice"):
            svc_map = {f"{s['name']} ({s['duration_minutes']} min)": s for s in services}
            picked = st.selectbox(
                "No service was specified — confirm service type:",
                list(svc_map.keys()),
            )
            chosen_service_id = int(svc_map[picked]["id"])
            chosen_service_name = str(svc_map[picked]["name"])

        start_dt = datetime.fromisoformat(pending["start_time"])
        st.write(
            f"Proposed booking: **{chosen_service_name}** on "
            f"**{start_dt.strftime('%Y-%m-%d at %H:%M')}**"
        )
        c1, c2 = st.columns(2)
        if c1.button("Confirm booking", type="primary"):
            try:
                booked = book_appointment(int(user["id"]), chosen_service_id, start_dt)
                st.session_state.pop("assistant_pending", None)
                st.session_state["assistant_messages"].append(
                    {
                        "role": "assistant",
                        "content": (
                            f"Booked {booked['service_name']} for "
                            f"{start_dt.strftime('%Y-%m-%d at %H:%M')}."
                        ),
                    }
                )
                st.session_state["flash_success"] = "Appointment confirmed!"
                st.rerun()
            except (BookingError, SlotUnavailableError) as exc:
                st.error(str(exc))
            except Exception:
                st.error("Could not complete booking.")
        if c2.button("Discard"):
            st.session_state.pop("assistant_pending", None)
            st.rerun()

    elif pending["type"] == "suggest_alternatives":
        st.subheader("Confirm an Alternative Slot")
        for idx, slot in enumerate(pending["slots"]):
            col_a, col_b = st.columns([3, 1])
            start_dt = datetime.fromisoformat(slot["start_time"])
            col_a.write(
                f"{pending['service_name']} — {start_dt.strftime('%Y-%m-%d')} "
                f"{slot['label']} (synthetic score: {slot['score']:.0%})"
            )
            if col_b.button("Confirm", key=f"alt_confirm_{idx}"):
                try:
                    book_appointment(
                        int(user["id"]),
                        int(pending["service_id"]),
                        start_dt,
                    )
                    st.session_state.pop("assistant_pending", None)
                    st.session_state["flash_success"] = "Alternative slot confirmed!"
                    st.rerun()
                except (BookingError, SlotUnavailableError) as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("Could not complete booking.")

    elif pending["type"] == "cancel":
        st.subheader("Confirm Cancellation")
        for appt in pending["appointments"]:
            col_a, col_b = st.columns([3, 1])
            col_a.write(
                f"{appt['service_name']} — {str(appt['start_time']).replace('T', ' ')}"
            )
            if col_b.button("Confirm cancel", key=f"ai_cancel_{appt['id']}"):
                try:
                    cancel_appointment(int(appt["id"]), int(user["id"]))
                    st.session_state.pop("assistant_pending", None)
                    st.session_state["flash_success"] = "Appointment cancelled."
                    st.rerun()
                except (BookingError, AuthorizationError) as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("Could not cancel appointment.")


def _render_admin_page(user: dict[str, Any]) -> None:
    if user.get("role") != "admin":
        st.error("Access denied: administrator role required.")
        return

    st.header("Admin Dashboard")
    try:
        users = admin_list_users(int(user["id"]))
        appointments = admin_list_appointments(int(user["id"]))
        counts = admin_get_counts(int(user["id"]))
    except AuthorizationError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("Unable to load administrative records.")
        return

    by_status = counts.get("by_status", {})
    by_service = counts.get("by_service", {})

    c1, c2, c3 = st.columns(3)
    c1.metric("Registered Users", len(users))
    c2.metric("Booked Appointments", by_status.get("booked", 0))
    c3.metric("Cancelled Appointments", by_status.get("cancelled", 0))

    st.subheader("Counts by Service")
    svc_df = pd.DataFrame(
        [{"Service": k, "Appointments": v} for k, v in by_service.items()]
    )
    st.dataframe(svc_df, width="stretch", hide_index=True)

    st.subheader("All Users")
    users_df = pd.DataFrame(
        [
            {
                "ID": u["id"],
                "Name": u["name"],
                "Email": u["email"],
                "Role": u["role"],
                "Created": str(u["created_at"]).replace("T", " "),
            }
            for u in users
        ]
    )
    st.dataframe(users_df, width="stretch", hide_index=True)

    st.subheader("All Appointments")
    if not appointments:
        st.info("No appointments exist yet.")
        return

    appt_df = pd.DataFrame(
        [
            {
                "ID": a["id"],
                "User": a["user_name"],
                "Email": a["user_email"],
                "Service": a["service_name"],
                "Start": str(a["start_time"]).replace("T", " "),
                "Status": a["status"],
            }
            for a in appointments
        ]
    )
    st.dataframe(appt_df, width="stretch", hide_index=True)

    active_appts = [a for a in appointments if a["status"] == "booked"]
    if active_appts:
        st.subheader("Cancel Any Active Appointment")
        options = {
            f"#{a['id']} — {a['user_email']} — {a['service_name']} ({str(a['start_time']).replace('T', ' ')})": a["id"]
            for a in active_appts
        }
        chosen = st.selectbox("Select appointment to cancel", list(options.keys()))
        if st.button("Cancel selected appointment", type="primary"):
            try:
                cancel_appointment(int(options[chosen]), int(user["id"]))
                st.session_state["flash_success"] = "Appointment cancelled by administrator."
                st.rerun()
            except (BookingError, AuthorizationError) as exc:
                st.error(str(exc))
            except Exception:
                st.error("Unable to cancel appointment.")


def main() -> None:
    """Run the NOVA Streamlit application."""
    st.set_page_config(
        page_title=f"{config.APP_NAME} — {config.APP_SUBTITLE}",
        page_icon="📅",
        layout="wide",
    )

    metrics = _bootstrap_app()
    st.title(f"{config.APP_NAME}: {config.APP_SUBTITLE}")
    _render_banner_and_warnings()

    user = st.session_state.get("current_user")

    with st.sidebar:
        st.header("Navigation")
        if user is None:
            page = st.radio("Go to", ["Sign in / Register"])
        else:
            st.write(f"Signed in as: **{user['name']}**")
            st.caption(f"Role: {user['role']}")
            pages = ["Book appointment", "My appointments", "AI assistant"]
            if user.get("role") == "admin":
                pages.append("Admin")
            page = st.radio("Go to", pages)
            if st.button("Sign out", width="stretch"):
                st.session_state.pop("current_user", None)
                st.session_state.pop("assistant_messages", None)
                st.session_state.pop("assistant_pending", None)
                st.rerun()

    if user is None:
        _render_auth_page()
    elif page == "Book appointment":
        _render_book_page(user)
    elif page == "My appointments":
        _render_my_appointments_page(user)
    elif page == "AI assistant":
        _render_ai_assistant_page(user)
    elif page == "Admin":
        _render_admin_page(user)

    _render_model_details(metrics)
    _render_footer()


if __name__ == "__main__":
    main()
