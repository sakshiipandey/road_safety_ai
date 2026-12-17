"""Page 13: User Management, RBAC & Data Privacy Controls."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.services import road_service
from config import settings
from frontend.components.ui_components import render_disclaimer


def render() -> None:
    st.markdown("## User Management, Security & Privacy Controls")
    st.caption("Manage RBAC roles (`public`, `analyst`, `admin`) and review data retention & privacy safeguards.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="rg-panel">
                <h4>Privacy & Retention Policy</h4>
                <ul>
                    <li><strong>Voice Audio Retention:</strong> <code>{settings.VOICE_RETENTION_SECONDS} seconds</code> (in-memory transcription only; raw audio never written to disk).</li>
                    <li><strong>Image Metadata:</strong> All uploaded photos are re-encoded to strip EXIF camera/GPS metadata.</li>
                    <li><strong>GPS Consent:</strong> Citizen complaint coordinates are stored only when explicit consent is checked.</li>
                    <li><strong>API Keys:</strong> Secrets (<code>SARVAM_API_KEY</code>, <code>ROADGUARD_SECRET_KEY</code>) are server-side env vars only.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="rg-panel">
                <h4>Security Architecture</h4>
                <ul>
                    <li><strong>Authentication:</strong> HS256 JWT tokens + <code>bcrypt</code> password hashing.</li>
                    <li><strong>Access Control:</strong> Role-based guards on hazard verification, complaint lifecycle, segment creation, document OCR, and user management.</li>
                    <li><strong>Abuse Protection:</strong> Pydantic input sanitization + sliding-window API rate limiting.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    user = st.session_state.get("auth_user")
    if not user or user["role"] != "admin":
        st.warning("Sign in as **Administrator** (`admin` / `Admin@RoadGuard1!`) in the sidebar to view and manage user accounts.")
        return

    users = road_service.list_users_safe()
    st.markdown("### Registered Platform Accounts")
    st.dataframe(pd.DataFrame(users), use_container_width=True, hide_index=True)

    with st.form("admin_user_role_form"):
        uid = st.selectbox(
            "Select User",
            [u["id"] for u in users],
            format_func=lambda x: next((f"#{u['id']} {u['username']} ({u['role']})" for u in users if u["id"] == x), str(x)),
        )
        new_role = st.selectbox("Assign Role", ["public", "analyst", "admin"])
        active = st.checkbox("Account Active", value=True)
        if st.form_submit_button("Update User Role & Status", use_container_width=True):
            updated = road_service.update_user_role(uid, new_role, active)
            if updated:
                st.success(f"Updated `{updated['username']}` -> role `{updated['role']}`, active={bool(updated['is_active'])}.")
                st.rerun()

    render_disclaimer("Password hashes are never exposed via API responses or administration tables.")
