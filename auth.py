"""
auth.py — Login / Signup UI for Nova AI
Renders a full-screen auth page when user is not logged in.
Call show_auth_page() and check st.session_state.logged_in before rendering the main app.
"""

import streamlit as st
from database.db import create_user, login_user

AUTH_CSS = """
<style>
/* ── Auth page wrapper ── */
.auth-wrapper {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 80vh;
    padding: 2rem 1rem;
}

/* ── Card ── */
.auth-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 20px;
    padding: 2.5rem 2rem;
    width: 100%;
    max-width: 420px;
    box-shadow: 0 24px 64px rgba(0,0,0,0.4);
}

/* ── Logo row ── */
.auth-logo {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    margin-bottom: 0.4rem;
}
.auth-logo-icon {
    width: 40px; height: 40px;
    border-radius: 12px;
    background: linear-gradient(135deg, #5b8fff, #a78bfa);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem; color: #fff;
}
.auth-logo-name {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: #f0f2f8;
}
.auth-tagline {
    text-align: center;
    font-size: 0.8rem;
    color: rgba(255,255,255,0.35);
    margin-bottom: 2rem;
}

/* ── Tabs ── */
.auth-tabs {
    display: flex;
    background: rgba(255,255,255,0.04);
    border-radius: 10px;
    padding: 4px;
    margin-bottom: 1.6rem;
    gap: 4px;
}
.auth-tab {
    flex: 1;
    text-align: center;
    padding: 0.45rem;
    border-radius: 7px;
    font-size: 0.84rem;
    font-weight: 500;
    cursor: pointer;
    color: rgba(255,255,255,0.4);
    transition: all 0.15s;
}
.auth-tab.active {
    background: rgba(91,143,255,0.18);
    color: #a0bcff;
    border: 1px solid rgba(91,143,255,0.25);
}

/* ── Input fields ── */
.auth-card .stTextInput > label { display: none !important; }
.auth-card .stTextInput input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #e8eaf0 !important;
    font-size: 0.88rem !important;
    padding: 0.65rem 0.9rem !important;
}
.auth-card .stTextInput input:focus {
    border-color: rgba(91,143,255,0.5) !important;
    box-shadow: 0 0 0 3px rgba(91,143,255,0.1) !important;
}
.auth-card .stTextInput input::placeholder { color: rgba(255,255,255,0.25) !important; }

/* ── Submit button ── */
.auth-card .stButton > button {
    background: linear-gradient(135deg, #5b8fff, #a78bfa) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    padding: 0.65rem !important;
    width: 100% !important;
    margin-top: 0.4rem !important;
    transition: opacity 0.15s !important;
}
.auth-card .stButton > button:hover { opacity: 0.88 !important; }

/* ── Divider text ── */
.auth-divider {
    text-align: center;
    font-size: 0.72rem;
    color: rgba(255,255,255,0.2);
    margin: 1.2rem 0 0.5rem;
}
.auth-footer {
    text-align: center;
    font-size: 0.75rem;
    color: rgba(255,255,255,0.25);
    margin-top: 1.4rem;
}
</style>
"""


def show_auth_page():
    """
    Render the login/signup page.
    Sets st.session_state.logged_in = True and st.session_state.user on success.
    """
    st.markdown(AUTH_CSS, unsafe_allow_html=True)

    # Hide sidebar on auth page
    st.markdown("""
    <style>
    [data-testid="stSidebar"] { display: none !important; }
    [data-testid="collapsedControl"] { display: none !important; }
    .block-container { max-width: 480px !important; padding-top: 3rem !important; }
    </style>
    """, unsafe_allow_html=True)

    # ── Logo ──
    st.markdown("""
    <div class="auth-logo" style="margin-top:1rem">
      <div class="auth-logo-icon">✦</div>
      <span class="auth-logo-name">Nova AI</span>
    </div>
    <div class="auth-tagline">Your multimodal AI assistant</div>
    """, unsafe_allow_html=True)

    # ── Tab state ──
    if "auth_tab" not in st.session_state:
        st.session_state.auth_tab = "login"

    col_login, col_signup = st.columns(2)
    with col_login:
        if st.button("Sign In", use_container_width=True,
                     type="primary" if st.session_state.auth_tab == "login" else "secondary",
                     key="tab_login"):
            st.session_state.auth_tab = "login"
            st.rerun()
    with col_signup:
        if st.button("Create Account", use_container_width=True,
                     type="primary" if st.session_state.auth_tab == "signup" else "secondary",
                     key="tab_signup"):
            st.session_state.auth_tab = "signup"
            st.rerun()

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    # ── Login form ──
    if st.session_state.auth_tab == "login":
        with st.container(border=True):
            st.markdown("##### Sign in to your account")
            username_or_email = st.text_input("Username or Email", placeholder="Username or email", key="login_id")
            password          = st.text_input("Password", type="password", placeholder="Password", key="login_pw")

            if st.button("Sign In →", use_container_width=True, key="btn_login"):
                if not username_or_email or not password:
                    st.error("Please fill in all fields.")
                else:
                    ok, msg, user = login_user(username_or_email, password)
                    if ok:
                        st.session_state.logged_in = True
                        st.session_state.user      = user
                        st.session_state.pop("auth_tab", None)
                        st.rerun()
                    else:
                        st.error(msg)

    # ── Signup form ──
    else:
        with st.container(border=True):
            st.markdown("##### Create your account")
            new_username = st.text_input("Username", placeholder="Choose a username", key="reg_username")
            new_email    = st.text_input("Email", placeholder="your@email.com", key="reg_email")
            new_password = st.text_input("Password", type="password", placeholder="Min. 6 characters", key="reg_pw")
            confirm_pw   = st.text_input("Confirm Password", type="password", placeholder="Repeat password", key="reg_pw2")

            if st.button("Create Account →", use_container_width=True, key="btn_signup"):
                if not all([new_username, new_email, new_password, confirm_pw]):
                    st.error("Please fill in all fields.")
                elif new_password != confirm_pw:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = create_user(new_username, new_email, new_password)
                    if ok:
                        st.success(f"✅ {msg} Please sign in.")
                        st.session_state.auth_tab = "login"
                        st.rerun()
                    else:
                        st.error(msg)

    st.markdown("""
    <div class="auth-footer">
        Nova AI · Powered by Gemini 2.5 Flash
    </div>
    """, unsafe_allow_html=True)


def is_logged_in() -> bool:
    return st.session_state.get("logged_in", False)


def get_current_user() -> dict:
    return st.session_state.get("user", {})


def logout():
    for key in ["logged_in", "user", "current_chat"]:
        st.session_state.pop(key, None)
