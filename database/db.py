"""
db.py — PostgreSQL (Supabase) with connection pooling

Fix: Uses psycopg2 ThreadedConnectionPool so connections are reused
     instead of opened/closed on every query (was the #1 slowness cause).
"""

import os
import hashlib
import secrets
from contextlib import contextmanager
from datetime import datetime, timedelta

import psycopg2
import psycopg2.extras
from psycopg2 import pool
import streamlit as st

# ── Connection pool (created once, reused forever) ────────────────────────────
_pool: pool.ThreadedConnectionPool | None = None

def _get_url() -> str:
    try:
        return st.secrets["database"]["url"]
    except Exception:
        url = os.getenv("DATABASE_URL", "")
        if not url:
            raise RuntimeError("No DATABASE_URL found in secrets or environment.")
        return url


def _get_pool() -> pool.ThreadedConnectionPool:
    global _pool
    if _pool is None or _pool.closed:
        _pool = pool.ThreadedConnectionPool(
            minconn=1,
            maxconn=5,      # free Supabase allows up to 60 connections
            dsn=_get_url(),
        )
    return _pool


@contextmanager
def get_db():
    """Get a connection from the pool, return it after use."""
    p = _get_pool()
    conn = p.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        p.putconn(conn)


def init_db():
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT NOW()
                )
            ''')
            cur.execute('''
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT,
                    created_at TIMESTAMP DEFAULT NOW()
                )
            ''')
            cur.execute('''
                CREATE TABLE IF NOT EXISTS messages (
                    id SERIAL PRIMARY KEY,
                    session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT,
                    content TEXT,
                    created_at TIMESTAMP DEFAULT NOW()
                )
            ''')


# ─────────────────────────────────────────────────────────────────────────────
# Auth
# ─────────────────────────────────────────────────────────────────────────────

def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    if salt is None:
        salt = secrets.token_hex(16)
    h = hashlib.sha256((salt + password).encode()).hexdigest()
    return f"{salt}${h}", salt


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, _ = stored_hash.split("$", 1)
        expected, _ = _hash_password(password, salt)
        return secrets.compare_digest(expected, stored_hash)
    except Exception:
        return False


def create_user(username: str, email: str, password: str) -> tuple[bool, str]:
    username = username.strip()
    email    = email.strip().lower()

    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if "@" not in email:
        return False, "Please enter a valid email address."

    password_hash, _ = _hash_password(password)
    user_id = secrets.token_hex(16)

    try:
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO users (id, username, email, password_hash) VALUES (%s, %s, %s, %s)",
                    (user_id, username, email, password_hash),
                )
        return True, "Account created successfully!"
    except psycopg2.errors.UniqueViolation as e:
        msg = str(e)
        if "username" in msg:
            return False, "Username already taken."
        if "email" in msg:
            return False, "An account with this email already exists."
        return False, "Could not create account."
    except Exception as e:
        return False, f"Error: {e}"


def login_user(username_or_email: str, password: str) -> tuple[bool, str, dict | None]:
    value = username_or_email.strip()
    try:
        with get_db() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    "SELECT id, username, email, password_hash FROM users WHERE username=%s OR email=%s",
                    (value, value.lower()),
                )
                row = cur.fetchone()
    except Exception as e:
        return False, f"Database error: {e}", None

    if not row:
        return False, "No account found with that username or email.", None
    if not _verify_password(password, row["password_hash"]):
        return False, "Incorrect password.", None

    return True, f"Welcome back, {row['username']}!", {
        "id": row["id"], "username": row["username"], "email": row["email"]
    }


# ─────────────────────────────────────────────────────────────────────────────
# Sessions
# ─────────────────────────────────────────────────────────────────────────────

def get_all_sessions(user_id: str) -> list[tuple]:
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, title, created_at FROM sessions WHERE user_id=%s ORDER BY created_at DESC",
                (user_id,),
            )
            return cur.fetchall()


def get_sessions_grouped(user_id: str) -> dict[str, list[tuple]]:
    rows = get_all_sessions(user_id)
    now       = datetime.utcnow()
    today     = now.date()
    yesterday = today - timedelta(days=1)
    week_ago  = today - timedelta(days=7)

    groups: dict[str, list] = {
        "Today": [], "Yesterday": [], "Previous 7 Days": [], "Older": [],
    }

    for row in rows:
        sid, title, created_at = row
        dt = created_at.date() if hasattr(created_at, "date") else today
        item = (sid, title or "New Chat")
        if dt == today:
            groups["Today"].append(item)
        elif dt == yesterday:
            groups["Yesterday"].append(item)
        elif dt >= week_ago:
            groups["Previous 7 Days"].append(item)
        else:
            groups["Older"].append(item)

    return groups


def create_session(session_id: str, user_id: str, title: str = "New Chat"):
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO sessions (id, user_id, title) VALUES (%s, %s, %s) ON CONFLICT (id) DO NOTHING",
                (session_id, user_id, title),
            )


def update_session_title(session_id: str, title: str):
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE sessions SET title=%s WHERE id=%s", (title, session_id))


def rename_session(session_id: str, new_title: str):
    update_session_title(session_id, new_title)


def delete_session(session_id: str):
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM sessions WHERE id=%s", (session_id,))


# ─────────────────────────────────────────────────────────────────────────────
# Messages
# ─────────────────────────────────────────────────────────────────────────────

CONTEXT_WINDOW = 20

def load_messages(session_id: str) -> list[dict]:
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT role, content FROM messages WHERE session_id=%s ORDER BY id ASC",
                (session_id,),
            )
            return [{"role": r[0], "content": r[1]} for r in cur.fetchall()]


def load_context_window(session_id: str) -> list[dict]:
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content FROM messages
                    WHERE session_id = %s
                    ORDER BY id DESC LIMIT %s
                ) sub ORDER BY id ASC
                """,
                (session_id, CONTEXT_WINDOW),
            )
            return [{"role": r[0], "content": r[1]} for r in cur.fetchall()]


def save_message(session_id: str, role: str, content: str):
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO messages (session_id, role, content) VALUES (%s, %s, %s)",
                (session_id, role, content),
            )
