"""
Nova AI — Multimodal RAG Assistant
Fixes: ChatGPT-style sidebar, + dropdown for uploads, lazy KB load, fast startup
"""

import os, sys, uuid
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Nova AI", page_icon="✦", layout="wide", initial_sidebar_state="expanded")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from dotenv import load_dotenv
load_dotenv()

from database.db import (
    create_session, delete_session, get_all_sessions, get_sessions_grouped,
    init_db, load_messages, load_context_window,
    save_message, update_session_title, rename_session,
)
from services.image_service import (
    generate_image_summary, SUPPORTED_FORMATS as IMAGE_FORMATS, MIME_MAP,
)
from services.voice_service import transcribe_audio, is_voice_available
from services.gemini_service import stream_gemini_response, stream_with_image
from auth import show_auth_page, is_logged_in, get_current_user, logout

init_db()

# ── Auth gate — show login page if not logged in ──
if not is_logged_in():
    show_auth_page()
    st.stop()

current_user = get_current_user()
current_user_id = current_user["id"]

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Syne:wght@600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',system-ui,sans-serif!important}
.stApp{background:#0d0f17!important;color:#e8eaf0}
#MainMenu,footer,[data-testid="stDecoration"],[data-testid="stStatusWidget"],[data-testid="stToolbar"]{display:none!important}
[data-testid="stHeader"]{visibility:visible!important;background:transparent!important;border:none!important;box-shadow:none!important}
[data-testid="stSidebar"][aria-expanded="true"]~[data-testid="stAppViewContainer"] [data-testid="stHeader"]{height:0!important;overflow:visible!important}
[data-testid="stSidebar"][aria-expanded="false"]~[data-testid="stAppViewContainer"] [data-testid="stHeader"]{visibility:visible!important;height:auto!important;min-height:2.875rem!important}
[data-testid="stSidebarCollapseButton"],[data-testid="collapsedControl"]{visibility:visible!important;opacity:1!important;z-index:1001!important}
[data-testid="stSidebarCollapseButton"] button,[data-testid="collapsedControl"] button{background:rgba(255,255,255,.06)!important;border:1px solid rgba(255,255,255,.1)!important;border-radius:10px!important;color:rgba(255,255,255,.6)!important}

/* ── Sidebar ── */
[data-testid="stSidebar"]{background:#111318!important;border-right:1px solid rgba(255,255,255,.05)!important;min-width:260px!important;max-width:280px!important;z-index:250!important}
[data-testid="stSidebar"]>.stVerticalBlock{padding:0!important}

/* Sidebar buttons — clean */
[data-testid="stSidebar"] .stButton>button{
  background:transparent!important;border:none!important;border-radius:8px!important;
  color:rgba(255,255,255,.65)!important;font-size:.82rem!important;text-align:left!important;
  width:100%!important;padding:.42rem .7rem!important;transition:background .12s!important;
  white-space:nowrap!important;overflow:hidden!important;text-overflow:ellipsis!important;
}
[data-testid="stSidebar"] .stButton>button:hover{background:rgba(255,255,255,.07)!important;color:#f0f2f8!important}
[data-testid="stSidebar"] .stButton>button.active-chat{background:rgba(255,255,255,.1)!important;color:#fff!important}

/* New chat button */
.new-chat-btn button{
  background:transparent!important;border:1px solid rgba(255,255,255,.12)!important;
  border-radius:10px!important;color:rgba(255,255,255,.75)!important;font-size:.84rem!important;
  padding:.5rem .8rem!important;text-align:left!important;gap:6px!important;
}
.new-chat-btn button:hover{background:rgba(255,255,255,.07)!important;border-color:rgba(255,255,255,.2)!important}

/* Group labels */
.chat-group-label{
  font-size:.65rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;
  color:rgba(255,255,255,.3);padding:.7rem .8rem .25rem;
}

/* Active chat highlight */
.chat-item-active button{background:rgba(255,255,255,.09)!important;color:#fff!important}

/* Icon buttons (delete/rename) */
.icon-btn button{
  background:transparent!important;border:none!important;border-radius:6px!important;
  color:rgba(255,255,255,.3)!important;font-size:.75rem!important;padding:.2rem .35rem!important;
  min-width:unset!important;
}
.icon-btn button:hover{background:rgba(255,255,255,.08)!important;color:rgba(255,255,255,.7)!important}

/* Settings panel */
.settings-section{padding:.5rem .8rem 1rem;border-top:1px solid rgba(255,255,255,.06);margin-top:.5rem}
.settings-title{font-size:.7rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:rgba(255,255,255,.35);margin-bottom:.6rem}

/* ── Main area ── */
.block-container{max-width:50rem!important;margin:0 auto!important;padding:1rem 1.25rem 8rem!important}

/* ── Chat messages ── */
[data-testid="stChatMessage"]{background:transparent!important;border:none!important;padding:.3rem 0!important}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]){flex-direction:row!important}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]){flex-direction:row-reverse!important}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stChatMessageContent"]{
  background:rgba(255,255,255,.04)!important;border:1px solid rgba(255,255,255,.07)!important;
  border-radius:16px 16px 16px 4px!important;padding:.75rem 1rem!important;
  max-width:88%;color:#d8dbe8!important;font-size:.9rem!important;line-height:1.65!important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"]{
  background:rgba(91,143,255,.13)!important;border:1px solid rgba(91,143,255,.2)!important;
  border-radius:16px 16px 4px 16px!important;padding:.75rem 1rem!important;
  max-width:88%;color:#d4e4ff!important;font-size:.9rem!important;line-height:1.65!important;
}
[data-testid="chatAvatarIcon-assistant"]{background:linear-gradient(135deg,#5b8fff,#a78bfa)!important;border-radius:10px!important}
[data-testid="chatAvatarIcon-user"]{background:rgba(255,255,255,.08)!important;border:1px solid rgba(255,255,255,.1)!important;border-radius:10px!important}

/* ── Bottom input bar ── */
[data-testid="stBottomBlockContainer"]{
  position:sticky!important;bottom:0!important;width:100%!important;z-index:20!important;
  background:linear-gradient(180deg,transparent 0%,#0d0f17 30%)!important;
  padding:.5rem 1rem 1.2rem!important;
}
[data-testid="stBottomBlockContainer"]>div{max-width:50rem!important;margin:0 auto!important}
.stChatInputContainer{background:rgba(255,255,255,.05)!important;border:1px solid rgba(255,255,255,.1)!important;border-radius:14px!important;box-shadow:0 8px 32px rgba(0,0,0,.4)!important}
.stChatInputContainer:focus-within{border-color:rgba(91,143,255,.4)!important}
.stChatInputContainer textarea{background:transparent!important;color:#e8eaf0!important;font-size:.9rem!important}
.stChatInputContainer textarea::placeholder{color:rgba(255,255,255,.25)!important}
.stChatInputContainer button[data-testid="baseButton-primary"]{background:linear-gradient(135deg,#5b8fff,#a78bfa)!important;border:none!important;border-radius:10px!important}

/* ── Upload dropdown ── */
.upload-dropdown{position:relative;display:inline-block;width:100%}
.upload-menu{
  display:none;position:absolute;bottom:110%;left:0;
  background:#1a1d27;border:1px solid rgba(255,255,255,.12);border-radius:12px;
  padding:.4rem;min-width:180px;z-index:999;
  box-shadow:0 8px 32px rgba(0,0,0,.5);
}
.upload-menu.open{display:block}
.upload-menu-item{
  display:flex;align-items:center;gap:.5rem;padding:.5rem .7rem;border-radius:8px;
  color:rgba(255,255,255,.75);font-size:.84rem;cursor:pointer;transition:background .12s;
}
.upload-menu-item:hover{background:rgba(255,255,255,.08);color:#fff}
.upload-menu-item span.icon{font-size:1rem;width:1.2rem;text-align:center}

/* ── Misc ── */
.nova-empty{text-align:center;padding:4rem 1rem 2rem;color:rgba(255,255,255,.3)}
.nova-empty h3{font-size:1.05rem;font-weight:500;color:rgba(255,255,255,.45);margin:.6rem 0 .3rem}
.nova-empty p{font-size:.82rem;color:rgba(255,255,255,.22)}
.citation-box{background:rgba(91,143,255,.07);border:1px solid rgba(91,143,255,.18);border-radius:10px;padding:.55rem .8rem;margin-top:.4rem;font-size:.78rem;color:rgba(200,210,255,.75)}
.kb-badge{font-size:.75rem;padding:.35rem .6rem;border-radius:7px;margin:.2rem 0;display:flex;align-items:center;gap:.4rem}
.kb-badge-pdf{background:rgba(52,211,153,.08);border:1px solid rgba(52,211,153,.2);color:#6ee7b7}
.kb-badge-img{background:rgba(147,112,255,.08);border:1px solid rgba(147,112,255,.2);color:#c4b5fd}
.stSpinner>div{border-top-color:#5b8fff!important}
pre{background:rgba(0,0,0,.3)!important;border:1px solid rgba(255,255,255,.08)!important;border-radius:8px!important}
[data-testid="stBottomBlockContainer"] .stButton>button{background:rgba(255,255,255,.06)!important;border:1px solid rgba(255,255,255,.12)!important;border-radius:9px!important;color:rgba(255,255,255,.65)!important;font-size:.82rem!important;padding:.28rem .6rem!important}
[data-testid="stBottomBlockContainer"] .stButton>button:hover{background:rgba(255,255,255,.1)!important;border-color:rgba(91,143,255,.4)!important;color:#fff!important}
[data-testid="stBottomBlockContainer"] [data-testid="stFileUploader"]{background:rgba(255,255,255,.02)!important;border:1px dashed rgba(255,255,255,.1)!important;border-radius:10px!important;padding:.3rem!important}
[data-testid="stBottomBlockContainer"] [data-testid="stFileUploaderDropzoneInstructions"]{display:none!important}
[data-testid="stBottomBlockContainer"] [data-testid="stFileUploaderDropzone"]{padding:.4rem!important;min-height:unset!important}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar toggle HTML (shown when sidebar is collapsed)
# ─────────────────────────────────────────────────────────────────────────────
SIDEBAR_TOGGLE_HTML = """<!DOCTYPE html><html><head><style>
*{box-sizing:border-box;margin:0;padding:0}body{background:transparent;overflow:hidden}
#btn{display:none;align-items:center;justify-content:center;gap:6px;width:100%;min-height:38px;
padding:.3rem .5rem;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.1);
border-radius:9px;color:rgba(255,255,255,.7);font-family:'Inter',system-ui,sans-serif;
font-size:.8rem;cursor:pointer;transition:all .15s}
#btn:hover{background:rgba(255,255,255,.1);color:#f0f2f8}
</style></head><body>
<button id="btn" type="button">☰ Chats</button>
<script>(function(){
const doc=window.parent.document,btn=document.getElementById('btn');
function collapsed(){const s=doc.querySelector('[data-testid="stSidebar"]');return s&&s.getAttribute('aria-expanded')==='false'}
function findToggle(){for(const sel of['[data-testid="stSidebarCollapseButton"] button','[data-testid="collapsedControl"] button']){for(const el of doc.querySelectorAll(sel)){if(el.getBoundingClientRect().width>0)return el}}return null}
function refresh(){btn.style.display=collapsed()?'inline-flex':'none'}
btn.onclick=()=>{const t=findToggle();if(t)t.click();setTimeout(refresh,300)}
refresh();new MutationObserver(refresh).observe(doc.body,{subtree:true,attributes:true,attributeFilter:['aria-expanded']});
})();</script></body></html>"""


# ─────────────────────────────────────────────────────────────────────────────
# Gemini client — cached, fast startup
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def get_gemini_client():
    from google import genai
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        st.stop()
    return genai.Client(api_key=api_key)


# ─────────────────────────────────────────────────────────────────────────────
# Knowledge base — lazy loaded, never blocks startup
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def _load_kb_cached():
    """Load KB from disk once per process — fast, non-blocking."""
    from services.storage_service import load_knowledge_base
    return load_knowledge_base()


def _get_kb():
    if "kb_index" not in st.session_state:
        idx, meta = _load_kb_cached()
        st.session_state.kb_index    = idx
        st.session_state.kb_metadata = meta
    return st.session_state.kb_index, st.session_state.kb_metadata


def _reload_kb():
    from services.storage_service import load_knowledge_base
    _load_kb_cached.clear()
    idx, meta = load_knowledge_base()
    st.session_state.kb_index    = idx
    st.session_state.kb_metadata = meta


# ─────────────────────────────────────────────────────────────────────────────
# Indexing helpers
# ─────────────────────────────────────────────────────────────────────────────
def _index_pdf(uploaded_file) -> tuple[bool, str]:
    from services.storage_service  import list_indexed_files, merge_into_knowledge_base
    from services.embedding_service import build_index_with_metadata
    from services.pdf_service       import extract_chunks_with_metadata

    source = uploaded_file.name
    if source in list_indexed_files():
        return True, f"{source} already indexed."
    try:
        chunks, pages = extract_chunks_with_metadata(uploaded_file, source_file=source)
        if not chunks:
            return False, "No text extracted from PDF."
        new_idx, new_meta = build_index_with_metadata(get_gemini_client(), chunks, source, pages)
        merge_into_knowledge_base(new_idx, new_meta)
        _reload_kb()
        return True, f"✅ **{source}** — {len(chunks)} chunks indexed."
    except Exception as e:
        return False, f"PDF indexing failed: {e}"


def _index_image(uploaded_file) -> tuple[bool, str]:
    from services.storage_service   import list_indexed_files, merge_into_knowledge_base
    from services.embedding_service import build_index_with_metadata

    source = uploaded_file.name
    if source in list_indexed_files():
        return True, f"{source} already indexed."
    try:
        image_bytes = uploaded_file.read()
        summary = generate_image_summary(get_gemini_client(), image_bytes, source)
        if not summary:
            return False, "Could not generate image description."
        new_idx, new_meta = build_index_with_metadata(get_gemini_client(), [summary], source, [1])
        merge_into_knowledge_base(new_idx, new_meta)
        _reload_kb()
        st.session_state[f"img_bytes_{source}"] = image_bytes
        return True, f"✅ **{source}** analyzed and indexed."
    except Exception as e:
        return False, f"Image indexing failed: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# Chat session
# ─────────────────────────────────────────────────────────────────────────────
def _ensure_active_chat() -> str:
    all_chats = get_all_sessions(current_user_id)
    if not all_chats:
        nid = str(uuid.uuid4())
        create_session(nid, current_user_id, "New Chat")
        all_chats = get_all_sessions(current_user_id)
    if "current_chat" not in st.session_state:
        st.session_state.current_chat = all_chats[0][0]
    return st.session_state.current_chat


active_chat_id = _ensure_active_chat()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — ChatGPT style
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:

    # ── Top: Logo + New Chat ──
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;padding:.9rem .8rem .5rem">
      <div style="width:32px;height:32px;border-radius:9px;background:linear-gradient(135deg,#5b8fff,#a78bfa);display:flex;align-items:center;justify-content:center;font-size:.9rem;color:#fff;flex-shrink:0">✦</div>
      <span style="font-family:'Syne',sans-serif;font-size:1.05rem;font-weight:700;color:#f0f2f8">Nova AI</span>
    </div>
    """, unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="new-chat-btn">', unsafe_allow_html=True)
        if st.button("✏️  New chat", use_container_width=True, key="new_chat_btn"):
            nid = str(uuid.uuid4())
            create_session(nid, current_user_id, "New Chat")
            st.session_state.current_chat = nid
            st.session_state.pop("renaming_chat", None)
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div style="height:.3rem"></div>', unsafe_allow_html=True)

    # ── Sidebar tabs: Chats | Knowledge Base | Settings ──
    tab_chat, tab_kb, tab_settings = st.tabs(["💬 Chats", "📚 Docs", "⚙️ Settings"])

    # ── TAB 1: Chat history (ChatGPT grouped style) ──
    with tab_chat:
        groups = get_sessions_grouped(current_user_id)

        for group_name, chats in groups.items():
            if not chats:
                continue
            st.markdown(f'<div class="chat-group-label">{group_name}</div>', unsafe_allow_html=True)

            for chat_id, title in chats:
                is_active = (chat_id == active_chat_id)
                is_renaming = st.session_state.get("renaming_chat") == chat_id

                if is_renaming:
                    new_title = st.text_input(
                        "Rename", value=title,
                        key=f"rename_input_{chat_id}",
                        label_visibility="collapsed",
                    )
                    col_save, col_cancel = st.columns(2)
                    with col_save:
                        if st.button("Save", key=f"save_rename_{chat_id}", use_container_width=True):
                            rename_session(chat_id, new_title.strip() or title)
                            st.session_state.pop("renaming_chat", None)
                            st.rerun()
                    with col_cancel:
                        if st.button("Cancel", key=f"cancel_rename_{chat_id}", use_container_width=True):
                            st.session_state.pop("renaming_chat", None)
                            st.rerun()
                else:
                    col_main, col_edit, col_del = st.columns([0.76, 0.12, 0.12])
                    with col_main:
                        label = ("▸ " if is_active else "") + title[:28]
                        css_class = "chat-item-active" if is_active else ""
                        st.markdown(f'<div class="{css_class}">', unsafe_allow_html=True)
                        if st.button(label, key=f"open_{chat_id}", use_container_width=True):
                            st.session_state.current_chat = chat_id
                            st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)
                    with col_edit:
                        st.markdown('<div class="icon-btn">', unsafe_allow_html=True)
                        if st.button("✏", key=f"edit_{chat_id}", use_container_width=True, help="Rename"):
                            st.session_state["renaming_chat"] = chat_id
                            st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)
                    with col_del:
                        st.markdown('<div class="icon-btn">', unsafe_allow_html=True)
                        if st.button("🗑", key=f"del_{chat_id}", use_container_width=True, help="Delete"):
                            delete_session(chat_id)
                            remaining = get_all_sessions(current_user_id)
                            st.session_state.current_chat = remaining[0][0] if remaining else str(uuid.uuid4())
                            if not remaining:
                                create_session(st.session_state.current_chat, current_user_id, "New Chat")
                            st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)

    # ── TAB 2: Knowledge Base ──
    with tab_kb:
        from services.storage_service import list_indexed_files, remove_document_from_knowledge_base

        st.markdown('<div style="height:.3rem"></div>', unsafe_allow_html=True)

        # Upload PDF
        pdf_files = st.file_uploader(
            "📄 Upload PDF", type=["pdf"], accept_multiple_files=True,
            key="kb_pdf_uploader",
        )
        if pdf_files:
            for pdf in pdf_files:
                with st.spinner(f"Indexing {pdf.name}…"):
                    ok, msg = _index_pdf(pdf)
                (st.success if ok else st.error)(msg)

        st.markdown('<div style="height:.4rem"></div>', unsafe_allow_html=True)

        # Upload Image
        img_files = st.file_uploader(
            "🖼️ Upload Image", type=list(IMAGE_FORMATS), accept_multiple_files=True,
            key="kb_img_uploader",
        )
        if img_files:
            for img in img_files:
                with st.spinner(f"Analyzing {img.name}…"):
                    ok, msg = _index_image(img)
                (st.success if ok else st.error)(msg)

        # Indexed files list
        indexed = list_indexed_files()
        if indexed:
            st.markdown('<div style="margin-top:.6rem;font-size:.68rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:rgba(255,255,255,.3);padding:.2rem 0">Indexed Files</div>', unsafe_allow_html=True)
            for fname in indexed:
                ext = Path(fname).suffix.lower()
                is_img = ext in {".png", ".jpg", ".jpeg", ".webp"}
                icon   = "🖼️" if is_img else "📄"
                badge  = "kb-badge-img" if is_img else "kb-badge-pdf"
                c1, c2 = st.columns([0.82, 0.18])
                with c1:
                    st.markdown(f'<div class="kb-badge {badge}">{icon} {fname[:22]}</div>', unsafe_allow_html=True)
                with c2:
                    st.markdown('<div class="icon-btn">', unsafe_allow_html=True)
                    if st.button("✕", key=f"rm_{fname}", help=f"Remove {fname}"):
                        with st.spinner("Removing…"):
                            remove_document_from_knowledge_base(fname)
                            _reload_kb()
                        st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.caption("No documents indexed yet.")

    # ── TAB 3: Settings ──
    with tab_settings:
        st.markdown('<div style="height:.3rem"></div>', unsafe_allow_html=True)
        st.markdown("**🔑 API Key**")

        # Show masked hint if a key already exists (never pre-fill the real value)
        existing_key = os.getenv("GEMINI_API_KEY", "")
        placeholder  = "AIzaSy…"
        if existing_key:
            placeholder = existing_key[:8] + "••••••••••••••••••••" + existing_key[-4:]

        api_key_input = st.text_input(
            "Gemini API Key",
            value="",                    # never pre-fill — avoids leaking key in HTML source
            type="password",
            label_visibility="collapsed",
            placeholder=placeholder,
        )

        if api_key_input:
            # Validate basic format: Gemini keys start with "AIza" and are ~39 chars
            key = api_key_input.strip()
            if not key.startswith("AIza") or len(key) < 20:
                st.error("⚠️ That doesn't look like a valid Gemini API key (should start with 'AIza').")
            elif key == existing_key:
                st.info("This is already your current key.")
            else:
                try:
                    env_path = os.path.join(BASE_DIR, ".env")
                    lines = open(env_path).readlines() if os.path.exists(env_path) else []
                    new_lines = [l for l in lines if not l.startswith("GEMINI_API_KEY")]
                    new_lines.append(f"GEMINI_API_KEY={key}\n")
                    with open(env_path, "w") as f:
                        f.writelines(new_lines)
                    st.success("✅ Key saved. Restart the app to apply.")
                except Exception as e:
                    st.error(f"Could not save key: {e}")

        st.divider()
        st.markdown("**🎙️ Voice Input**")
        if is_voice_available():
            st.caption("Voice is ready. Use the **＋ Attach** button below the chat to upload audio.")
        else:
            st.caption("Voice is not installed. Run:")
            st.code("pip install faster-whisper")

        st.divider()
        st.markdown("**🗑️ Danger Zone**")
        if st.button("Clear all chats", use_container_width=True):
            for cid, _, *_ in get_all_sessions(current_user_id):
                delete_session(cid)
            st.session_state.pop("current_chat", None)
            st.rerun()

        st.divider()
        # ── User info + Logout ──
        st.markdown(
            f'<div style="font-size:.78rem;color:rgba(255,255,255,.4);margin-bottom:.4rem">'
            f'Signed in as <b style="color:rgba(255,255,255,.65)">{current_user["username"]}</b></div>',
            unsafe_allow_html=True,
        )
        if st.button("🚪 Sign out", use_container_width=True):
            logout()
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CHAT AREA
# ─────────────────────────────────────────────────────────────────────────────
current_title = "New Chat"
for row in get_all_sessions(current_user_id):
    if row[0] == active_chat_id:
        current_title = row[1] or "New Chat"
        break

# Header
mcol, hcol = st.columns([0.13, 0.87], vertical_alignment="center")
with mcol:
    components.html(SIDEBAR_TOGGLE_HTML, height=44)
with hcol:
    from services.storage_service import list_indexed_files as _lif
    kb_n = len(_lif())
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;padding-bottom:.75rem;border-bottom:1px solid rgba(255,255,255,.05);margin-bottom:.4rem">'
        f'<div style="width:34px;height:34px;border-radius:9px;background:linear-gradient(135deg,#5b8fff,#a78bfa);display:flex;align-items:center;justify-content:center;font-size:.95rem;color:#fff">✦</div>'
        f'<div><div style="font-family:Syne,sans-serif;font-size:1rem;font-weight:700;color:#f0f2f8">{current_title}</div>'
        f'<div style="font-size:.68rem;color:rgba(255,255,255,.3)">Gemini 2.5 Flash · Hybrid RAG · {kb_n} doc{"s" if kb_n!=1 else ""} in KB</div></div></div>',
        unsafe_allow_html=True,
    )

# Messages
history = load_messages(active_chat_id)

if not history:
    st.markdown(
        '<div class="nova-empty">'
        '<div style="font-size:2.2rem;margin-bottom:.6rem">✦</div>'
        '<h3>How can I help you today?</h3>'
        '<p>Use the <strong>+</strong> button to attach a PDF or image,<br>or upload from the Docs tab in the sidebar.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

for msg in history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# ATTACH PANEL — shown above chat input when user clicks "+ Attach"
# Uses pure Streamlit expander so it renders correctly inside the page
# ─────────────────────────────────────────────────────────────────────────────

# Track whether attach panel is open
if "show_attach" not in st.session_state:
    st.session_state.show_attach = False

voice_prefill = st.session_state.pop("voice_transcript", "")

# Attach panel (expands upward above the input)
with st.bottom:

    # ── "+ Attach" toggle button ──
    col_attach, col_spacer = st.columns([0.18, 0.82])
    with col_attach:
        btn_label = "✕ Close" if st.session_state.show_attach else "＋ Attach"
        if st.button(btn_label, key="toggle_attach", use_container_width=True):
            st.session_state.show_attach = not st.session_state.show_attach
            st.rerun()

    # ── Attach panel contents ──
    if st.session_state.show_attach:
        st.markdown("""
        <div style="background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.1);
        border-radius:14px;padding:.75rem 1rem .5rem;margin-bottom:.4rem">
        <div style="font-size:.7rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;
        color:rgba(255,255,255,.35);margin-bottom:.6rem">Attach files</div>
        </div>
        """, unsafe_allow_html=True)

        a1, a2, a3 = st.columns(3)

        with a1:
            st.markdown("**📄 PDF**")
            quick_pdf = st.file_uploader(
                "pdf", type=["pdf"], accept_multiple_files=True,
                label_visibility="collapsed", key="quick_pdf",
            )
            if quick_pdf:
                for f in quick_pdf:
                    with st.spinner(f"Indexing {f.name}…"):
                        ok, msg = _index_pdf(f)
                    (st.success if ok else st.error)(msg)
                st.session_state.show_attach = False
                st.rerun()

        with a2:
            st.markdown("**🖼️ Image**")
            quick_img = st.file_uploader(
                "img", type=list(IMAGE_FORMATS), accept_multiple_files=True,
                label_visibility="collapsed", key="quick_img",
            )
            if quick_img:
                for f in quick_img:
                    with st.spinner(f"Analyzing {f.name}…"):
                        ok, msg = _index_image(f)
                    (st.success if ok else st.error)(msg)
                st.session_state.show_attach = False
                st.rerun()

        with a3:
            st.markdown("**🎙️ Voice**")
            if is_voice_available():
                quick_audio = st.file_uploader(
                    "audio", type=["wav", "mp3", "m4a"],
                    label_visibility="collapsed", key="quick_audio",
                )
                if quick_audio:
                    with st.spinner("Transcribing…"):
                        try:
                            text = transcribe_audio(quick_audio.read(), quick_audio.name)
                            st.session_state["voice_transcript"] = text
                            st.session_state.show_attach = False
                        except Exception as e:
                            st.error(str(e))
                    st.rerun()
            else:
                st.caption("Install faster-whisper")
                st.code("pip install faster-whisper", language="bash")

    # ── Main chat input ──
    prompt = st.chat_input(
        voice_prefill or "Message Nova AI…",
        accept_file=True,
        file_type=["pdf"] + list(IMAGE_FORMATS),
        key=f"chat_input_{active_chat_id}",
    )

# ─────────────────────────────────────────────────────────────────────────────
# Handle message submission
# ─────────────────────────────────────────────────────────────────────────────
if prompt:
    attached_files  = list(prompt.files) if getattr(prompt, "files", None) else []
    user_text       = (getattr(prompt, "text", None) or "").strip()
    attached_img_bytes = None
    attached_img_mime  = None

    for f in attached_files:
        ext = Path(f.name).suffix.lstrip(".").lower()
        if ext == "pdf":
            with st.spinner(f"Indexing {f.name}…"):
                ok, msg = _index_pdf(f)
            if not ok:
                st.error(msg)
        elif ext in IMAGE_FORMATS:
            with st.spinner(f"Analyzing {f.name}…"):
                ok, msg = _index_image(f)
            if ok:
                attached_img_bytes = st.session_state.get(f"img_bytes_{f.name}")
                attached_img_mime  = MIME_MAP.get(ext, "image/jpeg")
            else:
                st.error(msg)

    if not user_text:
        if attached_files:
            st.rerun()
    else:
        with st.chat_message("user"):
            st.markdown(user_text)
        save_message(active_chat_id, "user", user_text)

        if not history:
            short = user_text[:28] + "…" if len(user_text) > 28 else user_text
            update_session_title(active_chat_id, short)

        client          = get_gemini_client()
        ctx_history     = load_context_window(active_chat_id)
        index, metadata = _get_kb()

        with st.chat_message("assistant"):
            answer = ""

            # ── Mode 1: image attached this turn ──
            if attached_img_bytes:
                sys_prompt = (
                    "You are Nova, a multimodal AI assistant. Analyze the image thoroughly: "
                    "extract text, describe objects, explain charts/diagrams/UI."
                )
                answer = st.write_stream(
                    stream_with_image(client, attached_img_bytes, attached_img_mime,
                                      user_text, ctx_history, sys_prompt)
                )

            # ── Mode 2: RAG from knowledge base ──
            elif index is not None and index.ntotal > 0:
                from services.rag_service import query_knowledge_base
                with st.spinner("Searching knowledge base…"):
                    sys_prompt, citations = query_knowledge_base(client, index, metadata, user_text)
                answer = st.write_stream(stream_gemini_response(client, ctx_history, sys_prompt))
                if citations:
                    st.markdown(
                        f'<div class="citation-box">📎 <b>Sources</b><br>{citations.replace(chr(10),"<br>")}</div>',
                        unsafe_allow_html=True,
                    )

            # ── Mode 3: general chat ──
            else:
                sys_prompt = (
                    "You are Nova, a friendly and capable multimodal AI assistant. "
                    "Provide clear, accurate, helpful responses."
                )
                answer = st.write_stream(stream_gemini_response(client, ctx_history, sys_prompt))

        save_message(active_chat_id, "assistant", answer or "")
        st.rerun()
