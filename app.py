import streamlit as st
from src.data_loader import KnowledgeBase
from src.bot import AuenBot
from src.rag_chat import RagAnswerer
from src.rag_index import build_rag_index
import hmac

st.set_page_config(page_title="AuenBot", page_icon="🌿")

# Lade Bots (RAG und deterministisch)
@st.cache_resource
def load_bots():
    kb = KnowledgeBase.load()
    det_bot = AuenBot(kb)
    build_rag_index()  # baut falls nicht vorhanden
    rag = RagAnswerer(llm_model="qwen2.5:3b")
    return det_bot, rag

det_bot, rag = load_bots()  # Lade Bots

# Passwort-Check für sicheren Zugang
def check_password() -> bool:
    """Simple password gate using st.secrets['APP_PASSWORD']."""
    if "auth" not in st.session_state:
        st.session_state.auth = False

    if st.session_state.auth:
        return True

    st.title("🔒 AuenBot Login")
    pwd = st.text_input("Passwort", type="password")

    if st.button("Login"):
        # Konstantzeit-Vergleich
        if "APP_PASSWORD" in st.secrets and hmac.compare_digest(pwd, st.secrets["APP_PASSWORD"]):
            st.session_state.auth = True
            st.rerun()
        else:
            st.error("Falsches Passwort.")

    return False

if not check_password():
    st.stop()

# Modus-Checkbox für RAG-Chatbot
use_rag = st.sidebar.checkbox("Redegewandt (RAG + LLM)", value=True)

st.title("🌿 AuenBot")
st.caption("Frage mich zu Tieren & Pflanzen – z.B. „Habitat der Blauschwarzen Holzbiene“.")

# Chat-Verlauf
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ich bin KarlA 🙂 Was möchtest du über Tiere oder Pflanzen wissen?"}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Eingabe des Benutzers
prompt = st.chat_input("Schreib deine Frage hier …")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Antwort generieren je nach Modus (RAG oder deterministisch)
    if use_rag:
        reply = rag.answer(prompt)
    else:
        reply = det_bot.answer(prompt)

    # Antwort hinzufügen und anzeigen
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)

# Logout-Button
if st.sidebar.button("Logout"):
    st.session_state.auth = False
    st.rerun()
