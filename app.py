import os

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from fastembed import TextEmbedding
from groq import Groq

# Free LLM via Groq. The app tries these in order and uses the first that works.
# Current list: https://console.groq.com/docs/models
MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small, CPU-only, fits free hosting
MAX_CHUNKS = 3000  # guard so huge uploads don't crash free hosting

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:wght@500;600&display=swap');

:root {
  --accent: #C96442;
  --accent-dark: #A94F31;
  --accent-soft: #F8E6DD;
  --ink: #2B2A27;
  --muted: #6F6B62;
  --line: #E6E0D2;
  --card: #FFFFFF;
}

.stApp, .stApp p, .stApp li, .stApp label, .stApp input,
.stApp textarea, .stApp button, .stApp summary {
  font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}
/* never override the icon font */
[data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded {
  font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}

/* warm background with a soft glow at the top */
.stApp {
  background:
    radial-gradient(900px 320px at 50% -80px, #FBE3D6 0%, rgba(250,249,245,0) 70%),
    #FAF9F5;
}

/* hide Streamlit chrome */
#MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }

.block-container { max-width: 800px; padding-top: 2.5rem; padding-bottom: 6rem; }

/* header */
.hero { margin: 0.5rem 0 1.6rem 0; }
.hero-title {
  font-family: 'Source Serif 4', Georgia, serif;
  font-size: 2.6rem; font-weight: 600; letter-spacing: -0.02em;
  color: var(--ink); line-height: 1.1;
}
.hero-title span { color: var(--accent); }
.hero-sub { color: var(--muted); font-size: 1.02rem; margin-top: 0.6rem; max-width: 560px; }

/* step cards */
.steps { display: flex; gap: 14px; margin: 1.4rem 0 0.5rem 0; flex-wrap: wrap; }
.step {
  flex: 1; min-width: 190px; background: var(--card);
  border: 1px solid var(--line); border-radius: 16px; padding: 1.1rem 1.2rem;
  box-shadow: 0 2px 10px rgba(60, 40, 20, 0.04);
}
.step-num {
  display: inline-flex; align-items: center; justify-content: center;
  width: 28px; height: 28px; border-radius: 50%;
  background: var(--accent); color: #fff; font-weight: 600; font-size: 0.85rem;
  margin-bottom: 0.6rem;
}
.step-title { font-weight: 600; color: var(--ink); margin-bottom: 0.2rem; }
.step-text { color: var(--muted); font-size: 0.92rem; line-height: 1.45; }

.ready {
  background: var(--accent-soft); border: 1px solid #F0CBBB; color: #7A3A22;
  border-radius: 14px; padding: 0.9rem 1.1rem; margin-bottom: 1rem; font-size: 0.95rem;
}

/* sidebar */
[data-testid="stSidebar"] { background: #F3EFE6; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] h3 {
  font-family: 'Source Serif 4', Georgia, serif; font-weight: 600; color: var(--ink);
}
[data-testid="stFileUploader"] section {
  background: #FFFFFF; border: 1.5px dashed #D8CFBD; border-radius: 14px;
}

/* buttons */
.stButton > button {
  border-radius: 10px; font-weight: 500; padding: 0.5rem 1.1rem;
  border: 1px solid var(--line); transition: all 0.15s ease;
}
.stButton > button[kind="primary"] {
  background: var(--accent); border-color: var(--accent); color: #fff;
  box-shadow: 0 2px 8px rgba(201, 100, 66, 0.3);
}
.stButton > button[kind="primary"]:hover {
  background: var(--accent-dark); border-color: var(--accent-dark);
}
.stButton > button:not([kind="primary"]):hover { border-color: var(--accent); color: var(--accent); }

/* chat messages: no avatars, differentiate by card */
[data-testid^="stChatMessageAvatar"] { display: none !important; }
[data-testid="stChatMessage"] {
  border-radius: 16px; padding: 1rem 1.25rem; margin-bottom: 0.8rem;
  background: var(--card); border: 1px solid var(--line);
  box-shadow: 0 2px 10px rgba(60, 40, 20, 0.04);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--accent-soft); border-color: #F0CBBB; box-shadow: none;
}
[data-testid="stChatMessage"] p { line-height: 1.65; }

/* chat input */
[data-testid="stChatInput"] {
  border-radius: 18px; border: 1px solid #D9D2C1; background: #fff;
  box-shadow: 0 6px 22px rgba(201, 100, 66, 0.10);
}
[data-testid="stChatInput"]:focus-within { border-color: var(--accent); }

/* expanders */
[data-testid="stExpander"] {
  border: 1px solid var(--line); border-radius: 12px; background: #fff;
}
</style>
"""


@st.cache_resource
def get_embedder():
    return TextEmbedding(EMBED_MODEL)


def get_api_key():
    # 1) Streamlit secrets (deployed), 2) env / .env (local), 3) sidebar input
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY") or st.session_state.get("user_key")


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        reader = PdfReader(pdf)
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
    return text


def get_text_chunks(text, size=1000, overlap=200):
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def embed(texts):
    vecs = np.array(list(get_embedder().embed(texts)), dtype="float32")
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def build_index(chunks):
    return {"chunks": chunks, "vectors": embed(chunks)}


def retrieve(index, question, k=4):
    q = embed([question])[0]
    scores = index["vectors"] @ q
    top = np.argsort(scores)[::-1][:k]
    return [index["chunks"][i] for i in top]


def answer(index, question, history):
    client = Groq(api_key=get_api_key())
    sources = retrieve(index, question)
    context = "\n\n---\n\n".join(sources)
    messages = [{
        "role": "system",
        "content": (
            "You answer questions about the user's uploaded documents. "
            "Use only the context below. If the answer isn't there, say so.\n\n"
            f"CONTEXT:\n{context}"
        ),
    }]
    # short memory of the conversation (role + content only)
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    messages.append({"role": "user", "content": question})

    last_err = None
    for model in MODELS:
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=0.3
            )
            return resp.choices[0].message.content, sources
        except Exception as e:  # model retired / no access -> try the next one
            last_err = e
            if "model" not in str(e).lower():
                raise
    raise last_err


def show_sources(sources):
    if sources:
        with st.expander("Passages used to answer"):
            for i, s in enumerate(sources, 1):
                st.caption(f"Passage {i}")
                st.text(s)


def render_header():
    st.markdown(
        """
        <div class="hero">
          <div class="hero-title">Chat with your <span>PDFs</span></div>
          <div class="hero-sub">Upload a document and ask questions in plain
          language. Every answer shows the exact passages it came from.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_steps():
    st.markdown(
        """
        <div class="steps">
          <div class="step"><div class="step-num">1</div>
            <div class="step-title">Upload</div>
            <div class="step-text">Add one or more text-based PDFs in the sidebar.</div></div>
          <div class="step"><div class="step-num">2</div>
            <div class="step-title">Process</div>
            <div class="step-text">The document is split up and indexed in a few seconds.</div></div>
          <div class="step"><div class="step-num">3</div>
            <div class="step-title">Ask</div>
            <div class="step-text">Type a question and get an answer with sources.</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    load_dotenv()
    st.set_page_config(page_title="Chat with your PDFs", layout="centered")
    st.markdown(STYLE, unsafe_allow_html=True)

    st.session_state.setdefault("index", None)
    st.session_state.setdefault("chat_history", [])

    with st.sidebar:
        st.subheader("Your documents")
        if not get_api_key():
            st.text_input("Groq API key (free at console.groq.com)",
                          type="password", key="user_key")
        pdf_docs = st.file_uploader(
            "Upload PDFs, then click Process", type="pdf",
            accept_multiple_files=True)
        if st.button("Process", type="primary", use_container_width=True) and pdf_docs:
            with st.spinner("Reading and indexing your documents..."):
                text = get_pdf_text(pdf_docs)
                chunks = get_text_chunks(text)
                if not text.strip():
                    st.error("No text found (scanned PDFs aren't supported).")
                elif len(chunks) > MAX_CHUNKS:
                    st.error("That's too large for this demo. Try a smaller PDF.")
                else:
                    st.session_state.index = build_index(chunks)
                    st.session_state.chat_history = []
                    st.success(f"Ready: indexed {len(chunks)} passages.")
        if st.session_state.chat_history:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

        with st.expander("How it works"):
            st.markdown(
                "1. The PDF text is split into overlapping chunks.\n"
                "2. Each chunk is turned into an embedding (a vector of "
                "meaning) with a small local model.\n"
                "3. Your question is embedded and the closest chunks are found.\n"
                "4. Those chunks are given to an LLM (Llama on Groq), which "
                "writes the answer.\n\n"
                "Built with Streamlit, fastembed, numpy and Groq."
            )

    render_header()

    # past messages
    for m in st.session_state.chat_history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            show_sources(m.get("sources"))

    if not st.session_state.chat_history:
        if st.session_state.index is None:
            render_steps()
        else:
            st.markdown(
                '<div class="ready">Your document is ready. Try asking '
                '"What is this document about?" or "Summarise the main points."'
                '</div>',
                unsafe_allow_html=True,
            )

    question = st.chat_input("Ask a question about your documents")
    if question:
        if st.session_state.index is None:
            st.warning("Upload and process a PDF first.")
        elif not get_api_key():
            st.warning("Add your Groq API key in the sidebar.")
        else:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Thinking..."):
                        reply, sources = answer(
                            st.session_state.index, question,
                            st.session_state.chat_history)
                    st.markdown(reply)
                    show_sources(sources)
                    st.session_state.chat_history += [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": reply,
                         "sources": sources},
                    ]
                except Exception as e:
                    st.error(f"Something went wrong: {e}")


if __name__ == "__main__":
    main()