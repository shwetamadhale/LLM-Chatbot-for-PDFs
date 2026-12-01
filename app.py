import os
import html

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from fastembed import TextEmbedding
from groq import Groq

from htmlTemplates import css, bot_template, user_template

# Free LLM via Groq. The app tries these in order and uses the first that works.
# Current list: https://console.groq.com/docs/models
MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small, CPU-only, fits free hosting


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
    context = "\n\n---\n\n".join(retrieve(index, question))
    messages = [{
        "role": "system",
        "content": (
            "You answer questions about the user's uploaded documents. "
            "Use only the context below. If the answer isn't there, say so.\n\n"
            f"CONTEXT:\n{context}"
        ),
    }]
    messages += history[-6:]  # short memory of the conversation
    messages.append({"role": "user", "content": question})
    last_err = None
    for model in MODELS:
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=0.3
            )
            return resp.choices[0].message.content
        except Exception as e:  # model retired / no access -> try the next one
            last_err = e
            if "model" not in str(e).lower():
                raise
    raise last_err


def render_history():
    for m in st.session_state.chat_history:
        tpl = user_template if m["role"] == "user" else bot_template
        st.write(
            tpl.replace("{{MSG}}", html.escape(m["content"]).replace("\n", "<br>")),
            unsafe_allow_html=True,
        )


def main():
    load_dotenv()
    st.set_page_config(page_title="Chatbot for Custom Data", page_icon=":robot_face:")
    st.write(css, unsafe_allow_html=True)

    st.session_state.setdefault("index", None)
    st.session_state.setdefault("chat_history", [])

    st.header("Chatbot for Custom Data :robot_face:")

    with st.sidebar:
        st.subheader("Your documents")
        if not get_api_key():
            st.text_input("Groq API key (free at console.groq.com)",
                          type="password", key="user_key")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click on 'Process'",
            type="pdf", accept_multiple_files=True)
        if st.button("Process") and pdf_docs:
            with st.spinner("Processing"):
                text = get_pdf_text(pdf_docs)
                if not text.strip():
                    st.error("No text found (scanned PDFs aren't supported).")
                else:
                    st.session_state.index = build_index(get_text_chunks(text))
                    st.session_state.chat_history = []
                    st.success("Ready, ask away!")

    question = st.chat_input("Ask a question about your documents")
    if question:
        if st.session_state.index is None:
            st.warning("Upload and process a PDF first.")
        elif not get_api_key():
            st.warning("Add your Groq API key in the sidebar.")
        else:
            try:
                reply = answer(st.session_state.index, question,
                               st.session_state.chat_history)
                st.session_state.chat_history += [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": reply},
                ]
            except Exception as e:
                st.error(f"LLM call failed: {e}")

    render_history()


if __name__ == "__main__":
    main()