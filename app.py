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


def main():
    load_dotenv()
    st.set_page_config(page_title="Chat with your PDFs", page_icon="📄")

    st.session_state.setdefault("index", None)
    st.session_state.setdefault("chat_history", [])

    st.title("📄 Chat with your PDFs")
    st.caption("Ask questions about your documents. Answers come with the "
               "exact passages they were based on.")

    with st.sidebar:
        st.subheader("Your documents")
        if not get_api_key():
            st.text_input("Groq API key (free at console.groq.com)",
                          type="password", key="user_key")
        pdf_docs = st.file_uploader(
            "Upload PDFs, then click Process", type="pdf",
            accept_multiple_files=True)
        if st.button("Process", type="primary") and pdf_docs:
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
        if st.session_state.chat_history and st.button("Clear chat"):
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

    # past messages
    for m in st.session_state.chat_history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            show_sources(m.get("sources"))

    if not st.session_state.chat_history:
        if st.session_state.index is None:
            st.info("👈 Upload a PDF in the sidebar and click **Process** to start.")
        else:
            st.info("Your document is ready. Try: *What is this document about?* "
                    "or *Summarise the main points.*")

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