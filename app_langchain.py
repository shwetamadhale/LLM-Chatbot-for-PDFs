"""
LangChain + FAISS version of the PDF chatbot (the "original architecture",
modernised).

Same pipeline as the 2023 project:
  PDF text -> text splitter -> embeddings -> FAISS vector store -> retriever
  -> (condense follow-up question using chat history) -> LLM -> answer

Differences from 2023: current LangChain packages, Groq instead of OpenAI /
HF Hub, and a lightweight embedding model by default (Instructor-xl is far too
large for free hosting). It reuses the UI helpers from app.py.

Run:  python -m streamlit run app_langchain.py
"""
import os

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

# Shared UI + helpers from the lightweight version (keep app.py in the repo)
from app import (
    STYLE, MODELS, MAX_CHUNKS, get_api_key,
    render_header, render_steps, show_sources, embed,
)


# ---------------------------------------------------------------- embeddings
class FastEmbedEmbeddings(Embeddings):
    """Wraps the small fastembed model in LangChain's Embeddings interface.
    Vectors are normalised, so FAISS's default L2 ranking equals cosine ranking.
    """

    def embed_documents(self, texts):
        return embed(list(texts)).tolist()

    def embed_query(self, text):
        return embed([text])[0].tolist()


@st.cache_resource
def get_embeddings():
    """Choose the embedding backend with the EMBEDDINGS env var.

    fastembed  (default) light, CPU, deployable on free hosting
    minilm     sentence-transformers/all-MiniLM-L6-v2 via LangChain (needs torch)
    instructor the ORIGINAL hkunlp/instructor-xl (about 5 GB; local only, and
               its old dependencies may not install on a modern Python)
    """
    backend = os.getenv("EMBEDDINGS", "fastembed").lower()
    if backend == "instructor":
        from langchain_community.embeddings import HuggingFaceInstructEmbeddings
        return HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-xl")
    if backend == "minilm":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            encode_kwargs={"normalize_embeddings": True},
        )
    return FastEmbedEmbeddings()


# ------------------------------------------------------------ indexing steps
def get_documents(pdf_docs):
    """One LangChain Document per PDF page, with file and page in metadata."""
    docs = []
    for pdf in pdf_docs:
        reader = PdfReader(pdf)
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"source": pdf.name, "page": i},
                ))
    return docs


def get_chunks(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(docs)


def get_vectorstore(chunks):
    """Build the FAISS index. If FAISS can't load (e.g. Windows blocks its
    DLL), fall back to LangChain's in-memory store so the rest still works.
    Returns (vectorstore, backend_name)."""
    try:
        return FAISS.from_documents(chunks, get_embeddings()), "FAISS"
    except ImportError:
        from langchain_core.vectorstores import InMemoryVectorStore
        return (InMemoryVectorStore.from_documents(chunks, get_embeddings()),
                "in-memory fallback, FAISS could not load on this machine")


# ------------------------------------------------------------------- prompts
CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and the latest user question, rewrite the "
     "question so it can be understood on its own, without the history. "
     "Do NOT answer it. If it is already standalone, return it unchanged."),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about the user's uploaded documents. Use only the "
     "context below. If the answer isn't there, say so.\n\nCONTEXT:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])


def to_messages(history):
    """Last 6 turns as LangChain messages (replaces ConversationBufferMemory)."""
    out = []
    for m in history[-6:]:
        cls = HumanMessage if m["role"] == "user" else AIMessage
        out.append(cls(content=m["content"]))
    return out


# ---------------------------------------------------------------- answering
def answer(vectorstore, question, history):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    chat_history = to_messages(history)

    last_err = None
    for model in MODELS:
        try:
            llm = ChatGroq(model=model, temperature=0.3,
                           groq_api_key=get_api_key())

            # 1) turn a follow-up into a standalone question (needs history)
            standalone = question
            if chat_history:
                standalone = (CONDENSE_PROMPT | llm | StrOutputParser()).invoke(
                    {"chat_history": chat_history, "question": question})

            # 2) retrieve from FAISS
            docs = retriever.invoke(standalone)
            context = "\n\n---\n\n".join(d.page_content for d in docs)

            # 3) generate the grounded answer
            reply = (QA_PROMPT | llm | StrOutputParser()).invoke(
                {"context": context, "chat_history": chat_history,
                 "question": question})

            sources = [
                f"{d.metadata.get('source')} (page {d.metadata.get('page')})"
                f"\n\n{d.page_content}" for d in docs
            ]
            return reply, sources, standalone
        except Exception as e:  # retired model / no access -> try the next
            last_err = e
            if "model" not in str(e).lower():
                raise
    raise last_err


# ---------------------------------------------------------------------- UI
def main():
    load_dotenv()
    st.set_page_config(page_title="Chat with your PDFs (LangChain)",
                       layout="centered")
    st.markdown(STYLE, unsafe_allow_html=True)

    st.session_state.setdefault("vectorstore", None)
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
                docs = get_documents(pdf_docs)
                if not docs:
                    st.error("No text found (scanned PDFs aren't supported).")
                else:
                    chunks = get_chunks(docs)
                    if len(chunks) > MAX_CHUNKS:
                        st.error("That's too large for this demo. Try a smaller PDF.")
                    else:
                        vs, backend = get_vectorstore(chunks)
                        st.session_state.vectorstore = vs
                        st.session_state.chat_history = []
                        st.success(f"Ready: indexed {len(chunks)} passages "
                                   f"({backend}).")
        if st.session_state.chat_history:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

        with st.expander("How it works"):
            st.markdown(
                "1. Pages are split into overlapping chunks (LangChain text "
                "splitter).\n"
                "2. Chunks are embedded and stored in a FAISS vector index.\n"
                "3. Follow-up questions are rewritten using the chat history.\n"
                "4. The closest chunks are retrieved and passed to an LLM "
                "(Llama on Groq), which writes the answer.\n\n"
                "Built with LangChain, FAISS, Streamlit and Groq."
            )

    render_header()

    for m in st.session_state.chat_history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("rewritten"):
                st.caption(f"Searched for: {m['rewritten']}")
            show_sources(m.get("sources"))

    if not st.session_state.chat_history:
        if st.session_state.vectorstore is None:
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
        if st.session_state.vectorstore is None:
            st.warning("Upload and process a PDF first.")
        elif not get_api_key():
            st.warning("Add your Groq API key in the sidebar.")
        else:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Thinking..."):
                        reply, sources, standalone = answer(
                            st.session_state.vectorstore, question,
                            st.session_state.chat_history)
                    st.markdown(reply)
                    rewritten = standalone if standalone != question else None
                    if rewritten:
                        st.caption(f"Searched for: {rewritten}")
                    show_sources(sources)
                    st.session_state.chat_history += [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": reply,
                         "sources": sources, "rewritten": rewritten},
                    ]
                except Exception as e:
                    st.error(f"Something went wrong: {e}")


if __name__ == "__main__":
    main()