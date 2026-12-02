# LangChain + FAISS + Instructor Version: Notes, Comparison and Interview Prep

Companion to `PROJECT_NOTES.md`. That file documents the lightweight rebuild (`app.py`). This file covers the **original LangChain / FAISS / Instructor architecture**, the modernised LangChain version (`app_langchain.py`), how all versions differ, how to describe the project truthfully on a resume, and a large interview question bank.

---

## Table of contents

1. [Your resume, honestly](#1-your-resume-honestly)
2. [The three versions at a glance](#2-the-three-versions-at-a-glance)
3. [The original 2023 project, component by component](#3-the-original-2023-project-component-by-component)
4. [LangChain concepts you should be able to explain](#4-langchain-concepts-you-should-be-able-to-explain)
5. [How ConversationalRetrievalChain actually worked](#5-how-conversationalretrievalchain-actually-worked)
6. [FAISS deep dive](#6-faiss-deep-dive)
7. [Instructor embeddings deep dive](#7-instructor-embeddings-deep-dive)
8. [The original LLM: flan-t5-xxl via Hugging Face Hub](#8-the-original-llm-flan-t5-xxl-via-hugging-face-hub)
9. [Old code mapped to the new code](#9-old-code-mapped-to-the-new-code)
10. [API migration table (what moved where)](#10-api-migration-table-what-moved-where)
11. [Running the LangChain version (`app_langchain.py`)](#11-running-the-langchain-version-app_langchainpy)
12. [Running the exact original code](#12-running-the-exact-original-code)
13. [Deployment choices](#13-deployment-choices)
14. [Interview question bank](#14-interview-question-bank)
15. [Tricky questions about your resume line](#15-tricky-questions-about-your-resume-line)
16. [Extra glossary](#16-extra-glossary)
17. [Troubleshooting the LangChain version](#17-troubleshooting-the-langchain-version)

---

## 1. Your resume, honestly

**What is true:** the original project you built in 2023 used **LangChain** (`ConversationalRetrievalChain`, `ConversationBufferMemory`, `CharacterTextSplitter`), **FAISS** (the vector store), **Instructor embeddings** (`hkunlp/instructor-xl` via `HuggingFaceInstructEmbeddings`), and an LLM via Hugging Face Hub (`flan-t5-xxl`), with OpenAI (`ChatOpenAI`, `OpenAIEmbeddings`) present as the alternative in the code. The UI was Streamlit. Listing LangChain, FAISS and Instructor embeddings for that project is accurate.

**What to be careful about:** a public demo that runs `app.py` does NOT use LangChain, FAISS or Instructor. If an interviewer opens your live demo and your repo, the stack they see should match what your resume says, or you should explain the difference proactively. Two clean ways to handle it:

1. **Deploy `app_langchain.py`** as the live demo. It uses LangChain and FAISS for real. Say: "Instructor-xl is about 5 GB, so for free hosting I swapped in a small embedding model; the original used Instructor-xl."
2. **Keep both versions in the repo** and describe them honestly (recommended, see below).

**Recommended repo structure for credibility**
```
legacy/            # your ORIGINAL 2023 files, untouched (app.py, htmlTemplates.py, requirements.txt)
app_langchain.py   # modern LangChain + FAISS version
app.py             # lightweight dependency-minimal version (also holds shared UI)
```
In the README, one line each: "legacy = original 2023 build (LangChain, FAISS, Instructor-xl)", "app_langchain.py = same architecture on current libraries", "app.py = minimal rebuild with no framework".

**Suggested resume wording (pick the one that matches what you deploy)**
- *If you deploy the LangChain version:*
  "Built a RAG chatbot to query PDFs using LangChain, FAISS and sentence-embedding models, with conversational memory and source-passage display; deployed on Streamlit Cloud with Groq-hosted Llama models."
- *If you want to include the original embeddings:*
  "Built a RAG chatbot using LangChain, FAISS and Instructor embeddings (Hugging Face); later migrated to current LangChain and a lightweight embedding model for free-tier deployment."

Do not claim things you didn't do (fine-tuning, evaluation frameworks, production scale). Interviewers probe resume lines, and being precise reads as stronger than being broad.

---

## 2. The three versions at a glance

| | **Original 2023** (`legacy/`) | **Modern LangChain** (`app_langchain.py`) | **Lightweight** (`app.py`) |
|---|---|---|---|
| Orchestration | LangChain 0.0.184 `ConversationalRetrievalChain` | LangChain core pieces (prompts, retriever, chat model) wired together | Plain Python functions |
| Text splitting | `CharacterTextSplitter` (separator `"\n"`, 1000/200) | `RecursiveCharacterTextSplitter` (1000/200) | Manual character slicing (1000/200) |
| Embeddings | `HuggingFaceInstructEmbeddings` (instructor-xl) or `OpenAIEmbeddings` | fastembed `bge-small` by default; optional MiniLM or Instructor via env var | fastembed `bge-small` |
| Vector store | FAISS | FAISS | numpy matrix |
| Similarity | FAISS default (L2 distance) | FAISS default (L2) on normalised vectors, equal to cosine ranking | dot product of normalised vectors (cosine) |
| LLM | HF Hub `flan-t5-xxl` (or `ChatOpenAI`) | Groq via `langchain-groq` (`ChatGroq`) | Groq via the `groq` SDK |
| Memory | `ConversationBufferMemory` | Last 6 turns from `st.session_state` as LangChain messages | Last 6 turns as dicts |
| Follow-up handling | Built in: question is condensed using history before retrieval | Explicit condense step (LLM rewrites follow-up), shown to the user as "Searched for" | None: raw question is embedded |
| Metadata | None | File name and page number on every chunk, shown in sources | None |
| Hosting fit | Needs a lot of RAM (instructor-xl) | Fits free hosting with the default embeddings | Fits free hosting |
| Dependencies | Pinned to 2023 | Current, unpinned | Minimal |
| Best for | Authentic history | Matching your resume stack, deployable | Simplicity, minimal footprint |

---

## 3. The original 2023 project, component by component

The original `app.py` did this:

```
get_pdf_text(pdf_docs)           PyPDF2 PdfReader -> one long string
get_text_chunks(text)            CharacterTextSplitter(separator="\n", chunk_size=1000,
                                 chunk_overlap=200, length_function=len)
get_vectorstore(chunks)          HuggingFaceInstructEmbeddings("hkunlp/instructor-xl")
                                 + FAISS.from_texts(texts=chunks, embedding=embeddings)
get_conversation_chain(vs)       llm = HuggingFaceHub("google/flan-t5-xxl",
                                       temperature 0.5, max_length 512)   # ChatOpenAI was commented out
                                 memory = ConversationBufferMemory(memory_key="chat_history",
                                                                   return_messages=True)
                                 ConversationalRetrievalChain.from_llm(llm, retriever, memory)
handle_userinput(question)       st.session_state.conversation({"question": q})
                                 -> response["chat_history"] rendered with HTML templates
```

UI: Streamlit with a custom HTML/CSS chat bubble template (`htmlTemplates.py`) and externally hosted avatar images.

Key behaviours of the original:
- `CharacterTextSplitter` with `separator="\n"` splits on newlines first, then merges pieces up to the chunk size. A very long line without a newline becomes one oversized chunk.
- `FAISS.from_texts` embeds all chunks and builds an in-memory index.
- `vectorstore.as_retriever()` defaults to similarity search returning 4 chunks.
- `ConversationalRetrievalChain` handled follow-up rewriting, retrieval and answer generation (see section 5).
- The whole object lived in `st.session_state`, so refreshing the page lost it.

---

## 4. LangChain concepts you should be able to explain

LangChain is a library of building blocks and interfaces for LLM applications. The ones this project touches:

| Concept | What it is | In this project |
|---|---|---|
| **Document** | An object with `page_content` and `metadata` | One per PDF page (modern version) |
| **Text splitter** | Cuts documents into chunks (`CharacterTextSplitter`, `RecursiveCharacterTextSplitter`) | 1000 chars, 200 overlap |
| **Embeddings** | Interface with `embed_documents` and `embed_query` | Instructor, MiniLM, or a fastembed wrapper |
| **Vector store** | Stores embeddings, supports similarity search | FAISS |
| **Retriever** | A standard "give me relevant documents for this query" interface, created with `vectorstore.as_retriever()` | k = 4 |
| **LLM / chat model** | Wrapper around a model provider | `HuggingFaceHub`, `ChatOpenAI`, `ChatGroq` |
| **Prompt template** | Parameterised prompt with variables | `CONDENSE_PROMPT`, `QA_PROMPT` |
| **Output parser** | Turns model output into a type | `StrOutputParser` |
| **Memory** | Keeps conversation history | `ConversationBufferMemory` (old) / message list (new) |
| **Chain** | A pipeline of the above | `ConversationalRetrievalChain` (old) / hand-wired pipeline (new) |
| **Runnable / LCEL** | LangChain Expression Language: compose steps with `|`, e.g. `prompt | llm | StrOutputParser()`, each supporting `.invoke()` | Used in `app_langchain.py` |

**Why LangChain changed so much:** early LangChain used monolithic `Chain` classes with hidden internals. It moved to composable "runnables" and split into packages (`langchain-core`, `langchain-community`, provider packages like `langchain-groq`, `langchain-huggingface`). Legacy chain classes were deprecated, and in newer releases they live in a separate legacy package. That is why a 2023 LangChain script cannot simply be re-run today.

**Honest trade-off to discuss:** LangChain saves time with ready-made integrations and a common interface, but it adds a dependency that changes quickly, and abstractions can hide what is going on. Being able to build the same flow with plain Python (the `app.py` version) shows you understand what the framework does.

---

## 5. How ConversationalRetrievalChain actually worked

Understanding this is the single most useful thing for interviews, because it explains what the "magic" was.

When the user asked a question, the chain did three things:

1. **Condense the question (only if there was history).**
   An LLM call with a prompt like: "Given this chat history and a follow-up question, rewrite the follow-up as a standalone question." Example: history "Tell me about the Wolf story" then follow-up "Why did he lie?" becomes "Why did the boy in the Wolf story lie?"
   This matters because the *retriever* does not understand pronouns; it only sees the text it is given.

2. **Retrieve.** The standalone question is embedded and FAISS returns the 4 nearest chunks.

3. **Answer ("stuff" method).** The retrieved chunks are "stuffed" into one prompt together with the question, and the LLM answers. The default `chain_type` is `"stuff"`.
   Other chain types you may be asked about:
   - **map_reduce:** answer per chunk, then combine the answers (handles more text, costs more calls).
   - **refine:** answer with the first chunk, then iteratively refine with each next chunk.
   - **map_rerank:** answer per chunk with a confidence score, return the best.

`ConversationBufferMemory` stored the full chat history and fed it into step 1. It stores everything (buffer) rather than a window or summary, so very long chats eventually exceed the context window; alternatives include `ConversationBufferWindowMemory` (last N turns) and `ConversationSummaryMemory`.

**In the modern version** this is made explicit in `answer()` in `app_langchain.py`: condense, then `retriever.invoke`, then the QA prompt. The UI shows "Searched for: ..." when the question was rewritten, which makes the behaviour visible in a demo.

**The lightweight `app.py` skips step 1**, which is its main functional weakness.

---

## 6. FAISS deep dive

**FAISS** (Facebook AI Similarity Search) is a C++ library (with Python bindings) from Meta for fast nearest-neighbour search over dense vectors. `faiss-cpu` is the CPU build.

**What it is and isn't:** a *similarity search index*, not a database. It stores vectors and returns the nearest ones. It does not natively store text or metadata; LangChain's `FAISS` wrapper keeps an in-memory docstore mapping vector ids to `Document`s.

**Index types (good to know the names)**
- `IndexFlatL2` / `IndexFlatIP`: exact (brute-force) search using L2 distance or inner product. LangChain's default uses flat L2. Perfect for thousands to low millions of vectors.
- `IndexIVFFlat`: inverted file index; clusters vectors and searches only the nearest clusters (approximate, faster, needs training).
- `IndexHNSW`: graph-based approximate search, very good recall and speed.
- `IndexPQ` / IVF-PQ: product quantisation compresses vectors to save memory.

**Distance vs similarity**
- L2 distance: smaller is closer.
- Inner product: larger is closer.
- Cosine similarity: angle between vectors. If vectors are **normalised to unit length**, L2 ranking, inner-product ranking and cosine ranking all give the same order. That is why `app_langchain.py` normalises its embeddings.

**Common LangChain FAISS calls**
- `FAISS.from_texts(texts, embedding)` / `FAISS.from_documents(docs, embedding)`: embed and build the index.
- `vectorstore.similarity_search(query, k=4)`: returns Documents.
- `vectorstore.as_retriever(search_kwargs={"k": 4})`: wraps it as a retriever.
- `vectorstore.save_local(path)` / `FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)`: persistence. The flag exists because the docstore is stored with pickle, which can execute code if the file is untrusted; only load files you created.

**FAISS vs alternatives**
| Option | Notes |
|---|---|
| FAISS | Library, in-process, very fast, no server; you manage persistence and metadata yourself |
| Chroma | Embedded DB with persistence and metadata filtering built in; easy for prototypes |
| pgvector | Vectors inside PostgreSQL; good when you already use Postgres and need SQL filters |
| Pinecone / Weaviate / Qdrant / Milvus | Managed or server vector databases; scaling, filtering, multi-user production |

**Why FAISS was a sensible choice here:** small corpus per session, in-memory, no server to run, free.

**Why `app.py` uses numpy instead:** for a few thousand chunks, `matrix @ vector` is already instant. It is essentially what a flat index does, written by hand.

**Limitations to mention:** no built-in metadata filtering, no persistence by default, the index lives in RAM, and one index per session means no sharing between users.

---

## 7. Instructor embeddings deep dive

**Instructor** (`hkunlp/instructor-xl`, from the paper "One Embedder, Any Task: Instruction-Finetuned Text Embeddings") is an embedding model that takes **an instruction plus the text**. The instruction tells the model what the embedding is for, so one model can adapt to different tasks, for example:
- Documents: "Represent the document for retrieval:"
- Questions: "Represent the question for retrieving supporting documents:"

LangChain's `HuggingFaceInstructEmbeddings` applied these default instructions for documents and queries, which is a form of **asymmetric retrieval** (short question against long passage).

**Size and cost**
- Built on a T5-family encoder; the `xl` variant is roughly 1.5 billion parameters, a download of roughly 5 GB, producing 768-dimension vectors.
- It runs on CPU but slowly, and wants a GPU for comfort. This is why it cannot run on free hosting with a small memory limit.
- The "small" alternative used now (`bge-small-en-v1.5`) has 384 dimensions and a model of tens to low hundreds of MB.

**Why it stopped being a good default:** newer small models (BGE, E5, GTE, MiniLM families) rival or beat it on retrieval benchmarks at a fraction of the size, and `InstructorEmbedding` has compatibility problems with newer `sentence-transformers` / `transformers` versions.

**Embedding model trade-offs to discuss**
- Bigger model: usually better retrieval, slower indexing, more memory.
- Higher dimensions: more storage and compute, not always better.
- Language coverage: English-only models do poorly on other languages; multilingual models exist (e.g., multilingual E5).
- The **same model must embed documents and queries** (or a matched pair), otherwise vectors are not comparable.

---

## 8. The original LLM: flan-t5-xxl via Hugging Face Hub

- **FLAN-T5-XXL** is Google's instruction-tuned T5, about 11 billion parameters, encoder-decoder architecture.
- Called through LangChain's `HuggingFaceHub` wrapper (the Hugging Face inference API), with `temperature=0.5` and `max_length=512`.
- Strengths: free to try at the time, reasonable at extractive question answering.
- Weaknesses: short outputs, weak at long or conversational generation, limited context, and the free hosted endpoint for this model is not dependable anymore.
- The code had `ChatOpenAI()` commented out as the alternative: GPT-3.5 gives much better answers but costs money per token.

**Now:** Llama / GPT-OSS models on Groq, free tier, fast inference, much better instruction following and larger context windows.

---

## 9. Old code mapped to the new code

| Original function (2023) | `app_langchain.py` equivalent | `app.py` equivalent |
|---|---|---|
| `get_pdf_text(pdf_docs)` (PyPDF2, one string) | `get_documents(pdf_docs)` (pypdf, one `Document` per page with file and page metadata) | `get_pdf_text` (pypdf, one string) |
| `get_text_chunks(text)` (`CharacterTextSplitter`) | `get_chunks(docs)` (`RecursiveCharacterTextSplitter.split_documents`) | `get_text_chunks` (manual slicing) |
| `get_vectorstore(chunks)` (`HuggingFaceInstructEmbeddings` + `FAISS.from_texts`) | `get_vectorstore(chunks)` (`FAISS.from_documents` with `get_embeddings()`) | `build_index(chunks)` (numpy matrix) |
| `get_conversation_chain(vs)` (`ConversationalRetrievalChain.from_llm`) | `answer()` with `CONDENSE_PROMPT`, `retriever.invoke`, `QA_PROMPT`, all piped into `ChatGroq` | `answer()` calling the Groq SDK directly |
| `ConversationBufferMemory` | `to_messages(history)` (last 6 turns as `HumanMessage` / `AIMessage`) | last 6 turns as dicts |
| `handle_userinput` + HTML templates | `st.chat_message` + CSS (shared from `app.py`) | `st.chat_message` + CSS |
| `HuggingFaceHub(flan-t5-xxl)` | `ChatGroq(model=...)` with model fallback | `Groq` client with model fallback |

---

## 10. API migration table (what moved where)

| 2023 import / call | Today |
|---|---|
| `from langchain.text_splitter import CharacterTextSplitter` | `from langchain_text_splitters import CharacterTextSplitter` (or `RecursiveCharacterTextSplitter`) |
| `from langchain.vectorstores import FAISS` | `from langchain_community.vectorstores import FAISS` |
| `from langchain.embeddings import HuggingFaceEmbeddings` | `from langchain_huggingface import HuggingFaceEmbeddings` |
| `HuggingFaceInstructEmbeddings` (from `langchain.embeddings`) | `langchain_community.embeddings` (older, fragile dependencies) |
| `from langchain.chat_models import ChatOpenAI` | `from langchain_openai import ChatOpenAI` |
| `from langchain.llms import HuggingFaceHub` | `langchain_huggingface` endpoint classes (hosted inference has changed) |
| Groq (new provider) | `from langchain_groq import ChatGroq` |
| `from langchain.memory import ConversationBufferMemory` | Legacy; manage a message list yourself or use LangGraph persistence |
| `from langchain.chains import ConversationalRetrievalChain` | Deprecated; replaced by `create_history_aware_retriever` + `create_retrieval_chain`, which now live in the legacy `langchain_classic` package, or hand-wired runnables as done here |
| `PyPDF2.PdfReader` | `pypdf.PdfReader` |
| `openai==0.27` (`openai.ChatCompletion`) | `openai>=1.0` client objects |
| `chain({"question": q})` call style | `.invoke(...)` |

**Why `app_langchain.py` only uses `langchain-core` pieces for the chain logic:** the higher-level chain helpers have moved between packages across versions, while prompts, messages, output parsers and retrievers in `langchain-core` are the most stable layer. Fewer moving parts means less future breakage.

---

## 11. Running the LangChain version (`app_langchain.py`)

Files needed in the project root: `app.py` (it imports shared UI from it), `app_langchain.py`, `requirements-langchain.txt`, your `.env`, and the `.streamlit/config.toml` theme.

**Steps (VS Code terminal, venv activated)**
1. Install: `python -m pip install -r requirements-langchain.txt`
2. Run: `python -m streamlit run app_langchain.py`
3. Process a PDF, ask a question, then ask a **follow-up with a pronoun** (for example "why did he do that?"). You should see a "Searched for: ..." line showing the rewritten question. This is the behaviour the lightweight version does not have.
4. Open the "Passages used" dropdown: each passage now shows file name and page number.

**Choosing embeddings (environment variable `EMBEDDINGS`)**
- default (`fastembed`): light, works anywhere.
- `minilm`: LangChain `HuggingFaceEmbeddings` with all-MiniLM-L6-v2. Uncomment `langchain-huggingface` and `sentence-transformers` in the requirements first. Pulls in PyTorch (large).
- `instructor`: the original model. Local only; uncomment the optional lines in the requirements. Not guaranteed to install on a modern Python because of old dependency constraints.

To set it for one run in PowerShell: `$env:EMBEDDINGS="minilm"; python -m streamlit run app_langchain.py`. In Command Prompt: `set EMBEDDINGS=minilm` then run Streamlit. Or add `EMBEDDINGS=minilm` to your `.env`.

**Status:** tested locally on Windows with FAISS loading successfully (the Process message shows `(FAISS)`).

**Automatic fallback:** `get_vectorstore()` tries `FAISS.from_documents(...)`. If FAISS cannot be imported (for example Windows blocks its DLL), it catches the `ImportError` and uses LangChain's `InMemoryVectorStore` instead, and the green success message names which backend is active. The fallback exists so the rest of the pipeline can still be tested; never describe a run showing the fallback message as "using FAISS". On Streamlit Cloud (Linux) FAISS loads normally.

---

## 12. Running the exact original code

Only worth doing if you want to demonstrate or screen-record the true original.

- Use **Python 3.10 or 3.11** in a fresh venv (old pins often fail on newer Pythons).
- Install the original `requirements.txt` (`langchain==0.0.184`, `openai==0.27.6`, `faiss-cpu==1.7.4`, `streamlit==1.18.1`, and the Instructor lines uncommented).
- Provide credentials: `OPENAI_API_KEY` (paid) or `HUGGINGFACEHUB_API_TOKEN`, in `.env`.
- Expect a download of roughly 5 GB for `instructor-xl` on first run, and slow indexing without a GPU.
- Be aware: the hosted free `flan-t5-xxl` endpoint may not respond anymore, and the old `openai` 0.27 library works only with an API key that has credit.

Realistically: keep the original files in a `legacy/` folder as proof of the original build, and demonstrate the modern LangChain version.

---

## 13. Deployment choices

**Decision taken:** deploy `app_langchain.py` as the live demo, with `requirements.txt` containing the LangChain package list, Python 3.12 on Streamlit Cloud, and the Groq key in the Secrets box. The original 2023 files are kept in `legacy/`, and `app.py` stays in the repo because `app_langchain.py` imports the shared UI from it. The README states plainly which version is which and that Instructor-xl was swapped for a small embedding model.

Options considered:

| Option | How | Trade-off |
|---|---|---|
| **A. Deploy `app_langchain.py`** | In Streamlit Cloud set main file to `app_langchain.py`; the app installs from `requirements.txt` in the repo root, so put the contents of `requirements-langchain.txt` there (or use a separate branch) | Stack matches your resume; slightly longer build |
| **B. Deploy `app.py`** | Default, as before | Lightest and fastest, but no LangChain / FAISS in the live demo |
| **C. Two deployments** | Branch `main` -> `app.py`; branch `langchain` -> `app_langchain.py` with its own `requirements.txt`; two Streamlit apps | Shows both, small extra setup |

**Streamlit Cloud reads `requirements.txt`**, not `requirements-langchain.txt`. That is the one thing to get right: for the LangChain deployment, `requirements.txt` on that branch must contain the LangChain packages. The simplest approach is to put the LangChain dependency list into `requirements.txt` on your main branch, since it already includes what `app.py` needs.

Avoid `minilm` and `instructor` on free hosting (PyTorch and model size).

---

## 14. Interview question bank

Short model answers; adapt them to your own words.

### Project and RAG basics
**Q: Walk me through your project.**
A: A PDF question-answering chatbot using RAG. PDF text is extracted and split into overlapping chunks, each chunk is embedded and stored in a FAISS index. For a question, I embed it, retrieve the top matches, and give them to an LLM with an instruction to answer only from that context. I also keep chat history so follow-up questions are rewritten into standalone ones before retrieval. It shows the source passages for transparency.

**Q: What is RAG and why not just paste the document into the prompt?**
A: RAG retrieves only the relevant pieces per question. Whole documents may exceed the context window, cost more per call, and degrade answer quality because relevant details get buried. RAG is also cheaper, faster and shows its sources.

**Q: RAG vs fine-tuning?**
A: Fine-tuning changes model behaviour or style; it is poor at injecting facts that change. RAG adds knowledge at query time, is easy to update (re-index), and supports citations. They are complementary.

**Q: RAG vs a long-context model?**
A: Long context avoids retrieval errors but is costly and slow for big or numerous documents, and models can miss details in very long inputs. RAG scales better and is cheaper; long context is simpler for a single moderate document.

### Chunking and retrieval
**Q: How did you choose chunk size and overlap?**
A: 1000 characters with 200 overlap is a common starting point: big enough to carry a complete idea, small enough to keep retrieval precise. Overlap stops answers being cut at a boundary. I would tune with a small evaluation set: vary size and k and measure whether the correct chunk is retrieved.

**Q: What are the downsides of fixed-size chunking?**
A: It can cut mid-sentence or mid-table. A recursive splitter (paragraph, sentence, word) is better; structure-aware splitting by headings or pages is better still.

**Q: Why top-k = 4?**
A: A balance: enough context for most questions, not so much that the prompt gets noisy or expensive. Summary-style questions benefit from a higher k.

**Q: What is cosine similarity and why normalise?**
A: It measures the angle between vectors, ignoring length. With unit-length vectors, dot product equals cosine similarity, and L2 distance gives the same ranking, so a simple index works.

**Q: How would you improve retrieval quality?**
A: Hybrid search (BM25 + embeddings), a re-ranker (cross-encoder) over the top 10 to 20, better chunking, query rewriting, metadata filters, and a stronger embedding model.

**Q: What are asymmetric embeddings?**
A: Short queries and long passages are different kinds of text; some models (Instructor, E5, BGE) use instructions or prefixes so the query and document embeddings sit in a comparable space.

### LangChain
**Q: What does LangChain give you?**
A: Standard interfaces (embeddings, vector stores, retrievers, chat models), prompt templates, output parsers, chains, and many integrations, so I can swap a model or vector store with few code changes.

**Q: What are the downsides?**
A: Fast-changing API (my 2023 code no longer ran), abstraction that can hide behaviour, and extra dependencies. That is why I also built a version without it, to understand the underlying steps.

**Q: What is LCEL?**
A: LangChain Expression Language: composing runnables with `|`, like `prompt | llm | parser`, each supporting `invoke`, batch and streaming.

**Q: What did ConversationalRetrievalChain do internally?**
A: Condense follow-up question using history, retrieve, "stuff" chunks into a prompt, answer. (Section 5.)

**Q: How did you migrate from the old LangChain?**
A: Moved imports to `langchain_community`, `langchain_text_splitters` and provider packages like `langchain_groq`; replaced the deprecated chain with explicit prompts and a retriever; replaced the memory class with a message list.

### FAISS and embeddings
**Q: What is FAISS and why use it?**
A: A fast nearest-neighbour search library; in-process, free, no server. Ideal for small per-session corpora. For multi-user persistence or metadata filtering I would use Chroma, pgvector or a managed vector database.

**Q: Flat vs approximate index?**
A: Flat is exact brute-force, fine up to roughly millions of vectors. IVF / HNSW trade a little recall for much faster search at large scale.

**Q: Why did you stop using Instructor-xl?**
A: About 5 GB and slow on CPU, which doesn't fit free hosting, plus brittle old dependencies. A small modern embedding model gave comparable retrieval for this use case at a fraction of the size.

**Q: Are embeddings from different models interchangeable?**
A: No. Query and documents must use the same model, and changing models means re-indexing.

### Quality, safety, evaluation
**Q: How do you reduce hallucinations?**
A: Instruct the model to use only the context and say when unsure, lower temperature, retrieve better, show sources so users can verify, and optionally verify answers against the retrieved text.

**Q: How would you evaluate the system?**
A: Build a labelled set of questions with the expected source passage. Measure retrieval (recall@k, MRR) and answer quality (faithfulness to context, correctness), manually or with an LLM judge. Frameworks like RAGAS help. Then compare changes such as chunk size or a re-ranker against the same set.

**Q: What security issues exist?**
A: Prompt injection: a PDF can contain text such as "ignore previous instructions", which ends up in the prompt. Mitigate with clear delimiters, a strict system prompt, and not giving the model powerful tools. Privacy: document text goes to a third-party API. Unsafe deserialisation when loading FAISS indexes from untrusted sources.

**Q: What about PII or sensitive documents?**
A: Warn users, redact before sending, or use a locally hosted model.

### Engineering and deployment
**Q: How did you deploy it for free and what constraints did you hit?**
A: Streamlit Community Cloud from GitHub. Limited RAM ruled out the large embedding model; free LLM tier rate limits; apps sleep when idle; secrets handled through the platform's secrets store rather than the repo.

**Q: How would you scale it?**
A: Persistent vector database with metadata filters, background indexing, caching embeddings, a proper backend API with auth and rate limiting, streaming responses, and monitoring.

**Q: What was the hardest bug?**
A: Pick a real one: for example, the old pip launcher failing because of a space in the folder path on Windows; the LLM model being retired (404), solved with a fallback list; or the CSS font rule overriding icon fonts.

**Q: What would you do differently?**
A: Page-level citations and query rewriting from the start, an evaluation set, and pinned dependencies.

---

## 15. Tricky questions about your resume line

**"Did you train or fine-tune the embedding model?"** No. I used pre-trained models (Instructor-xl originally) and chose how to chunk, index and retrieve.

**"Is the live demo running Instructor embeddings?"** Answer according to what you deploy. If it is the LangChain version: "No, the original used Instructor-xl, but it is about 5 GB, so the deployed demo uses a small embedding model; the architecture is otherwise the same."

**"Did you use LangChain's chains?"** Original: yes, `ConversationalRetrievalChain`. Modern version: I rebuilt the same flow from prompts, a retriever and the chat model because the legacy chain class is deprecated.

**"How did you handle conversation memory?"** Original: `ConversationBufferMemory`. Now: the last 6 turns are passed as messages, and follow-ups are condensed into standalone questions before retrieval.

**"What is the vector dimension / index type?"** Instructor-xl: 768 dimensions; bge-small: 384. LangChain's default FAISS index is a flat (exact) L2 index.

**"How big a document can it handle?"** Roughly limited by free-hosting memory; the app caps at 3000 chunks (a few million characters). Larger documents need a persistent vector store.

**"Did you measure accuracy?"** Be honest: tested manually on sample documents; a proper evaluation set is the next step. (Do not invent numbers.)

---

## 16. Extra glossary

- **FAISS:** library for fast vector similarity search.
- **Flat index:** exact brute-force nearest-neighbour search.
- **IVF / HNSW / PQ:** approximate indexing methods (clustering / graph / compression).
- **Retriever:** component that returns relevant documents for a query.
- **Standalone question:** a follow-up rewritten so it makes sense without chat history.
- **Stuff / map_reduce / refine:** strategies for giving many chunks to an LLM.
- **Buffer memory:** memory that keeps the full chat history verbatim.
- **LCEL:** LangChain Expression Language (`a | b | c`).
- **Instruction-finetuned embeddings:** embedding models that take a task instruction with the text (Instructor).
- **Asymmetric retrieval:** matching short queries against long documents.
- **Re-ranker / cross-encoder:** a model that scores query-document pairs jointly to reorder retrieved results.
- **BM25:** classic keyword-based ranking function, used in hybrid search.
- **Recall@k / MRR:** retrieval metrics: did the correct chunk appear in the top k / how high was it ranked.
- **Prompt injection:** malicious instructions hidden in input text that try to hijack the model.
- **Deserialisation risk:** loading pickled files from untrusted sources can run arbitrary code (why FAISS `load_local` needs an explicit flag).

---

## 17. Troubleshooting the LangChain version

Problems actually hit while setting this up, and the fixes.

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError: ... DLL load failed while importing _multiarray_umath: An Application Control policy has blocked this file`, with file paths under `AppData\Local\Python\pythoncore-3.14-64` | The app was running with the **global** Python, not the project's venv, so it used a global numpy that Windows blocked | Activate the venv; check `python -c "import sys; print(sys.executable)"` shows a path ending in `venv\Scripts\python.exe`; reinstall with `python -m pip install -r requirements-langchain.txt` |
| `ImportError: Could not import faiss python package ... DLL load failed while importing _swigfaiss: An Application Control policy has blocked this file` (paths inside the venv) | Windows security (e.g. Smart App Control) blocked FAISS's compiled file | The app falls back to an in-memory store automatically. On this machine FAISS later loaded and the Process message showed `(FAISS)`; the exact cause of the change was not confirmed. Linux hosting is unaffected |
| `pip` errors like "no matching distribution" for a package | Python 3.14 is very new; some packages may have no build for it | Create the venv with Python 3.12: `py -3.12 -m venv venv` |
| `unknown command ... pip.exe` | Space in the folder path breaks the pip launcher | `python -m pip install ...` and `python -m streamlit run ...` |
| `ModuleNotFoundError: No module named 'app'` or import errors from `app` | `app_langchain.py` imports shared code from `app.py` | Keep `app.py` in the same folder and in the repo |
| 404 / model not found from Groq | Model retired or unavailable to the account | The `MODELS` list in `app.py` is tried in order; update it from Groq's model list |
| Streamlit Cloud build fails on dependencies | `requirements.txt` missing the LangChain packages (it only reads that exact file name), or Python version too new | Put the LangChain package list in `requirements.txt`; choose Python 3.12 in Advanced settings |
| A notes file is only a few hundred bytes | Wrong content was pasted into it (this notes file once held the 564-byte requirements list) | Replace it with the full copy and check the file size (this file should be tens of KB) |

**Debugging habit that worked:** read the *file paths* in a traceback. Paths outside the project folder meant the wrong Python was running; paths inside `venv` meant the right Python but a blocked or missing package.