# Chat with your PDFs: Project Notes

A complete reference for the project: what it is, how it works, why each choice was made, how to run and deploy it, and how to talk about it in interviews.

---

## Table of contents

1. [Project summary](#1-project-summary)
2. [What is RAG (and why this project uses it)](#2-what-is-rag-and-why-this-project-uses-it)
3. [Architecture and data flow](#3-architecture-and-data-flow)
4. [Tech stack](#4-tech-stack)
5. [Repository layout](#5-repository-layout)
6. [Code walkthrough, function by function](#6-code-walkthrough-function-by-function)
7. [Key parameters and how to tune them](#7-key-parameters-and-how-to-tune-them)
8. [The UI layer](#8-the-ui-layer)
9. [Running locally (Windows / VS Code)](#9-running-locally-windows--vs-code)
10. [Deploying for free](#10-deploying-for-free)
11. [What changed from the original 2023 version](#11-what-changed-from-the-original-2023-version)
12. [Known limitations](#12-known-limitations)
13. [Troubleshooting log (problems actually hit)](#13-troubleshooting-log-problems-actually-hit)
14. [Possible improvements](#14-possible-improvements)
15. [Interview and portfolio talking points](#15-interview-and-portfolio-talking-points)
16. [Glossary](#16-glossary)

---

## 1. Project summary

**What it does:** the user uploads one or more text-based PDFs, clicks Process, and then asks questions in plain language. The app finds the most relevant parts of the documents and has a large language model (LLM) write an answer based only on those parts. Each answer comes with a "Passages used to answer" dropdown showing the exact text the model was given.

**Pattern used:** Retrieval-Augmented Generation (RAG).

**Origin:** an original project from about 2023, built with LangChain, OpenAI / Hugging Face models and an Instructor embedding model. It was rebuilt in December 2026 on a free stack so it can run as a public demo at no cost.

**Which file is which (three versions live in the repo):**
- `legacy/`: the untouched original 2023 build (LangChain 0.0.184, FAISS, Instructor-xl).
- `app_langchain.py`: the same architecture on current libraries (LangChain + FAISS + Groq + a small embedding model). **This is the version deployed as the live demo.** Covered in detail in `LANGCHAIN_VERSION_NOTES.md`.
- `app.py`: a minimal rebuild with no framework (numpy instead of FAISS). It also holds the shared UI code (CSS, header, step cards) that `app_langchain.py` imports, so it must stay in the repo.

Sections 3 to 8 of this file describe `app.py` internals; most ideas (chunking, embeddings, retrieval, prompt) are identical in `app_langchain.py`, which just uses LangChain objects for them.

**Goal of the rebuild:**
- Works on today's libraries (the 2023 pins no longer run).
- Costs nothing to host or run.
- Light enough for free hosting (small RAM budget).
- Looks clean enough for a portfolio.

---

## 2. What is RAG (and why this project uses it)

### The problem
An LLM only knows what it learned in training. It has never seen your PDF. You also can't paste a whole long document into every question: models have a limited context window, and long inputs are slow and costly.

### The idea
**Retrieve** only the few relevant pieces of the document for each question, then **augment** the prompt with them, so the LLM can **generate** a grounded answer.

### Why it's a good fit here
- The model answers from your document instead of guessing from memory, which cuts down on made-up answers.
- It scales to long documents, because only a few chunks are sent per question.
- It's transparent: you can show the sources used.

### The two phases

**Indexing (happens once, when you click Process):**
1. Extract text from the PDFs.
2. Split the text into overlapping chunks.
3. Convert each chunk into an embedding (a list of numbers capturing its meaning).
4. Store the chunks and their embeddings in memory.

**Querying (happens on every question):**
1. Convert the question into an embedding with the same model.
2. Compare it to every chunk embedding and pick the closest ones.
3. Put those chunks into the prompt as context.
4. The LLM writes the answer using only that context.

---

## 3. Architecture and data flow

```
 INDEXING (on "Process")
 ------------------------
 PDF files
    |  pypdf: extract_text() per page
    v
 One long text string
    |  get_text_chunks(): size 1000, overlap 200
    v
 List of chunks
    |  fastembed (bge-small-en-v1.5): embed()
    v
 Matrix of normalised vectors  (one row per chunk)
    |
    v
 st.session_state.index = {"chunks": [...], "vectors": matrix}


 QUERYING (on each question)
 ---------------------------
 User question
    |  embed()  (same model)
    v
 Question vector
    |  index["vectors"] @ question_vector  -> similarity scores
    |  argsort, take top k = 4
    v
 4 most relevant chunks  ("sources")
    |  built into a system prompt + last 6 chat messages + the question
    v
 Groq API (Llama / GPT-OSS models)
    |
    v
 Answer text  +  sources shown in an expander
```

**Where state lives:** everything is held in Streamlit's `st.session_state`, which is per visitor, per browser session, and kept in server memory. Refreshing the page clears it. There is no database and no file storage.

---

## 4. Tech stack

| Layer | Tool | Role | Why chosen |
|---|---|---|---|
| Language | Python 3.10+ | Everything | Standard for ML / AI work |
| UI framework | **Streamlit** | Web UI, file upload, chat widgets, session state | Fastest way to turn a Python script into a web app; free hosting via Streamlit Community Cloud |
| PDF parsing | **pypdf** | Extract text from PDFs | Pure Python, maintained successor to PyPDF2 |
| Embeddings | **fastembed** with `BAAI/bge-small-en-v1.5` | Turn text into vectors | Runs on CPU using ONNX (no PyTorch), small download, fits free-tier RAM. The old `instructor-xl` needed several GB |
| Vector search | **numpy** | Cosine similarity and top-k | At this scale (thousands of chunks) a matrix multiply is instant, so no vector database is needed |
| LLM | **Groq API**, models tried in order: `llama-3.3-70b-versatile`, `openai/gpt-oss-20b`, `llama-3.1-8b-instant` | Writes the final answer | Free tier, very fast inference, no card needed |
| Config / secrets | **python-dotenv**, Streamlit secrets | Keep the API key out of code | `.env` locally, Secrets box when deployed |
| Hosting | **Streamlit Community Cloud** | Public URL | Free, deploys straight from GitHub |
| Source control | **Git + GitHub** | Version history, deployment source | Streamlit redeploys on every push |
| Styling | Custom CSS injected through `st.markdown` + `.streamlit/config.toml` theme | Warm, clean look | Streamlit's default styling is generic |

`requirements.txt` is deliberately unpinned: `streamlit`, `pypdf`, `python-dotenv`, `numpy`, `fastembed`, `groq`. (For long-term stability you could pin versions once everything works; see Improvements.)

---

## 5. Repository layout

```
LLM-Chatbot-for-PDFs/
|-- app_langchain.py          # LangChain + FAISS version (the deployed demo)
|-- app.py                    # minimal no-framework version + shared UI code (CSS, header)
|-- requirements.txt          # what Streamlit Cloud installs (LangChain version's packages)
|-- requirements-langchain.txt# same list plus commented optional lines (reference copy)
|-- README.md                 # public-facing description + demo link
|-- PROJECT_NOTES.md          # this file (general notes, minimal version)
|-- LANGCHAIN_VERSION_NOTES.md# LangChain / FAISS / Instructor notes, comparison, interview prep
|-- legacy/                   # original 2023 files, untouched (app.py, htmlTemplates.py, requirements.txt)
|-- .gitignore                # keeps .env, venv/, __pycache__/, secrets.toml out of Git
|-- .env                      # LOCAL ONLY: GROQ_API_KEY=... (never committed)
|-- .streamlit/
|   |-- config.toml           # theme colours (committed)
|   `-- secrets.toml          # LOCAL ONLY if you ever use it (never committed)
|-- samples/
|   `-- (a small text-based PDF for visitors to try)
`-- venv/                     # local virtual environment (never committed)
```

`htmlTemplates.py` from the original project is no longer used by the current apps. The original copy is kept in `legacy/` as a record of the 2023 build.

---

## 6. Code walkthrough, function by function

Everything lives in `app.py`. Order below follows the file.

### Constants
- `MODELS`: list of Groq model IDs. The app tries them in order and uses the first that works. Groq retires models over time, and the original single model name caused a 404 error, hence the list.
- `EMBED_MODEL`: `"BAAI/bge-small-en-v1.5"`. A small English embedding model producing 384-dimension vectors.
- `MAX_CHUNKS = 3000`: upload guard. At roughly 800 new characters per chunk, this caps documents at a couple of million characters so a huge upload can't exhaust free-tier memory.
- `STYLE`: one big CSS string injected at startup (see UI section).

### `get_embedder()`
Decorated with `@st.cache_resource`. Loads the embedding model once per server process and reuses it. Without the cache, the model would reload on every Streamlit rerun (every click), which is very slow.

### `get_api_key()`
Looks for the Groq key in this order:
1. `st.secrets["GROQ_API_KEY"]` (used when deployed)
2. Environment variable `GROQ_API_KEY` (loaded from `.env` locally via `load_dotenv()`)
3. `st.session_state["user_key"]` (the sidebar text box, for visitors who bring their own key)

The first two are wrapped in a try/except because `st.secrets` raises an error if no secrets file exists.

### `get_pdf_text(pdf_docs)`
Loops over every uploaded PDF and every page, calling `page.extract_text()`. Returns one long string. `or ""` handles pages with no extractable text. Scanned (image-only) PDFs produce an empty string, because there is no OCR.

### `get_text_chunks(text, size=1000, overlap=200)`
Slices the text into pieces of up to 1000 characters, moving forward 800 characters each time (size minus overlap), so neighbouring chunks share 200 characters. Overlap prevents an answer from being cut in half by a chunk boundary. Chunks that are empty after stripping are dropped.

This is a simple character-based splitter. It can cut mid-sentence; see Improvements.

### `embed(texts)`
Runs the fastembed model, stacks the results into a float32 numpy matrix, and **L2-normalises** each row (divides by its length). After normalising, the dot product of two vectors equals their **cosine similarity**, so ranking is a single matrix multiplication.

### `build_index(chunks)`
Returns a dict `{"chunks": chunks, "vectors": embed(chunks)}`. This is the entire "vector store". It is stored in `st.session_state.index`.

### `retrieve(index, question, k=4)`
1. Embeds the question.
2. `index["vectors"] @ q` gives a similarity score for every chunk at once.
3. `np.argsort(scores)[::-1][:k]` takes the indices of the top k scores.
4. Returns those chunk texts.

### `answer(index, question, history)`
1. Creates a Groq client with the API key.
2. Calls `retrieve` to get the sources.
3. Builds the message list:
   - a **system message** telling the model to use only the provided context and to say so if the answer isn't there, followed by the retrieved chunks;
   - the **last 6 chat messages** (role and content only) for conversational memory;
   - the new **user question**.
4. Loops through `MODELS`, calling `client.chat.completions.create(..., temperature=0.3)`.
   - On success, returns `(reply, sources)`.
   - If an error message contains the word "model" (retired or no access), it tries the next model.
   - Any other error (rate limit, bad key, network) is raised immediately so the UI can show it.

### `show_sources(sources)`
Renders the "Passages used to answer" expander with each chunk as plain text.

### `render_header()` / `render_steps()`
Inject the title block and the three Upload / Process / Ask cards as HTML. `render_steps` shows only before a document has been processed.

### `main()`
Streamlit re-runs the whole script from top to bottom on every interaction, so `main()` is written to rebuild the page each time from `st.session_state`.

Order of operations:
1. `load_dotenv()`, set page config, inject CSS.
2. Initialise `index` and `chat_history` in session state.
3. **Sidebar:** API key box (only if no key found), file uploader, Process button, Clear chat button, "How it works" expander.
   - Process: extract text, chunk, check for empty text or too many chunks, then `build_index` and reset the chat.
4. Render the header.
5. Re-render all past messages from `chat_history`.
6. If the chat is empty, show the step cards (no index yet) or a "ready" hint (index exists).
7. `st.chat_input`: if the user submits a question and an index and key exist, display the question, call `answer(...)` inside a spinner, show the reply and sources, and append both messages to `chat_history`.

---

## 7. Key parameters and how to tune them

| Parameter | Current | Effect of raising | Effect of lowering |
|---|---|---|---|
| Chunk size | 1000 chars | More context per chunk, but less precise matching | More precise, but facts may be split apart |
| Overlap | 200 chars | Fewer boundary cuts, more duplicate text | Risk of splitting an answer across chunks |
| `k` (chunks retrieved) | 4 | More context, so better for broad questions, but slower, costs more tokens and adds noise | Faster and focused, but may miss info |
| `temperature` | 0.3 | More varied, creative answers | More deterministic, better for factual Q&A |
| History window | last 6 messages | Better follow-ups, more tokens | Cheaper, forgets earlier turns |
| `MAX_CHUNKS` | 3000 | Allows bigger documents, more RAM | Safer on small hosts |

Good first experiments: try `k = 6` for summary-style questions, and chunk size 600 for documents full of short facts.

---

## 8. The UI layer

### Theme (`.streamlit/config.toml`)
Sets base light mode, primary colour terracotta `#C96442`, background `#FAF9F5`, secondary background `#F3EFE6`, text `#2B2A27`. Streamlit applies these to its built-in widgets. Also disables usage stats gathering.

### Custom CSS (`STYLE` in `app.py`)
Injected with `st.markdown(STYLE, unsafe_allow_html=True)`.
- Fonts: Inter for body, Source Serif 4 for headings (imported from Google Fonts).
- Soft radial gradient at the top of the page.
- Streamlit's toolbar, Deploy button, menu and footer hidden.
- Content column capped at 800px.
- Sidebar, upload box, buttons, chat bubbles, chat input and expanders restyled.
- Chat avatars hidden; user messages get a tinted bubble and assistant messages a white card, using the `:has()` selector.

### Lesson learned: do not override icon fonts
An early version applied `font-family: Inter` to `[class*="st-"]`. That also hit Streamlit's icon elements, so the upload and arrow icons rendered as literal text ("upload", "_arrow_right"). The fix applies the font only to normal text elements and explicitly keeps `Material Symbols Rounded` on `[data-testid="stIconMaterial"]`.

### Caveat
The CSS targets Streamlit's internal `data-testid` names. They can change between Streamlit versions, so after a major upgrade, re-check the look.

---

## 9. Running locally (Windows / VS Code)

1. Open the project folder in VS Code. Terminal > New Terminal.
2. Create the virtual environment: `python -m venv venv`
3. Activate it: `venv\Scripts\activate` (Mac/Linux: `source venv/bin/activate`). You should see `(venv)` in the prompt.
   - If PowerShell blocks scripts: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, or switch the terminal to Command Prompt.
4. Install dependencies: `python -m pip install -r requirements.txt`
5. Create `.env` next to `app.py` containing: `GROQ_API_KEY=your_key_here` (no quotes, no spaces around `=`).
6. Run: `python -m streamlit run app.py`
7. Open `http://localhost:8501`. Stop with Ctrl + C.

**Use `python -m pip` and `python -m streamlit`, not bare `pip` / `streamlit`.** This project lives in a folder path containing a space ("Past Projects"), which breaks the `pip.exe` launcher inside the venv on Windows. Going through `python -m` avoids it.

**First run:** the first Process downloads the embedding model (roughly 100+ MB) and takes longer. Later runs reuse it.

---

## 10. Deploying for free

### Prepare the repo
- `.gitignore` contains `.env`, `venv/`, `__pycache__/`, `.streamlit/secrets.toml`.
- Commit `app.py`, `requirements.txt`, `.streamlit/config.toml`, `README.md`, `samples/`.
- Confirm on GitHub that `.env` is NOT present.

### Streamlit Community Cloud
1. Go to share.streamlit.io and sign in with GitHub.
2. Create app, pick the repo, branch `main`, main file `app_langchain.py` (or `app.py` for the minimal version), and choose an app URL. Streamlit Cloud installs only from `requirements.txt`, so that file must contain the packages the chosen app needs (the LangChain list works for both). In Advanced settings pick Python 3.12 if offered.
3. Advanced settings > Secrets: `GROQ_API_KEY = "your_key_here"` (quotes required here).
4. Deploy. First build takes a few minutes.
5. Test with the sample PDF.

### Updating
`git add .`, `git commit -m "message"`, `git push`. Streamlit redeploys automatically.

### Showing it on a portfolio
- Link button to the `.streamlit.app` URL (simplest, best on mobile).
- Or an iframe: `<iframe src="https://your-app.streamlit.app/?embed=true" style="width:100%;height:750px;border:0;"></iframe>`

### Operational realities of free hosting
- **Sleeping:** idle apps go to sleep; the first visitor must click a wake-up button and wait about 30 seconds. Wake it before sharing the link.
- **Memory:** limited RAM, which is why the small embedding model matters.
- **Shared key:** all visitors use your Groq key and its rate limits. If it gets heavy use, remove the secret so visitors enter their own key in the sidebar.
- **Privacy:** uploaded text is sent to Groq to produce answers. Tell visitors not to upload sensitive documents.
- **Session-only data:** nothing is stored. Refresh and the processed document is gone.

---

## 11. What changed from the original 2023 version

| Area | Original | Now | Reason |
|---|---|---|---|
| Orchestration | LangChain 0.0.184 (`ConversationalRetrievalChain`, `ConversationBufferMemory`) | Plain Python functions | LangChain's API changed heavily; the retrieval logic is small enough to write directly, so there is less to break |
| Embeddings | OpenAI embeddings or `hkunlp/instructor-xl` (Hugging Face) | fastembed `bge-small-en-v1.5` | instructor-xl needs several GB of RAM and PyTorch; too big for free hosting |
| Vector store | FAISS (`faiss-cpu`) | numpy matrix multiply | Unnecessary dependency at this scale |
| LLM | OpenAI `ChatOpenAI` (paid) or HF Hub `flan-t5-xxl` | Groq-hosted Llama / GPT-OSS | Free tier; the old HF endpoint was unreliable |
| PDF library | PyPDF2 3.0.1 | pypdf | PyPDF2 is deprecated in favour of pypdf |
| UI | Custom HTML templates (`htmlTemplates.py`) with externally hosted avatar images | `st.chat_message` + custom CSS | Avatar links had died; Streamlit's native chat renders markdown properly |
| Sources | Not shown | "Passages used" expander | Transparency, good demo value |
| Secrets | `.env` only | `.env`, Streamlit secrets, or sidebar key | Works locally and deployed |
| Dependencies | Pinned to 2023 versions | Unpinned latest | Old pins don't install on current Python |

**One behaviour that was lost:** the original `ConversationalRetrievalChain` first rewrote a follow-up question into a standalone question before retrieval. The new version embeds the user's raw question. See Limitations.

---

## 12. Known limitations

1. **No OCR:** scanned or image-only PDFs yield no text and show an error.
2. **Follow-up questions retrieve poorly in `app.py`** (fixed in `app_langchain.py`, which rewrites follow-ups into standalone questions first). A question like "and what about the second one?" is embedded as-is, so retrieval has no idea what "the second one" refers to. The chat history helps the LLM, but not the search step.
3. **No page citations.** Sources show chunk text but not which file or page it came from, because page boundaries are lost when all text is joined.
4. **Simple chunking** can split mid-sentence or mid-table.
5. **English-oriented embedding model.** Other languages will retrieve less well.
6. **Tables and layout** are flattened by text extraction, so numeric tables may come out jumbled.
7. **No persistence:** the index is rebuilt for every session and lost on refresh.
8. **Shared rate limits** on the free Groq key.
9. **Hallucination is reduced, not eliminated.** The prompt instructs the model to stay in context, but it can still be wrong.
10. **Unpinned dependencies** mean a future library update could break the app.
11. **CSS depends on Streamlit internals** and may need a touch-up after upgrades.

---

## 13. Troubleshooting log (problems actually hit)

| Symptom | Cause | Fix |
|---|---|---|
| `ERROR: unknown command ".../venv/Scripts/pip.exe"` and then `streamlit` not recognised | Space in the folder path ("Past Projects") breaks the pip launcher, so nothing got installed | Use `python -m pip install -r requirements.txt` and `python -m streamlit run app.py` |
| Error 404 `model llama-3.1-8b-instant does not exist or you do not have access` | Groq retired or restricted that model | `MODELS` list with automatic fallback; check current names at console.groq.com/docs/models |
| User avatar shows "image not found" | Old imgbb image link is dead | Removed avatars and HTML templates |
| Raw `**bold**` and `\|table\|` text in answers | Old template escaped text and inserted it as HTML | Switched to `st.markdown` inside `st.chat_message` |
| Icons showing as text ("upload", "_arrow_right") overlapping labels | CSS font rule overrode the icon font | Scoped font rule and restored `Material Symbols Rounded` for icons |
| PowerShell: "running scripts is disabled" when activating venv | Execution policy | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` or use Command Prompt |
| Sidebar asks for API key even though `.env` exists | `.env` misnamed (e.g. `.env.txt`) or not next to `app.py` | Rename / move it; restart the app |
| `ImportError: DLL load failed while importing _multiarray_umath: An Application Control policy has blocked this file` (traceback paths under `AppData\Local\Python\...`, not the project) | The app ran with the global Python, not the venv (venv not activated), and Windows blocked that numpy install | Activate the venv (`venv\Scripts\activate`, prompt shows `(venv)`); confirm with `python -c "import sys; print(sys.executable)"` that the path contains `venv\Scripts\python.exe`; install with `python -m pip install ...` |
| `Could not import faiss python package ... DLL load failed while importing _swigfaiss: An Application Control policy has blocked this file` | Windows (e.g. Smart App Control) blocked FAISS's compiled file | `app_langchain.py` falls back to an in-memory store automatically. On this machine FAISS later loaded (the Process message showed `(FAISS)`); the exact cause of the change was not confirmed. Linux hosting (Streamlit Cloud) does not have this problem |
| Python 3.14 package problems | Very new Python; some packages lack builds | Use Python 3.12 locally (`py -3.12 -m venv venv`) and choose 3.12 on Streamlit Cloud |
| Notes file shows tiny size / wrong content | Wrong content pasted into the file | Replace the file with the full copy and check its size |

**General debugging approach used:** read the exact error text, check whether it comes from the library, the network or Groq's API, then change one thing at a time.

---

## 14. Possible improvements

**Quality of answers**
- **Query rewriting:** before retrieval, ask the LLM to turn a follow-up into a standalone question using the chat history. Restores the lost original behaviour.
- **Page and file citations:** chunk per page, store `(file, page)` metadata with each chunk, and display it under the sources.
- **Better chunking:** split on paragraphs / sentences (a recursive splitter) instead of fixed characters.
- **Re-ranking:** retrieve 10 chunks, then re-rank with a cross-encoder and keep the best 4.
- **Hybrid search:** combine keyword search (BM25) with embeddings.

**Features**
- Streaming answers (token by token).
- Summarise-document button.
- Download chat as text.
- OCR support (e.g. Tesseract) for scanned PDFs.
- Support for DOCX / TXT / web pages.
- Multilingual embedding model.

**Engineering**
- Pin dependency versions in `requirements.txt` once stable.
- Persist the index (e.g. FAISS or Chroma on disk) to avoid re-processing.
- Unit tests for chunking and retrieval.
- Per-visitor rate limiting.
- Evaluation: a small set of question / answer pairs to measure retrieval accuracy when tuning chunk size and `k`.

---

## 15. Interview and portfolio talking points

**30-second pitch**
"It's a RAG app that lets you chat with your PDFs. I extract text, split it into overlapping chunks, embed them with a small local model, and at question time I retrieve the closest chunks by cosine similarity and pass them to a Llama model on Groq to write an answer. It shows the source passages for every answer, and it's deployed free on Streamlit Cloud."

**Design decisions you can defend**
- *Why drop LangChain?* The 2023 version broke as the API evolved. The retrieval logic is about 15 lines, so writing it directly gave me fewer dependencies and full understanding of each step.
- *Why numpy instead of a vector database?* At a few thousand chunks, one matrix multiplication is instant. A database adds complexity with no benefit at this scale.
- *Why a small embedding model?* Free hosting has limited RAM. `bge-small` is a strong small model and runs on CPU without PyTorch, whereas `instructor-xl` needed several GB.
- *Why normalise vectors?* It makes dot product equal cosine similarity, so ranking is one matrix operation.
- *Why overlap in chunks?* So an answer isn't lost when it straddles a chunk boundary.
- *Why a model fallback list?* Hosted model catalogues change; the app survived a retired model by trying alternatives.
- *Why show sources?* Transparency and trust, and it lets users verify answers.

**Things you can honestly say you handled**
- Migrating a legacy project across breaking library changes.
- Resource-constrained deployment (memory, free tiers, cold starts).
- Secrets management across local and deployed environments.
- Debugging real-world issues (Windows path with spaces, API model retirement, CSS vs icon fonts).

**Questions to be ready for**
- "How would you evaluate retrieval quality?" (Build a question set, check whether the right chunk appears in the top k, then tune chunk size and k.)
- "How would you stop hallucination?" (Strict prompt, show sources, lower temperature, require citations, add an answer-grounding check.)
- "How would this scale to thousands of documents?" (Persistent vector DB such as FAISS / Chroma / pgvector, metadata filtering, background indexing, caching.)
- "What are the privacy implications?" (Text goes to a third-party API; mention options such as a locally hosted model.)
- "What would you improve first?" (Query rewriting for follow-ups and page-level citations.)

---

## 16. Glossary

- **RAG (Retrieval-Augmented Generation):** supplying an LLM with relevant retrieved text so its answer is grounded in your data.
- **LLM:** large language model; here, Llama / GPT-OSS models served by Groq.
- **Embedding:** a vector (list of numbers) representing the meaning of a piece of text. Similar meanings give nearby vectors.
- **Vector / vector store:** the embeddings and the structure that holds them. Here, a numpy matrix in memory.
- **Cosine similarity:** a measure of how aligned two vectors are; high means similar meaning. With normalised vectors it equals the dot product.
- **Chunk:** a slice of the document text (about 1000 characters) used as the unit of retrieval.
- **Overlap:** characters shared between neighbouring chunks (200) so context isn't cut off.
- **Top-k:** the k highest-scoring chunks (k = 4).
- **Context window:** the maximum amount of text a model can read in one request.
- **Prompt / system prompt:** the instructions and context sent to the model; the system prompt sets its role and rules.
- **Temperature:** controls randomness of output; low means more predictable.
- **Session state:** Streamlit's per-visitor memory that survives script reruns.
- **Rerun:** Streamlit re-executes the whole script on every interaction.
- **ONNX:** a portable model format that lets fastembed run models efficiently on CPU without PyTorch.
- **OCR:** optical character recognition; turning images of text into text.
- **Virtual environment (venv):** an isolated folder of Python packages for one project.
- **Secrets:** private configuration such as API keys, stored outside the code.
- **Hallucination:** when an LLM states something plausible but untrue.