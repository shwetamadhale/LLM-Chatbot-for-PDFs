# Chat with your PDFs

Upload a PDF and ask questions about it in plain language. Answers are written by an LLM from the most relevant passages of your document (Retrieval-Augmented Generation), and every answer shows the exact passages it used.

**Live demo:** _add your .streamlit.app link here after deploying_

> Free hosting puts idle apps to sleep. If you see a "get this app back up" button, click it and wait about 30 seconds. Please don't upload sensitive documents: the text is sent to a third-party API (Groq) to generate answers.

## Try it
Download `samples/` (a small text-based PDF), upload it in the sidebar, click **Process**, then ask something like "What is this document about?". Ask a follow-up with a pronoun ("why did he do that?") to see the question rewritten before searching.

## How it works
1. PDF pages are extracted and split into overlapping chunks (1000 characters, 200 overlap).
2. Each chunk is embedded with a small local model (`bge-small-en-v1.5` via fastembed).
3. Chunks are stored in a FAISS vector index.
4. Follow-up questions are rewritten into standalone questions using the chat history.
5. The closest 4 chunks are retrieved and passed to a Llama model on Groq, which answers using only that context.

## Versions in this repo
| Path | What it is |
|---|---|
| `app_langchain.py` | LangChain + FAISS version. **This is the live demo.** |
| `app.py` | Minimal version with no framework (numpy instead of FAISS). Also holds the shared UI code, so `app_langchain.py` needs it. |
| `legacy/` | The original 2023 build: LangChain 0.0.184, FAISS, Instructor-xl embeddings, Hugging Face Hub LLM. |

The original used `instructor-xl` embeddings (about 5 GB). The deployed demo uses a much smaller embedding model so it fits free hosting; the architecture is otherwise the same.

## Run locally
```
python -m venv venv
venv\Scripts\activate            (Mac/Linux: source venv/bin/activate)
python -m pip install -r requirements.txt
```
Create a `.env` file containing `GROQ_API_KEY=your_key_here` (free key at console.groq.com), then:
```
python -m streamlit run app_langchain.py
```
If the folder path contains a space, use `python -m pip` and `python -m streamlit` as above.

## Tech
Streamlit, LangChain, FAISS, fastembed, pypdf, Groq (Llama models), deployed on Streamlit Community Cloud.

## Notes
- `PROJECT_NOTES.md`: how the project works, parameters, deployment and troubleshooting.
- `LANGCHAIN_VERSION_NOTES.md`: the LangChain / FAISS / Instructor version, comparison with the original, and interview preparation.

## Known limitations
Scanned (image-only) PDFs are not supported (no OCR). Tables may extract poorly. Nothing is stored: refreshing the page clears the processed document. The free Groq key is shared, so heavy use may hit rate limits.