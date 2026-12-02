# Chat with your PDFs

Upload a PDF and ask questions about it. Answers include the exact passages they came from.

**Live demo:** https://local-pdf-llm.streamlit.app/

## How it works
PDF text -> overlapping chunks -> embeddings (fastembed) -> similarity search -> answer written by Llama on Groq.

## Run locally
1. python -m venv venv, then activate it
2. python -m pip install -r requirements.txt
3. Add GROQ_API_KEY=your_key to a .env file
4. python -m streamlit run app.py

Built with Streamlit, fastembed, numpy and Groq.


## Versions
- app_langchain.py: LangChain + FAISS (live demo)
- app.py: minimal version with no framework (also holds shared UI code)
- legacy/: original 2023 build (LangChain, FAISS, Instructor-xl)

The deployed demo uses a small embedding model instead of Instructor-xl (about 5 GB) so it fits free hosting.


