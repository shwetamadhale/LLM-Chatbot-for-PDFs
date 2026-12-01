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