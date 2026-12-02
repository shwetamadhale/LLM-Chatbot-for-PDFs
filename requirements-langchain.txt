# Dependencies for app_langchain.py (LangChain + FAISS version).
# Includes everything app.py needs too, because app_langchain.py imports from it.
streamlit
pypdf
python-dotenv
numpy
fastembed
groq
langchain-core
langchain-community
langchain-text-splitters
langchain-groq
faiss-cpu

# --- Optional, only for EMBEDDINGS=minilm (pulls in PyTorch, which is large) ---
# langchain-huggingface
# sentence-transformers

# --- Optional, only for EMBEDDINGS=instructor (the original model, local only) ---
# InstructorEmbedding
# sentence-transformers