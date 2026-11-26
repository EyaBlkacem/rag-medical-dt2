"""Teste quelles bibliothèques sont utilisables sur ce poste."""
import importlib

modules = [
    "numpy", "pymupdf", "langchain_text_splitters", "dotenv",
    "httpx", "requests", "groq", "streamlit",
    "onnxruntime", "tokenizers", "huggingface_hub", "fastembed",
]

for name in modules:
    try:
        importlib.import_module(name)
        print(f"OK       {name}")
    except Exception as e:
        reason = str(e).splitlines()[0][:80] if str(e) else type(e).__name__
        print(f"BLOQUÉ   {name}  ->  {reason}")