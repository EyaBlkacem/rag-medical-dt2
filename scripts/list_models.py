"""Liste les modèles de chat disponibles avec ta clé Groq."""
import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
models = sorted(m.id for m in client.models.list().data)

ignored = ("whisper", "guard", "tts", "orpheus", "playai", "embed")
for model_id in models:
    if not any(word in model_id.lower() for word in ignored):
        print(model_id)