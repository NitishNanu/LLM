import os
import sys
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017/")

MODEL = "openai/gpt-oss-20b"

if GROQ_API_KEY in (None, "", "your-api-key"):
    sys.exit("Please set your GROQ_API_KEY in the .env file.")