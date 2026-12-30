from datetime import datetime, timezone
from pymongo import MongoClient
from config import MONGO_URL

client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=5000)

db = client["groq_app"]
history = db["history"]

def save_chat(question: str, answer: str, reasoning: str):
    chat_history = {
        "question": question,
        "answer": answer,
        "reasoning": reasoning,
        "timestamp": datetime.now(timezone.utc)
    }

    history.insert_one(chat_history)

def get_history(limit: int = 10):
    records = history.find().sort("timestamp", -1).limit(limit)

    return list(records)[::-1]  # Reverse the list to show the oldest first