from datetime import datetime, timezone
from pymongo import MongoClient
from config import MONGO_URL

client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=5000)

db = client["groq_app"]
history = db["history"]

def save_chat(session_id: str, question: str, answer: str, reasoning: str):
    chat_history = {
        "session_id": session_id,
        "question": question,
        "answer": answer,
        "reasoning": reasoning,
        "timestamp": datetime.now(timezone.utc)
    }

    history.insert_one(chat_history)

def get_history(session_id: str, limit: int = 10):
    records = history.find({"session_id": session_id}).sort("timestamp", -1).limit(limit)

    return list(records)[::-1]  # Reverse the list to show the oldest first

def list_sessions():
    # One row per session, oldest first, so its number never changes
    return list(history.aggregate([
        {"$match": {"session_id": {"$exists": True}}},
        {"$sort": {"timestamp": 1}},
        {"$group": {"_id": "$session_id",
                    "title": {"$first": "$question"},
                    "started": {"$first": "$timestamp"}}},
        {"$sort": {"started": 1}},
    ]))