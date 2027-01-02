import os
from datetime import timezone
from uuid import uuid4

from pymongo.errors import PyMongoError

from chain import chain
from database import save_chat, get_history, list_sessions
from rag import retrieve, format_context, label


def new_id():
    return uuid4().hex[:8]


def show_sessions(sessions):
    if not sessions:
        print("No saved sessions yet.")
        return
    print("Available sessions:")
    for number, session in enumerate(sessions, start=1):
        # MongoDB returns UTC; convert it to your computer's time
        started = session["started"].replace(tzinfo=timezone.utc).astimezone()
        print(f"{number}. {session['title'][:40]}  ({started:%d %b, %I:%M %p})")
    print("Type use <number> to open one.")


def show_history(session_id):
    records = get_history(session_id)
    if not records:
        print("No history found.")
    for record in records:
        print(f"Question: {record['question']}")
        print(f"Answer: {record['answer']}")
        print("-" * 40)


def ask(session_id, question):
    chat_history = []
    for record in get_history(session_id, limit=5):
        chat_history.append(("human", record["question"]))
        chat_history.append(("ai", record["answer"]))

    docs = retrieve(question)
    print("Answer: ", end="", flush=True)
    response = None
    for chunk in chain.stream({"question" : question, "chat_history": chat_history,
                               "context": format_context(docs)}):
        
        print(chunk.content, end="", flush=True)

        response = chunk if response is None else response + chunk
    print()  # New line after the answer is complete

    # Show the proof: the exact text the model was given
    print("\nSources: ")
    for i, doc in enumerate(docs, start=1):
        preview = " ".join(doc.page_content.split())[:200]
        print(f"[{i}] {label(doc)}: {preview}...")

    reasoning = response.additional_kwargs.get("reasoning_content", "")
    save_chat(session_id, question, response.content, reasoning)


def main():
    session_id = new_id()
    print("Commands: history, sessions, use <number>, new, cls, exit")

    while True:
        try:
            question = input("Ask: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        words = question.lower().split()
        if not words:
            continue
        command = words[0]

        # Every command ends here, so it never reaches the model
        try:
            if words == ["exit"]:
                break
            elif words == ["cls"]:
                os.system("cls" if os.name == "nt" else "clear")
            elif words == ["new"]:
                session_id = new_id()
                print("Starting a new chat session.")
            elif words == ["history"]:
                show_history(session_id)
            elif words == ["sessions"] or words == ["use"]:
                show_sessions(list_sessions())
            elif command == "use" and len(words) == 2 and words[1].isdecimal():
                sessions = list_sessions()
                number = int(words[1])
                if 1 <= number <= len(sessions):
                    session_id = sessions[number - 1]["_id"]
                    print(f"Switched to: {sessions[number - 1]['title'][:40]}")
                else:
                    print("No session with that number.")
            else:
                ask(session_id, question)
        except PyMongoError as e:
            print(f"Database error: {e}")
        except Exception as e:
            print(f"Error: {e}")

    print("Exiting...")


if __name__ == "__main__":
    main()