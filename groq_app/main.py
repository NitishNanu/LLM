from pymongo.errors import PyMongoError
from chain import chain
from database import save_chat, get_history

def main():
    print("Ask me anything! Type 'exit' to quit.")

    while True:
        try:
            question = input("Ask: ").strip()
        except(KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break

        if question.lower() == "exit":
            print("Exiting...")
            break

        if not question:
            print("No question is asked")
            continue

        try:
            if question.lower() == "history":
                history = get_history()
                if not history:
                    print("No history found.")
                else:
                    for record in history:
                        print(f"Question: {record['question']}")
                        print(f"Answer: {record['answer']}")
                        print(f"Reasoning: {record['reasoning']}")
                        print(f"Timestamp: {record['timestamp']}")
                        print("-" * 40)
            response = chain.invoke({"question": question})
            answer = response.content
            reasoning = response.additional_kwargs.get(
                "reasoning_content",
                response.additional_kwargs.get("reasoning", "")
            )
            print(f"Answer: {answer}")
            # print(f"Reasoning: {reasoning}")

            save_chat(question, answer, reasoning)
        except PyMongoError as e:
            print(f"Database error: {e}")
        except Exception as e:
            print(f"ErrorNN: {e}")

if __name__ == "__main__":
    main()