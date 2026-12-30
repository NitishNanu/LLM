import os
import sys

from dotenv import load_dotenv
from groq import Groq, GroqError


MODEL = "openai/gpt-oss-20b"
SYSTEM_PROMPT = "You are a helpful assistant."

def ask(client, question: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        include_reasoning=True,
        reasoning_effort="medium",
    )

    return response.choices[0].message.content.strip()

def main():
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key=='your_api_key':
        sys.exit("Please set your GROQ_API_KEY in the .env file.")

    client = Groq(api_key=api_key)

    print("Ask me anything! Type 'exit' to quit.")

    while True:
        try:
            question = input("Ask: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break

        if question.lower() == "exit":
            print("Exiting...")
            break

        if not question:
            print("No question is asked")
            continue

        try:
            print(ask(client, question))
        except GroqError as e:
            print(f"Error: {e}")

# as a standalone runnable script and as a reusable module.

if __name__ == "__main__":
    main()