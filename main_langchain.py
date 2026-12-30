import os
import sys

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

def main():
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")
    if api_key in (None, "", "your_api_key"):
        sys.exit("Please set your GROQ_API_KEY in the .env file.")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        ("human", "{question}"),
    ])

    llm = ChatGroq(model="openai/gpt-oss-20b", 
                   api_key=api_key, 
                   include_reasoning=True, 
                   reasoning_effort="medium"
            )

    chain = prompt | llm | StrOutputParser()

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
            print(chain.invoke({"question": question}))
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()