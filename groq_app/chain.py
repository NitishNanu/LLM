from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

from config import MODEL

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using the notes below. If the answer is not in them, "
               "say you could not find it in the notes. "
               "After each fact, cite its note number like [1]. "
               "If the notes disagree, say so.\n\nNotes:\n{context}"),
    # Past messages are inserted here
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])

llm = ChatGroq(model=MODEL,
               reasoning_effort="medium")

chain = prompt | llm