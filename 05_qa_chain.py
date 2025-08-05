from dotenv import load_dotenv
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_cohere.chat_models import ChatCohere  # ✅ Correct import for latest version
from langchain_core.documents import Document
import os

# Load environment variables
load_dotenv()
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

def initialize_llm():
    """Initialize and return the Cohere language model."""
    return ChatCohere(cohere_api_key=COHERE_API_KEY, model="command-r-plus")

def create_qa_chain(llm):
    """Create a question-answering chain with history support."""
    qa_system_prompt = """
You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, say "I don't know." Keep the answer concise.

{context}
"""
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),  # 👈 required keyword
        ("human", "{input}"),
    ])

    return create_stuff_documents_chain(llm, qa_prompt)

def main():
    # Initialize the language model
    llm = initialize_llm()

    # Create the QA chain
    qa_chain = create_qa_chain(llm)

    # Example context from vector DB (e.g., Chroma)
    example_context = Document(page_content="Moby Dick is a novel by Herman Melville.")
    example_question = "Who wrote Moby Dick?"

    # Chat history list (can grow in real usage)
    chat_history = []

    result = qa_chain.invoke({
        "input": example_question,
        "context": [example_context],
        "chat_history": chat_history
    })

    print(f"\n📍 Question: {example_question}")
    print(f"💬 Answer: {result}\n")

if __name__ == "__main__":
    main()
