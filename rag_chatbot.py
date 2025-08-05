import os
import time
from dotenv import load_dotenv
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_cohere import ChatCohere, CohereEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

# Load environment variables
load_dotenv()

# Constants
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(CURRENT_DIR, "db")
DOCUMENT_PATH = os.path.join(CURRENT_DIR, "documents", "moby_dick.txt")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

# Initialize embeddings
def initialize_embeddings():
    return CohereEmbeddings(
        cohere_api_key=COHERE_API_KEY,
        model="embed-multilingual-v3.0"
    )

# Load and split the document into chunks
def load_and_split_document(file_path):
    try:
        loader = TextLoader(file_path, encoding="utf-8")
        documents = loader.load()
    except Exception as e:
        print(f"\n❌ Failed to load document at {file_path}. Error: {e}")
        raise
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(documents)

# Create or load persistent Chroma vector store
def create_or_load_vector_store(embeddings, store_name, force_recreate=False):
    persistent_dir = os.path.join(DB_DIR, store_name)
    
    if force_recreate and os.path.exists(persistent_dir):
        print(f"🗑️ Removing existing vector store at {persistent_dir}")
        import shutil
        shutil.rmtree(persistent_dir)
    
    if not os.path.exists(persistent_dir):
        print(f"\n📦 Creating new vector store: {store_name}")
        docs = load_and_split_document(DOCUMENT_PATH)

        print(f"📄 Total chunks: {len(docs)}")
        # Optional: Slow down embedding if using trial key
        batch_size = 3
        total = len(docs)
        chunks = []
        
        for i in range(0, total, batch_size):
            batch = docs[i:i+batch_size]
            print(f"🔢 Embedding batch {i//batch_size + 1} / {(total + batch_size - 1)//batch_size}")
            chunks.extend(batch)
            time.sleep(30)  # For Cohere trial accounts

        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persistent_dir
        )
        print(f"✅ Finished building vector store at {persistent_dir}")
    else:
        print(f"📂 Loading existing vector store: {store_name}")
        vector_store = Chroma(
            persist_directory=persistent_dir,
            embedding_function=embeddings
        )
    
    return vector_store

# Convert vector store to retriever with top k chunks
def create_retriever(vector_store):
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 2})

# Initialize LLM (Cohere)
def initialize_llm():
    return ChatCohere(
        cohere_api_key=COHERE_API_KEY,
        model="command-r-plus"
    )

# Create history-aware retriever using LLM
def create_history_aware_retriever_chain(llm, retriever):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Given a chat history and a user question, rewrite the question so it is standalone."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    return create_history_aware_retriever(llm, retriever, prompt)

# Create QA chain that uses retrieved context
def create_qa_chain(llm):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an assistant for question-answering tasks. Use the retrieved context to answer the question. If unsure, say you don't know. Keep it under 3 sentences.\n\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    return create_stuff_documents_chain(llm, prompt)

# Combine retriever and QA chain into RAG
def create_rag_chain(history_aware_retriever, qa_chain):
    return create_retrieval_chain(history_aware_retriever, qa_chain)

# Main interactive chat loop
def chat_loop(rag_chain):
    print("🤖 Start chatting with the AI (Cohere). Type 'exit' to quit.")
    chat_history = []
    while True:
        query = input("You: ")
        if query.lower() == "exit":
            break

        result = rag_chain.invoke({"input": query, "chat_history": chat_history})
        print(f"AI: {result['answer']}")

        # ✅ Debug: Print retrieved context (if available)
        if "context" in result:
            print("\n📚 Retrieved Context:")
            for i, doc in enumerate(result["context"]):
                print(f"--- Chunk {i+1} ---\n{doc.page_content[:300]}...\n")

        chat_history.append(HumanMessage(content=query))
        chat_history.append(AIMessage(content=result["answer"]))

# Entrypoint
def main():
    embeddings = initialize_embeddings()
    vector_store = create_or_load_vector_store(
        embeddings, 
        store_name="chroma_cohere_db", 
        force_recreate=True  # ✅ Rebuild to ensure updated content is loaded
    )
    retriever = create_retriever(vector_store)
    llm = initialize_llm()

    history_aware_retriever = create_history_aware_retriever_chain(llm, retriever)
    qa_chain = create_qa_chain(llm)
    rag_chain = create_rag_chain(history_aware_retriever, qa_chain)

    chat_loop(rag_chain)

if __name__ == "__main__":
    main()
