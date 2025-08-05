import os
import time
from dotenv import load_dotenv
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_cohere import CohereEmbeddings

# --------- Environment Setup ----------
load_dotenv()
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
DB_DIR = "chroma_db"

# --------- Load Text File ----------
def load_txt_file(file_path):
    loader = TextLoader(file_path, encoding='utf-8')
    documents = loader.load()
    print(f"📄 Loaded {len(documents)} document(s)")
    return documents

# --------- Split into Chunks ----------
def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(documents)
    print(f"✂️ Split into {len(chunks)} chunks")
    return chunks

# --------- Create or Load Vector Store ----------
def create_vector_store(embeddings_model, chunks, store_name):
    persistent_directory = os.path.join(DB_DIR, store_name)

    if os.path.exists(persistent_directory):
        print(f"\n📂 Loading existing vector store: {store_name}")
        return Chroma(
            persist_directory=persistent_directory,
            embedding_function=embeddings_model
        )

    print(f"\n📦 Creating new vector store: {store_name}")

    vector_store = Chroma(
        embedding_function=embeddings_model,
        persist_directory=persistent_directory
    )

    batch_size = 10
    total_batches = len(chunks) // batch_size + int(len(chunks) % batch_size != 0)

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        batch_num = (i // batch_size) + 1

        try:
            vector_store.add_documents(batch)
            print(f"✅ Batch {batch_num}/{total_batches} added successfully")
        except Exception as e:
            print(f"❌ Error in batch {batch_num}: {e}")
        
        time.sleep(10)  # Respect 100k token/minute rate limit

    print(f"\n✅ All chunks embedded and saved in vector store: {store_name}\n")
    return vector_store

# --------- Perform Retrieval ----------
def perform_retrieval(vector_store, query, k=3):
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    results = retriever.invoke(query)
    return results

# --------- Main Runner ----------
def main():
    file_path = "documents/moby_dick.txt"  # 🔁 Replace with your file
    store_name = "moby_dick_store"

    documents = load_txt_file(file_path)
    chunks = split_documents(documents)

    embeddings = CohereEmbeddings(cohere_api_key=COHERE_API_KEY)
    vector_store = create_vector_store(embeddings, chunks, store_name)

    # 🔍 Sample query
    query = "What is the story of Moby Dick?"
    results = perform_retrieval(vector_store, query)

    print("\n🔎 Top results:\n")
    for i, res in enumerate(results, 1):
        print(f"[{i}] {res.page_content}\n")

if __name__ == "__main__":
    main()
