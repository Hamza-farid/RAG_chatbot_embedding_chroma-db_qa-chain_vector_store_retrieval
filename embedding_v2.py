import os
import time
import hashlib
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings

# Load environment variables from .env
load_dotenv()

# Paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENT_PATH = os.path.join(CURRENT_DIR, "documents", "moby_dick.txt")
HASH_FILE_PATH = os.path.join(CURRENT_DIR, ".document_hash.txt")

# --- Load document ---
def load_document(file_path):
    loader = TextLoader(file_path, encoding='utf-8')
    return loader.load()

# --- Split into chunks ---
def split_document(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(documents)

# --- Create embedding model ---
def create_embedding():
    return CohereEmbeddings(
        model="embed-multilingual-v3.0",
        cohere_api_key=os.getenv("COHERE_API_KEY")
    )

# --- Compute SHA-256 hash of document content ---
def compute_file_hash(file_path):
    with open(file_path, "rb") as f:
        content = f.read()
        return hashlib.sha256(content).hexdigest()

# --- Save hash to file ---
def save_hash_to_file(hash_str, file_path):
    with open(file_path, "w") as f:
        f.write(hash_str)

# --- Load hash from file ---
def load_hash_from_file(file_path):
    if not os.path.exists(file_path):
        return None
    with open(file_path, "r") as f:
        return f.read().strip()

# --- Main logic ---
def main():
    print("📄 Checking document hash...")
    current_hash = compute_file_hash(DOCUMENT_PATH)
    stored_hash = load_hash_from_file(HASH_FILE_PATH)

    if current_hash == stored_hash:
        print("✅ Document unchanged. Skipping chunking + embedding preview.")
        return

    print("🧠 Document changed or first-time load. Proceeding...")

    # Load the document
    documents = load_document(DOCUMENT_PATH)
    print(f"📥 Loaded {len(documents)} document(s).")

    # Split into chunks
    chunks = split_document(documents)
    print(f"📚 Split into {len(chunks)} chunks.\n")

    print("🔍 First chunk content preview:")
    print(chunks[0].page_content[:200], "...\n")

    print("🔍 Second chunk content preview:")
    print(chunks[1].page_content[:200], "...\n")

    # Create embeddings model
    embeddings = create_embedding()
    print("🚀 Created embeddings model.")

    # Embed example chunk
    example_chunk = chunks[0].page_content
    example_embedding = embeddings.embed_query(example_chunk)

    print("\n🔢 Example chunk text:")
    print(example_chunk)

    print("\n🔢 Example embedding vector (first 10 values):")
    print(example_embedding[:10])

    # Save the hash after embedding
    save_hash_to_file(current_hash, HASH_FILE_PATH)
    print("\n💾 Document hash saved. Future runs will skip re-processing if unchanged.")

if __name__ == "__main__":
    main()
