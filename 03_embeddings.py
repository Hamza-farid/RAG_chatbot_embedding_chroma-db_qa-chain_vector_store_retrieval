import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader #TextLoader = used to open your .txt file
from langchain.text_splitter import RecursiveCharacterTextSplitter#TextSplitter = breaks the file into chunks
from langchain_cohere import CohereEmbeddings#turns  text into embeddings

# Load environment variables from .env
load_dotenv()

# Paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENT_PATH = os.path.join(CURRENT_DIR, "documents", "moby_dick.txt")

# Load text document
def load_document(file_path):
    loader = TextLoader(file_path, encoding='utf-8')
    return loader.load()

# Split into chunks
def split_document(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(documents)

# Create embedding model with batching and delay
def create_embedding(batch_size=10, delay_seconds=1):
    documents = load_document(DOCUMENT_PATH)
    chunks = split_document(documents)
    texts = [chunk.page_content for chunk in chunks]

    embeddings_model = CohereEmbeddings(
        model="embed-multilingual-v3.0",  
        cohere_api_key=os.getenv("COHERE_API_KEY")
    )

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        print(f"Embedding batch {i // batch_size + 1} of {((len(texts) - 1) // batch_size) + 1}")
        batch_embeddings = embeddings_model.embed_documents(batch)
        all_embeddings.extend(batch_embeddings)
        time.sleep(delay_seconds)

    return all_embeddings

# Do NOT touch this (as per your request)
def main():
    # Load the document
    documents = load_document(DOCUMENT_PATH)
    print(f"Loaded {len(documents)} document(s).")

    # Split the document into chunks
    chunks = split_document(documents)
    print(f"Split into {len(chunks)} chunks.")

    print("\nFirst Chunk Content:")
    print(chunks[0].page_content)
    print("-" * 60)

    print("\nSecond Chunk Content:")
    print(chunks[1].page_content)

    # Create embeddings
    print("\nGenerating embeddings...")
    embeddings = create_embedding()
    print(f" Created {len(embeddings)} embeddings.")

    print("\nExample embedding vector (first one):")
    print(embeddings[0][:10])  # Print first 10 numbers

# Run
if __name__ == "__main__":
    main()
































""" for openai 
import os #for getting current directory and joining paths
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter#Splits large texts into smaller,
from langchain_openai import OpenAIEmbeddings #openai

# Load environment variables
load_dotenv()

# Define file paths and directories
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENT_PATH = os.path.join(CURRENT_DIR, "documents", "moby_dick.txt")#inside the document just using one file moby_dick

def load_document(file_path):
    loader = TextLoader(file_path, encoding='utf-8') #Uses TextLoader to read the text file using UTF-8 encoding 
    documents = loader.load()#Returns a list of LangChain Document objects.
    return documents

def split_document(documents):
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)#chunk_overlap=200: Adjacent chunks overlap by 200 characters 
    chunks = text_splitter.split_documents(documents)
    return chunks

def create_embedding():#openai
    return OpenAIEmbeddings(model="text-embedding-ada-002")

def main():
    # Load the document
    documents = load_document(DOCUMENT_PATH)
    print(f"Loaded {len(documents)} document(s).")

    # Split the document into chunks
    chunks = split_document(documents)
    print(f"Split the document into {len(chunks)} chunks.")

    #create embeddings
    embedding = create_embedding()
    print('created embedding model')

    # Print the first chunk as an example
    print("\nFirst chunk:")
    print(chunks[0].page_content)
    print("*" * 50)

    print("\nSecond chunk:")
    print(chunks[1].page_content)

if __name__ == "__main__":
    main()
"""