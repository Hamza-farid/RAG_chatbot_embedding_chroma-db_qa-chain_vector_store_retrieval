# Basic chat with history using LangChain and OpenRouter API
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()
print("COHERE_API_KEY:", os.getenv("COHERE_API_KEY"))
def initialize_llm():
    return ChatOpenAI(
        model="cohere/command-r-08-2024",
        base_url="https://openrouter.ai/api/v1",  
        api_key=os.getenv("OPENROUTER_API_KEY"),
        temperature=0.7  # optional
    )

def chat_loop(llm):
    print("Start chatting with the AI! Type 'exit' to end the conversation.")
    messages = [SystemMessage(content="You are a helpful assistant.")]
    
    while True:
        query = input("You: ")
        if query.lower() == "exit":
            break
        if query == "":
         print(" Please enter something...")
         continue
        messages.append(HumanMessage(content=query))
        result = llm.invoke(messages)
        print(f"AI: {result.content}")
        messages.append(result)

def main():
    llm = initialize_llm()
    chat_loop(llm)

if __name__ == "__main__": 
    main()
""" 
#if using chatgpt API from openai 
#this function will be used as 
#def initialize_llm():
#    return ChatOpenAI(model="gpt-3.5-turbo")



from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Load environment variables
load_dotenv()

def initialize_llm():
    return ChatOpenAI(model="gpt-3.5-turbo")

def chat_loop(llm):
    
    print("Start chatting with the AI! Type 'exit' to end the conversation.")
    while True:
        query = input("You: ")
        if query.lower() == "exit":
            break
        # Send the query to the language model
        result = llm.invoke(query)  # Pass the query as a string
        print(f"AI: {result.content}")  # Access the content of the AIMessage

def main():
    # Initialize the language model
    llm = initialize_llm()
    # Start the chat loop
    chat_loop(llm)

if __name__ == "__main__":
    main()

"""