from llama_index import SimpleDirectoryReader, GPTVectorStoreIndex
from llama_index.llms import Ollama

# Path to your code folder
code_folder = "C:\\Users\\judeb\\Desktop\\NewThing"

# Load files from folder
documents = SimpleDirectoryReader(code_folder).load_data()

# Setup Ollama with CodeLlama
llm = Ollama(model="codellama")  # Ollama must be running locally

# Build index
index = GPTVectorStoreIndex.from_documents(documents, llm=llm)

# Chat loop
print("Your personal coding AI is ready! Type 'exit' to quit.")
while True:
    question = input("You: ")
    if question.lower() == "exit":
        break
    response = index.query(question)
    print("AI:", response)
