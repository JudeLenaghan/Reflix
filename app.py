import streamlit as st
from langchain.document_loaders import DirectoryLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Path to your code folder
code_folder = "C:\\Users\\judeb\\Desktop\\NewThing"

st.title("Reflix")

# Load code files
@st.cache_data
def load_documents(path):
    loader = DirectoryLoader(path)
    return loader.load()

documents = load_documents(code_folder)

# Create embeddings
@st.cache_resource
def create_vectorstore(documents):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(documents, embeddings)

vectorstore = create_vectorstore(documents)

# Load local LLM (CodeLlama or similar)
@st.cache_resource
def load_llm():
    model_name = "codellama/CodeLlama-7b-hf"  # adjust if using a local path
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_length=1024)
    return HuggingFacePipeline(pipeline=pipe)

llm = load_llm()

# Create Retrieval QA chain
qa = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())

# User input
user_input = st.text_input("Ask me about your code:")

if user_input:
    response = qa.run(user_input)
    st.text_area("AI Response", value=response, height=300)
