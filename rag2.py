import json
import os
import tempfile
import warnings
import streamlit as st
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load API Key
with open("config.json", "r") as f:
    config = json.load(f)
api_key = config["OUR_API_KEY"]

# Cache the vector store generation so it doesn't re-embed on every button click
@st.cache_resource(show_spinner=False)
def process_uploaded_pdf(uploaded_file):
    # PyPDFLoader requires a physical file path, so we write the upload stream to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.read())
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(documents)

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001", 
            google_api_key=api_key
        )
        vectorstore = FAISS.from_documents(chunks, embeddings)
        return vectorstore.as_retriever()
    finally:
        # Clean up the temporary file from disk safely
        if os.path.exists(temp_path):
            os.remove(temp_path)

# Query processing function
def get_rag_response(retriever, user_query: str) -> str:
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            google_api_key=api_key
        )
        
        docs = retriever.invoke(user_query) 
        context = "\n".join([d.page_content for d in docs])

        prompt = f"""
        Answer using the context only. If the context does not contain the answer, say "I cannot find the answer in the provided document."
        context:{context}
        Query:{user_query}
        """

        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        return f"❌ Error generating response: {e}"