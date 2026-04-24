import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_anthropic import ChatAnthropic
from langchain_classic.chains import RetrievalQA

load_dotenv()

def create_qa_chain(pdfpath):
    # 1. Load pdf
    loader = PyPDFLoader(pdfpath)
    documents = loader.load()

    # 2. Text splitter 
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)

    # 3. Embeddings
    embeddings = HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")

    # 4. Vector DB
    db = FAISS.from_documents(chunks, embeddings)

    # 5. LLM
    llm = ChatAnthropic( model= "claude-haiku-4-5-20251001", temperature=0 )

    # 6. RAG chain
    qa_chain = RetrievalQA.from_chain_type(
        llm = llm,
        retriever = db.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )

    return qa_chain
