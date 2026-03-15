"""
RAG Chatbot Agent - Answers questions about PDF lecture notes using LangChain.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough

# Load environment variables
load_dotenv()

# Configuration
MATERIAL_FOLDER = Path("material")
VECTOR_STORE_PATH = Path("vector_store")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MODEL_NAME = "gpt-3.5-turbo"
EMBEDDING_MODEL = "text-embedding-3-small"


def load_documents():
    """Load all PDF documents from the material folder."""
    print("📚 Loading PDF documents...")
    documents = []
    
    for pdf_file in MATERIAL_FOLDER.glob("*.pdf"):
        print(f"  Loading: {pdf_file.name}")
        loader = PyPDFLoader(str(pdf_file))
        documents.extend(loader.load())
    
    print(f"✓ Loaded {len(documents)} pages")
    return documents


def split_documents(documents):
    """Split documents into chunks."""
    print("\n✂️  Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = splitter.split_documents(documents)
    print(f"✓ Created {len(chunks)} chunks")
    return chunks


def create_vector_store(chunks):
    """Create or load vector store with embeddings."""
    print("\n🔧 Creating vector store...")
    
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    
    if VECTOR_STORE_PATH.exists():
        print("  Loading existing vector store...")
        vector_store = FAISS.load_local(
            str(VECTOR_STORE_PATH),
            embeddings,
            allow_dangerous_deserialization=True
        )
    else:
        print("  Creating new vector store from chunks...")
        vector_store = FAISS.from_documents(chunks, embeddings)
        vector_store.save_local(str(VECTOR_STORE_PATH))
        print(f"  Saved to {VECTOR_STORE_PATH}")
    
    return vector_store


def create_rag_chain(vector_store):
    """Create the RAG chain."""
    print("\n⛓️  Creating RAG chain...")
    
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    
    # RAG prompt template
    template = """You are a helpful assistant answering questions about the lecture notes on probability theory and statistics.
Use the following context from the lecture notes to answer the question. If you don't know the answer based on the context, say so.

Context:
{context}

Question: {question}

Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # RAG chain using LCEL (LangChain Expression Language)
    rag_chain = (
        {"context": retriever | (lambda docs: "\n\n".join([d.page_content for d in docs])), 
         "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain


def chat():
    """Interactive chat loop."""
    print("\n" + "="*60)
    print("🤖 RAG Chatbot - Lecture Notes Q&A")
    print("="*60)
    print("Ask questions about probability theory and statistics!")
    print("Type 'quit' or 'exit' to stop.\n")
    
    # Load documents and create vector store
    documents = load_documents()
    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks)
    
    # Create RAG chain
    rag_chain = create_rag_chain(vector_store)
    
    # Chat loop
    while True:
        question = input("\n📝 Your question: ").strip()
        
        if question.lower() in ["quit", "exit", ""]:
            print("\nGoodbye! 👋")
            break
        
        print("\n🤔 Thinking...")
        try:
            answer = rag_chain.invoke(question)
            print(f"\n✨ Answer:\n{answer}")
        except Exception as e:
            print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    chat()
