# RAG Chatbot - Lecture Notes Q&A Agent

A LangChain-based RAG (Retrieval-Augmented Generation) chatbot that answers questions about probability theory and statistics lecture notes.

## Features

- ✅ **PDF Loading**: Automatically loads all PDFs from the `material/` folder
- ✅ **Smart Chunking**: Uses recursive text splitting for better context preservation
- ✅ **Vector Search**: FAISS vector store with OpenAI embeddings
- ✅ **LLM Integration**: ChatGPT integration via OpenAI API
- ✅ **LCEL Pipeline**: Clean LangChain Expression Language composition
- ✅ **Interactive Chat**: Multi-turn conversation interface

## Setup

### 1. Install Dependencies

With your virtual environment activated:

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Copy `.env.example` to `.env` and add your OpenAI API key:

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

Get your API key from: https://platform.openai.com/api-keys

### 3. Run the Chatbot

```bash
python rag_agent.py
```

The chatbot will:
1. Load the PDFs from `material/`
2. Split them into chunks
3. Create a vector store (saved locally for reuse)
4. Start an interactive chat session

## How It Works

### Architecture

```
PDFs → PyPDFLoader → Text Splitter → OpenAI Embeddings → FAISS Vector Store
                                                              ↓
                                                         Retriever
                                                              ↓
Question → Retriever (fetch top 4 chunks) → ChatPromptTemplate → GPT-3.5 → Answer
```

### Key Components (LCEL)

- **Retriever**: Searches vector store for relevant chunks
- **Prompt Template**: Structures the context and question for the LLM
- **LLM**: Generates answers using ChatGPT
- **Output Parser**: Extracts text from LLM response

## Example Usage

```
📝 Your question: What is the difference between discrete and continuous probability distributions?

🤔 Thinking...

✨ Answer:
According to the lecture notes, the main differences between discrete and continuous probability distributions are:

1. Domain: Discrete distributions are defined over countable sets (integers, specific values), 
while continuous distributions are defined over intervals of real numbers.

2. Probability representation: For discrete distributions, we can assign probability directly to 
each outcome P(X=x). For continuous distributions, we use probability density functions (PDFs), 
and probabilities are calculated over intervals.

...
```

## Configuration

Edit these constants in `rag_agent.py` to customize:

- `CHUNK_SIZE`: Size of text chunks (default: 1000)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)
- `MODEL_NAME`: OpenAI model (default: gpt-3.5-turbo)
- `EMBEDDING_MODEL`: Embedding model (default: text-embedding-3-small)

## Files

- `rag_agent.py`: Main chatbot application
- `requirements.txt`: Python dependencies
- `.env.example`: Example environment configuration
- `vector_store/`: Cached vector store (auto-generated)

## Troubleshooting

**Issue**: "API key not found"
- Ensure `.env` file exists and has your `OPENAI_API_KEY`

**Issue**: "No module named 'langchain'"
- Run `pip install -r requirements.txt` with venv activated

**Issue**: "PDFs not loading"
- Check that PDFs are in the `material/` folder with correct names

## Next Steps

- Experiment with different chunk sizes and overlaps
- Try different embedding models (text-embedding-ada-002, etc.)
- Add source citations from retrieved documents
- Implement conversation history
- Add semantic caching for popular questions
