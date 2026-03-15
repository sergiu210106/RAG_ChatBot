# Phase 1 — Solidify LangChain Fundamentals (1–2 weeks)
## Core concepts to nail down:

- LCEL (LangChain Expression Language) — the | pipe syntax is everywhere now; don't skip this
Parsed resources:

[geeksforgeeks](https://www.geeksforgeeks.org/artificial-intelligence/langchain/)

- Chains — RunnableSequence, RunnableParallel, RunnableLambda
- Prompts — ChatPromptTemplate, few-shot prompts, partial variables
- Output parsers — StrOutputParser, PydanticOutputParser, JsonOutputParser
- Retrievers & Vector stores — FAISS or Chroma + embeddings (OpenAI or free HuggingFace ones)

## 🛠️ Project: RAG Chatbot over your own docs
Build a chatbot that answers questions about a PDF (your lecture notes, a paper, anything). This forces you to touch loaders, text splitters, embeddings, vector stores, and retrieval chains all at once. This is the "Hello World" of LangChain and it's genuinely useful 