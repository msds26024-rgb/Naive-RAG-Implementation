
# Naive RAG Implementation

## Project Overview
This project implements a basic Retrieval-Augmented Generation (RAG) system using Python.

It retrieves relevant information from PDF documents and generates answers using a Large Language Model (LLM).

## Architecture
PDF Documents → Text Extraction → Chunking → Embeddings → FAISS → Retrieval → Ollama LLM → Answer

## Technologies Used
- Python
- LangChain
- PyPDF
- Sentence Transformers
- FAISS
- Ollama (Llama 3.2 3B)

## Installation

1. Install Python.
2. Install Ollama from https://ollama.com/
3. Download the model:

   ollama pull llama3.2:3b

4. Install dependencies:

   pip install -r requirements.txt

## Execution

Run the following command:

python naive_rag.py

## Working
1. Load PDF documents.
2. Extract text.
3. Divide text into chunks.
4. Generate embeddings.
5. Store embeddings in FAISS.
6. Retrieve relevant information.
7. Generate answers using Ollama.

## Author
Engr.Ghazia Akhtar 
