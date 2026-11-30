
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


# ----------------------------------
# 1. Configuration
# ----------------------------------

DOCUMENT_FOLDER = Path("documents")
INDEX_FOLDER = "faiss_index"

MODEL_NAME = "llama3.2:3b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ----------------------------------
# 2. Load PDF documents
# ----------------------------------

def load_documents():

    documents = []

    pdf_files = list(DOCUMENT_FOLDER.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            "No PDF files found in the documents folder."
        )

    for pdf in pdf_files:

        print(f"Loading: {pdf.name}")

        loader = PyPDFLoader(str(pdf))
        pages = loader.load()

        for page in pages:
            page.metadata["source"] = pdf.name
            page.metadata["page_number"] = (
                page.metadata.get("page", 0) + 1
            )

        documents.extend(pages)

    print(f"\nTotal pages loaded: {len(documents)}")

    return documents


# ----------------------------------
# 3. Split documents into chunks
# ----------------------------------

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )

    chunks = splitter.split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    return chunks


# ----------------------------------
# 4. Generate embeddings and index
# ----------------------------------

def create_vector_database(chunks):

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vector_database = FAISS.from_documents(
        chunks,
        embeddings
    )

    vector_database.save_local(INDEX_FOLDER)

    print("FAISS vector database created successfully.")

    return vector_database


# ----------------------------------
# 5. Retrieval and generation
# ----------------------------------

def ask_question(vector_database):

    retriever = vector_database.as_retriever(
        search_kwargs={"k": 4}
    )

    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=0
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a helpful academic assistant.
            Answer using only the provided context.
            If the answer is not in the context,
            clearly say that the documents do not
            contain enough information.
            Do not invent facts."""
        ),
        (
            "human",
            """Context:
            {context}

            Question:
            {question}

            Provide a clear and accurate answer."""
        )
    ])

    chain = prompt | llm

    print("\nNaive RAG is ready!")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("Enter your question: ")

        if question.lower().strip() == "exit":
            break

        # Retrieve relevant document chunks
        retrieved_docs = retriever.invoke(question)

        context = "\n\n".join(
            doc.page_content for doc in retrieved_docs
        )

        print("\n--- Retrieved Documents ---")

        for i, doc in enumerate(retrieved_docs, 1):

            print(f"\nChunk {i}")
            print("Source:", doc.metadata.get("source"))
            print("Page:", doc.metadata.get("page_number"))
            print("Content:", doc.page_content[:400])

        # Generate answer
        response = chain.invoke({
            "context": context,
            "question": question
        })

        print("\n--- Generated Answer ---")
        print(response.content)

        print("\n-----------------------------")


# ----------------------------------
# 6. Main execution
# ----------------------------------

if __name__ == "__main__":

    print("Starting Naive RAG System...\n")

    documents = load_documents()

    chunks = split_documents(documents)

    vector_database = create_vector_database(chunks)

    ask_question(vector_database)
