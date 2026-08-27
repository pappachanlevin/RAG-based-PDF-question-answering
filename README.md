# 📚 PDF Question Answering System using RAG

A Retrieval-Augmented Generation (RAG) based question-answering system that allows users to ask questions about uploaded PDF documents.

The project combines **PDF document processing, text chunking, vector embeddings, ChromaDB vector search, similarity-based retrieval, and an LLM powered by Groq** to generate answers grounded in the uploaded document.

The system can also handle questions that are unrelated to the uploaded PDF by falling back to the LLM's general knowledge.

---

## 🚀 Project Overview

Traditional Large Language Models (LLMs) generate answers based on the knowledge available in their training data. However, they may not know the contents of a user's private documents.

This project addresses that problem using **Retrieval-Augmented Generation (RAG)**.

Instead of sending the entire PDF directly to the LLM, the system follows this pipeline:

```text
                PDF Document
                     │
                     ▼
              PDF Text Extraction
                     │
                     ▼
                Text Chunking
                     │
                     ▼
             Sentence Embeddings
                     │
                     ▼
                ChromaDB
              Vector Database
                     │
                     │
             User Question
                     │
                     ▼
             Query Embedding
                     │
                     ▼
             Similarity Search
                     │
                     ▼
             Relevant Chunks
                     │
                     ▼
                  Context
                     │
                     ▼
                  Groq LLM
                     │
                     ▼
                Final Answer

🎯 Features
📄 Load PDF documents using LangChain PDF loaders
✂️ Split large documents into smaller chunks
🧠 Generate vector embeddings using Sentence Transformers
🗄️ Store embeddings in persistent ChromaDB
🔎 Perform semantic similarity search
📏 Filter retrieved documents using similarity distance
🤖 Generate answers using a Groq-hosted LLM
📚 Ground answers using retrieved PDF context
🔍 Display retrieved documents and similarity scores
📑 Display source PDF and page information
🧮 Calculate a basic retrieval confidence score
🔄 Replace old PDF/vector data when processing a new document
🌐 Allow general LLM answers for questions unrelated to the PDF
🧪 Test retrieval independently before sending context to the LLM

🛠️ Technologies Used
Programming Language
Python
Document Processing
LangChain
PyPDFLoader
RecursiveCharacterTextSplitter
Embeddings
Sentence Transformers
all-MiniLM-L6-v2
Vector Database
ChromaDB
Large Language Model
Groq
LangChain Groq integration
openai/gpt-oss-safeguard-20b
Environment Management
python-dotenv
Numerical / Machine Learning Libraries
NumPy
scikit-learn
Development Environment
Jupyter Notebook
VS Code
🧠 What is RAG?

RAG stands for Retrieval-Augmented Generation.

It combines two major components:

Retrieval
Generation

The retrieval component searches the user's documents for relevant information.

The generation component uses an LLM to produce a natural-language answer based on the retrieved information.

Instead of:
Question → LLM → Answer

this project uses:
Question
   ↓
Embedding
   ↓
Vector Search
   ↓
Relevant PDF Chunks
   ↓
Context
   ↓
LLM
   ↓
Answer
This allows the LLM to answer questions using information contained in documents that were not part of its original training data.

🏗️ System Architecture

The project is divided into several stages.

1. PDF Ingestion

PDF files are loaded from the project's data directory.

Example:
loader = PyPDFLoader(str(pdf_file))
documents = loader.load()

Metadata is also attached to each document:
doc.metadata["source_file"] = pdf_file.name
doc.metadata["file_type"] = "pdf"
This allows the system to later identify where retrieved information came from.

2. Text Chunking

Large PDF pages are divided into smaller chunks.
RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

Why chunk documents?

An entire PDF can contain thousands of words.

Searching the entire document as one vector would make retrieval less precise.

Instead, the document is divided into smaller pieces:
PDF
 │
 ├── Chunk 1
 ├── Chunk 2
 ├── Chunk 3
 ├── Chunk 4
 └── ...

 The system can then retrieve only the chunks relevant to the user's question.

Chunk parameters

Current configuration:
chunk_size = 1000
chunk_overlap = 200
The overlap helps prevent important information from being lost when a sentence or paragraph crosses a chunk boundary.

3. Embeddings

An embedding converts text into a numerical vector.

The project uses: all-MiniLM-L6-v2 sentence transformer

from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts)

4. Vector Database

The generated embeddings are stored in ChromaDB.

ChromaDB is used as the vector database for this project.

The stored information includes:
ID
Document text
Embedding
Metadata

ID:
doc_abc123_5

Document:
"Alzheimer's disease is a progressive neurological..."

Embedding:
[0.12, -0.04, ...]

Metadata:
source_file = "thesis.pdf"
page = 5

5. Semantic Search

When the user asks a question, the question is also converted into an embedding.
User:

"What is the motivation for this work?"

        ↓

Embedding Model

        ↓

Query Vector
The query vector is compared with the vectors stored in ChromaDB.

The closest vectors are retrieved.

Distance vs Similarity

One important concept in this project is the difference between distance and similarity.

ChromaDB returns a distance value.

In general:

Smaller distance = more similar
Larger distance  = less similar

For example:

Document A → distance = 0.20
Document B → distance = 0.60
Document C → distance = 1.10

Document A is considered more similar to the query than Document B.

Document B is more similar than Document C.

Similarity Score

For the project's reporting purposes, distance is converted into a simple score:

similarity_score = 1 - distance

For example:

distance = 0.20

similarity = 1 - 0.20
           = 0.80

Therefore:

Distance       Similarity
-------------------------
0.20           0.80
0.40           0.60
0.70           0.30
1.00           0.00

So when looking at the custom similarity score:

Closer to 1 = better similarity
Closer to 0 = worse similarity

However, this 1 - distance conversion should be treated as a convenient application-level score, not as a universal probability or guaranteed confidence measure.

🎯 Max Distance

The retriever uses a max_distance parameter.

Example:

max_distance = 1.2

The logic is:

if distance <= max_distance:
    retrieve_document()

This means:

distance <= max_distance
        ↓
       KEEP

while:

distance > max_distance
        ↓
      DISCARD

For example, with:

max_distance = 1.0

we might get:

Document A → 0.30 → KEEP
Document B → 0.70 → KEEP
Document C → 1.20 → DISCARD

Therefore:

max_distance is a filtering threshold.

It controls how far away a document is allowed to be from the query.

🔍 Top-K Retrieval

The project also uses top_k.

Example:

top_k = 3

This means:

Retrieve the top 3 candidate documents from the vector database.

Example:

Query
 ↓
ChromaDB
 ↓
Candidate 1 → distance 0.32
Candidate 2 → distance 0.45
Candidate 3 → distance 0.61
Candidate 4 → distance 0.80
Candidate 5 → distance 1.20

If:

top_k = 3

the system initially retrieves:

Candidate 1
Candidate 2
Candidate 3

Then max_distance can be used to filter them further.

🤖 LLM Integration

The project uses Groq for LLM inference through LangChain.

Example:

from langchain_groq import ChatGroq

llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="openai/gpt-oss-safeguard-20b",
    temperature=0.1,
    max_tokens=1024
)

The LLM receives the retrieved PDF context along with the user's question.

🧩 Context Construction

After retrieval, the document chunks are combined:

context = "\n\n".join(
    doc["content"] for doc in results
)

The resulting context is passed to the LLM.

Conceptually:

Retrieved Chunk 1
       +
Retrieved Chunk 2
       +
Retrieved Chunk 3
       ↓
     Context
       ↓
      LLM
📝 Prompt Design

The project uses a prompt that instructs the model to use the retrieved PDF context.

Example:

You are a RAG assistant.

Use the uploaded PDF context when it contains information
relevant to the user's question.

If the question is unrelated to the PDF, you may answer
using your general knowledge.

Do not invent information that contradicts the PDF.

PDF CONTEXT:
{context}

QUESTION:
{query}

ANSWER:

This gives the LLM both:

The retrieved information
The user's question
🔀 PDF Answer vs General LLM Answer

The project supports two situations.

Case 1 — Relevant PDF Information Found

If relevant documents are retrieved:

User Question
     ↓
Embedding
     ↓
ChromaDB
     ↓
Relevant PDF Chunks
     ↓
LLM
     ↓
Answer

The answer can therefore be based on the uploaded PDF.

The application also reports:

used_pdf = True
Case 2 — No Relevant PDF Information

If no sufficiently similar chunks are retrieved:

User Question
     ↓
Embedding
     ↓
ChromaDB
     ↓
No relevant chunks
     ↓
LLM
     ↓
General knowledge answer

In this case:

used_pdf = False

and:

confidence = 0.0

This allows the application to distinguish between a PDF-based answer and a general LLM answer.

📊 Source Tracking

The project tracks where retrieved information came from.

Each retrieved result can contain:

{
    "source": "...",
    "page": "...",
    "score": "...",
    "distance": "...",
    "preview": "..."
}

Example:

Source:
Expose_MSC_Thesis_AI_In_Alzheimer_Diagnosis.pdf

Page:
3

Distance:
0.42

Similarity:
0.58

This makes the RAG system more transparent and easier to debug.

🎯 Confidence

The project calculates a simple confidence-like value using the best retrieved similarity score:

confidence = max(
    source["score"] for source in sources
)

For example:

Best similarity = 0.82

Confidence = 0.82

Important:

This confidence value is a retrieval similarity indicator, not a statistically calibrated probability that the generated answer is correct.

🧪 Example Query

Example:

result = rag_advanced(
    "What is the motivation for this work?",
    rag_retriever,
    llm,
    top_k=3,
    max_distance=1.2,
    return_context=True
)

The system performs:

Question
   ↓
Generate query embedding
   ↓
Search ChromaDB
   ↓
Retrieve top 3 chunks
   ↓
Apply max distance filter
   ↓
Construct context
   ↓
Send context + question to LLM
   ↓
Generate answer
📤 Example Output

The system can return:

{
    "answer": "...",
    "sources": [...],
    "confidence": 0.78,
    "used_pdf": True,
    "context": "..."
}

Example:

ANSWER:
The motivation for this work is the need to improve
both accuracy and interpretability in Alzheimer's
disease diagnosis...

SOURCES:
[
    {
        "source": "thesis.pdf",
        "page": 3,
        "score": 0.78,
        "distance": 0.22
    }
]

CONFIDENCE:
0.78

USED PDF:
True
🗄️ ChromaDB Management

The project uses a persistent ChromaDB directory:

../data/vector_store

This means the vector database remains available between notebook executions.

The collection is:

pdf_documents

The number of stored documents can be checked using:

vectorstore.collection.count()
🧹 Clearing Old PDF Data

When replacing one PDF with another, the old embeddings should be removed before indexing the new document.

Otherwise, ChromaDB may contain chunks from multiple PDFs.

A clean approach is to recreate the collection before indexing a new PDF.

Conceptually:

Old PDF
   ↓
Old ChromaDB embeddings
   ↓
DELETE
   ↓
New PDF
   ↓
New embeddings
   ↓
ChromaDB

This ensures that retrieval is performed against the currently indexed document.

🔐 API Key Configuration

The Groq API key should not be hard-coded inside the Python code.

Use a .env file.

Example:

GROQ_API_KEY="your_groq_api_key_here"

Then load it using:

from dotenv import load_dotenv
import os

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

The .env file should be added to .gitignore.

🚫 .gitignore

Create a file named:

.gitignore

Example:

.env
.venv/
venv/
__pycache__/
.ipynb_checkpoints/
data/vector_store/
*.pyc

Never upload your actual API key to GitHub.

If an API key has accidentally been exposed publicly, revoke it and generate a new one.

📦 Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

Move into the project:

cd rag-project

Create a virtual environment:

python -m venv venv

Activate it.

macOS / Linux
source venv/bin/activate
Windows
venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt
📋 requirements.txt

Example dependencies:

langchain
langchain-community
langchain-text-splitters
langchain-groq
chromadb
sentence-transformers
pypdf
pymupdf
python-dotenv
numpy
scikit-learn
jupyter

Depending on the exact environment, package versions can be pinned for reproducibility.

▶️ Running the Project

Start Jupyter Notebook:

jupyter notebook

Open the RAG notebook:

notebook/RAG_Project.ipynb

Run the cells in order.

The general workflow is:

1. Load PDF
2. Split PDF into chunks
3. Generate embeddings
4. Initialize ChromaDB
5. Store embeddings
6. Create retriever
7. Initialize Groq LLM
8. Ask questions
9. Retrieve relevant chunks
10. Generate answer
11. Display sources and confidence
🧪 Testing Retrieval

You can inspect retrieval directly:

results = rag_retriever.retrieve(
    "author of thesis",
    top_k=5,
    max_distance=1.8
)

Then inspect:

for result in results:
    print("ID:", result["id"])
    print("Distance:", result["distance"])
    print("Content:", result["content"][:500])

This is useful for debugging the retrieval stage independently from the LLM.

🔍 Debugging the RAG Pipeline

One of the most important lessons from this project is that a RAG system has multiple independent stages.

If the final answer is incorrect, the problem may not necessarily be the LLM.

The pipeline should be debugged in this order:

PDF Loading
    ↓
Chunking
    ↓
Embedding Generation
    ↓
Vector Storage
    ↓
Retrieval
    ↓
Distance / Similarity
    ↓
Context
    ↓
Prompt
    ↓
LLM
    ↓
Final Answer

For example:

Problem

The LLM gives an incorrect answer.

Debugging

First check:

Was the PDF loaded?
       ↓
Were chunks created?
       ↓
Were embeddings generated?
       ↓
Were embeddings stored?
       ↓
Was the correct chunk retrieved?
       ↓
Was the chunk passed to the LLM?
       ↓
Did the LLM answer using the context?

This makes RAG debugging much easier.

⚠️ Important Retrieval Limitation

A low distance does not automatically guarantee that the retrieved text contains the exact answer.

Similarly, a high similarity score does not guarantee that the generated answer is correct.

The retrieval score indicates how semantically close the query and document embedding are.

Therefore:

Similarity
    ≠
Answer correctness

The retrieved context should always be inspected when evaluating a RAG system.

🧠 What I Learned

This project provided hands-on experience with:

Large Language Models
Retrieval-Augmented Generation
Vector databases
Embeddings
Semantic search
PDF processing
Text chunking
Prompt engineering
LLM inference
LangChain
ChromaDB
Sentence Transformers
Groq API
Environment variables
Source tracking
Retrieval debugging
Similarity and distance thresholds
💡 Key Concepts Demonstrated
Embedding

Converts text into numerical vectors representing semantic meaning.

Vector Database

Stores embeddings and enables similarity-based retrieval.

Retrieval

Finds document chunks that are semantically related to the query.

Generation

Uses an LLM to generate a natural-language response.

RAG

Combines retrieval and generation.

Retrieval + Generation = RAG
📈 Future Improvements

Possible improvements include:

Add a web interface using Streamlit
Support multiple PDF uploads
Add PDF upload directly from the UI
Add automatic vector database cleanup
Add document-level filtering
Add metadata filtering
Improve chunking strategy
Experiment with different embedding models
Add reranking
Add hybrid search
Add conversation memory
Add citation generation
Add answer evaluation
Add retrieval evaluation metrics
Add automated tests
Add Docker support
Add deployment configuration
🏗️ Future Architecture

A future version could evolve into:

                    ┌──────────────┐
                    │ PDF Upload   │
                    └──────┬───────┘
                           ↓
                    Document Parser
                           ↓
                       Chunking
                           ↓
                      Embeddings
                           ↓
                    ┌──────────────┐
                    │  ChromaDB    │
                    └──────┬───────┘
                           ↑
                           │
User → Query → Embedding → Retrieval
                           ↓
                       Reranking
                           ↓
                        Context
                           ↓
                         LLM
                           ↓
                    Answer + Sources
📸 Screenshots

Screenshots of the notebook execution and retrieval results can be added here.

Example:

![RAG Pipeline](screenshots/rag_pipeline.png)

Recommended screenshots:

PDF loading
Chunking output
ChromaDB document count
Retrieval results
Distance/similarity scores
Final LLM answer
Source information
👨‍💻 Author

Your Name

This project was developed as a hands-on implementation of a Retrieval-Augmented Generation system using PDF documents, vector embeddings, ChromaDB, LangChain, and Groq.

⭐ Why This Project?

This project demonstrates more than simply calling an LLM API.

It shows the complete workflow required to build a basic production-oriented RAG pipeline:

Unstructured Data
       ↓
Document Processing
       ↓
Chunking
       ↓
Embeddings
       ↓
Vector Database
       ↓
Semantic Retrieval
       ↓
Context Construction
       ↓
LLM
       ↓
Grounded Response

The project therefore provides practical experience across the complete RAG stack.

📄 License

This project is intended for educational and portfolio purposes.
