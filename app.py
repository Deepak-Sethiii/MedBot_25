import os
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from pinecone import Pinecone
from fastapi.middleware.cors import CORSMiddleware
from langchain_huggingface import HuggingFaceEmbeddings
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from langchain_huggingface import HuggingFaceEmbeddings  # updated import

class HackRxRequest(BaseModel):
    pdf_url: str
    questions: List[str]

app = FastAPI()

@app.post("/hackrx/run")
async def run_hackrx(payload: HackRxRequest):
    return {"pdf_url": payload.pdf_url, "questions": payload.questions}



# Initialize FastAPI
app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["localhost:3000"],  # You can replace "*" with specific origins if needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure GPU usage
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load embedding model correctly
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Set Pinecone API Key
PINECONE_API_KEY = "pcsk_6hfbZM_PyDhaPVXZs1H5ddoLnsEWx7iNai3SZR8Mfbgsf59yEKteEmXsiatUEu5q2RPML2"
if not PINECONE_API_KEY:
    raise ValueError("Pinecone API Key is missing. Set it in the environment or in the script.")

# Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "medbot"

# Check if Pinecone index exists (Fix: Extract index names correctly)
existing_indexes = [index["name"] for index in pc.list_indexes()]
if index_name not in existing_indexes:
    raise ValueError(f"Pinecone index '{index_name}' does not exist. Create it in Pinecone.")

# Initialize Pinecone Vector Store
vector_store = PineconeVectorStore(
    index_name=index_name,
    embedding=embedding_model,
    pinecone_api_key=PINECONE_API_KEY
)

# Initialize Groq LLM
GROQ_API_KEY = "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"
groq_llm = ChatGroq(model_name="mixtral-8x7b-32768", api_key=GROQ_API_KEY)

# Retrieval Chain
retriever = vector_store.as_retriever()
qa_chain = RetrievalQA.from_chain_type(llm=groq_llm, retriever=retriever)

# Request Model
class QueryRequest(BaseModel):
    question: str

# Define API Endpoint
@app.post("/query")
async def query_model(request: QueryRequest):
    try:
        response = qa_chain.invoke({"query": request.question})  # Fix: Use .invoke()
        return {"answer": response}
    except Exception as e:
        return {"error": str(e)}


@app.post("/hackrx/run")
async def run_hackrx(payload: HackRxRequest):
    try:
        # Step 1: Download PDF
        pdf_path = download_pdf_from_url(payload.documents)

        # Step 2: Load and split PDF into chunks
        chunks = load_and_split_pdf(pdf_path)

        # Step 3: Store chunks in Pinecone Vector Store
        vectorstore = PineconeVectorStore.from_documents(
            documents=chunks,
            embedding=embedding_instance,
            index_name=PINECONE_INDEX_NAME
        )

        # Step 4: Build RetrievalQA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=vectorstore.as_retriever(),
            return_source_documents=False
        )

        # Step 5: Answer each question
        answers = [qa_chain.run(q) for q in payload.questions]

        # Final response
        return JSONResponse(content={"answers": answers})

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# Run FastAPI
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)


from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "Hello from Render"}

