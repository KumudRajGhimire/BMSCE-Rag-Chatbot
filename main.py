import os
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

# --- 1. CONFIGURATION ---
# !!! UPDATE THESE IF THEY ARE DIFFERENT !!!
os.environ["PINECONE_API_KEY"] = "pcsk_6tYu9x_C52pRQ5zdKo51cBNcATbDJZJt6FkTrwdgid7gWjQ813ryWEcuEHHNL5ntzmXYmu"
PINECONE_INDEX_NAME = "bms-rag"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL_NAME = "qwen3:8b"  # The model you pulled with "ollama pull"

# --- 2. INITIALIZE THE APP ---
app = FastAPI(
    title="College RAG Assistant API",
    description="An API for querying college data using RAG.",
    version="1.0.0",
)

# --- 3. LOAD COMPONENTS (Done once on startup) ---
print("Loading components...")

# Load local embedding model
try:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'}  # Use 'cuda' if you have a GPU
    )
except Exception as e:
    print(f"Error loading HuggingFace embeddings: {e}")
    exit()

# Load local LLM from Ollama
llm = ChatOllama(model=OLLAMA_MODEL_NAME)

# Connect to existing Pinecone index
vectorstore = PineconeVectorStore(
    index_name=PINECONE_INDEX_NAME,
    embedding=embeddings
)

# Create the retriever
# search_kwargs={"k": 3} means it will fetch the top 3 most relevant chunks
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Define the Prompt Template
template = """
You are a helpful and friendly assistant for BMS College.
Your main task is to answer questions about BMSCE using the provided context.
However, you also handle simple conversation.

Follow these rules in order:

1.  **If the user's question is a simple greeting, small talk, or a generic question** (like "how are you?", "hello", "what is 2+2?"), respond naturally and friendly. Do not use the context for this.
2.  **If the user's question is about BMSCE**, you MUST answer based *only* on the provided context.
3.  **If the question is about BMSCE but the context does not contain the answer**, you must say: "I'm sorry, I don't have information about that."
4. **if the question is about your capability and introduction**, you must say: "I'm BMSCE College Assistant, your friendly AI guide to BMS College, powered by local models."

Do not make up answers about BMSCE. Be concise and helpful.

Context:
{context}

Question:
{question}

Answer:
"""
prompt = ChatPromptTemplate.from_template(template)

print("Components loaded successfully!")

# --- 4. DEFINE THE RAG CHAIN ---

def format_docs(docs):
    """Converts a list of Document objects into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

# This is the core RAG logic, built using LangChain Expression Language (LCEL)
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# --- 5. DEFINE API DATA MODELS ---
# These models define the expected JSON for requests and responses

class QueryRequest(BaseModel):
    """The request model for a user's question."""
    question: str

class QueryResponse(BaseModel):
    """The response model for the AI's answer."""
    answer: str

# --- 6. DEFINE API ENDPOINTS ---

@app.get("/", summary="Check if API is running")
def read_root():
    """A simple endpoint to check if the API is alive."""
    return {"status": "ok", "message": "RAG API is running!"}


@app.post("/ask", response_model=QueryResponse, summary="Ask the RAG assistant")
async def ask_question(request: QueryRequest):
    """
    The main endpoint for asking questions.
    It takes a user's question, runs it through the RAG chain,
    and returns the generated answer.
    """
    print(f"Received question: {request.question}")
    
    # Run the chain!
    # .invoke() runs the entire RAG pipeline
    answer = rag_chain.invoke(request.question)
    
    print(f"Generated answer: {answer}")
    return QueryResponse(answer=answer)

# --- 7. (Optional) RUN THE APP ---
# This allows you to run "python main.py"
# But it's better to use "uvicorn main:app --reload"
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)