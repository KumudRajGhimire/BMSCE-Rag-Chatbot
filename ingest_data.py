import os
import requests
from bs4 import BeautifulSoup
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings  # Using community for now
from langchain_pinecone import PineconeVectorStore
from langchain.schema import Document
from pinecone import Pinecone
from urllib.parse import urljoin, urlparse
import time

# --- 1. CONFIGURATION ---
PINECONE_INDEX_NAME = "bms-rag" 
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

COLLEGE_URLS = [
    "https://bmsce.ac.in/home/About-BMSCE",
    "https://bmsce.ac.in/home/Mission-and-Vision"
]
# !!! END OF UPDATE SECTION !!!

# Get your Pinecone API key.
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not PINECONE_API_KEY:
    PINECONE_API_KEY = "pcsk_6tYu9x_C52pRQ5zdKo51cBNcATbDJZJt6FkTrwdgid7gWjQ813ryWEcuEHHNL5ntzmXYmu"
    print("Warning: Could not find PINECONE_API_KEY environment variable. Using hardcoded key.")

if not PINECONE_API_KEY:
    raise EnvironmentError("PINECONE_API_KEY not set. Please set it as an environment variable.")

def scrape_page(url: str) -> Document:
    """
    Scrapes a single webpage, extracts text, and returns it as a LangChain Document.
    """
    print(f"Scraping: {url}")
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, 'html.parser')

        # --- FIX 1: Updated scraper selector ---
        # Re-inspected the site. The main content is in a div with class 'content-area'.
        content_area = soup.find('div', class_='content-area')
        
        if not content_area:
            print(f"  Warning: No 'div.content-area' found for {url}. Falling back to full body text.")
            text_content = soup.get_text(separator=" ", strip=True)
        else:
            print(f"  Successfully found 'div.content-area' for {url}.")
            text_content = content_area.get_text(separator=" ", strip=True)
        
        text_content = ' '.join(text_content.split()) 

        return Document(page_content=text_content, metadata={"source": url})

    except requests.RequestException as e:
        print(f"  Error scraping {url}: {e}")
        return None

def main():
    """
    Main function to run the data ingestion pipeline.
    """
    print("--- Starting Web Data Ingestion ---")

    # --- 2. SCRAPE DATA ---
    print("\nStep 1: Scraping websites...")
    scraped_documents = []
    for url in COLLEGE_URLS:
        doc = scrape_page(url)
        if doc:
            scraped_documents.append(doc)
    
    if not scraped_documents:
        print("No documents were scraped. Exiting.")
        return

    print(f"Successfully scraped {len(scraped_documents)} pages.")

    # --- 3. SPLIT TEXT ---
    print("\nStep 2: Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs_chunks = text_splitter.split_documents(scraped_documents)
    print(f"Split {len(scraped_documents)} documents into {len(docs_chunks)} chunks.")

    # --- 4. LOAD EMBEDDING MODEL ---
    print("\nStep 3: Loading Hugging Face embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'}
    )
    print("Embedding model loaded.")

    # --- 5. INITIALIZE PINECONE & INDEX ---
    print("\nStep 4: Connecting to Pinecone and indexing...")
    
    pc = Pinecone(api_key=PINECONE_API_KEY)
    
    # --- FIX 2: Set environment variable for LangChain ---
    # PineconeVectorStore.from_documents expects the API key 
    # to be in the environment, so we set it here.
    os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
    # --- END OF FIX ---

    # Check if the index exists.
    if PINECONE_INDEX_NAME not in [index['name'] for index in pc.list_indexes().indexes]:
        print(f"  Error: Index '{PINECONE_INDEX_NAME}' does not exist.")
        print(f"  Please run your PDF ingestion script first to create the index,")
        print("  or create it in the Pinecone console with dimension 384 (for this model).")
        return

    print(f"Found index '{PINECONE_INDEX_NAME}'. Adding new documents...")

    # This command adds your new documents to the existing index.
    PineconeVectorStore.from_documents(
        documents=docs_chunks,
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME
    )

    print("\n--- Ingestion Complete! ---")
    print(f"Your index '{PINECONE_INDEX_NAME}' is now populated with your college's web data.")

if __name__ == "__main__":
    main()