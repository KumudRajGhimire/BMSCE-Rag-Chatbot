import os
import pdfplumber
import time
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone

# ----------------------
# Configuration Section
# ----------------------
pinecone_api_key = "pcsk_6tYu9x_C52pRQ5zdKo51cBNcATbDJZJt6FkTrwdgid7gWjQ813ryWEcuEHHNL5ntzmXYmu"   # Replace with your Pinecone API Key
index_name = "bms-rag"                        # Replace with your Pinecone Index Name
model_name = "sentence-transformers/all-MiniLM-L6-v2"  # Free HF model
pdf_folder = r"C:\Users\kumud\projects and codes\rag\data"

# ----------------------
# Resume Support
# ----------------------
start_batch = 0
batch_size = 50

# ----------------------
# Initialize Clients
pc = Pinecone(api_key=pinecone_api_key)
embedding_model = HuggingFaceEmbeddings(model_name=model_name)

# Detect embedding dimension
test_vec = embedding_model.embed_query("test text")
dimension = len(test_vec)
print(f"✅ Embedding model '{model_name}' outputs dimension: {dimension}")

# Check Pinecone index
indexes = [i["name"] for i in pc.list_indexes()]
if index_name in indexes:
    desc = pc.describe_index(index_name)
    print(f"ℹ️ Found Pinecone index '{index_name}' with dimension {desc.dimension}")
    if desc.dimension != dimension:
        raise ValueError(
            f"❌ Dimension mismatch! Index={desc.dimension}, Model={dimension}\n"
            f"👉 Delete the old index and rerun:\n"
            f"   pc.delete_index('{index_name}')\n"
            f"   pc.create_index(name='{index_name}', dimension={dimension}, metric='cosine')"
        )
else:
    print(f"⚠️ Index '{index_name}' not found. Creating new one...")
    pc.create_index(
        name=index_name,
        dimension=dimension,
        metric="cosine"
    )
    print(f"✅ Created new index '{index_name}' with dimension {dimension}")

index = pc.Index(index_name)

# ----------------------
# Safe PDF Extraction Function
# ----------------------
def extract_text(file_path):
    try:
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text
    except Exception as e:
        print(f"⚠️ Failed to process {file_path}: {e}")
        return None

# ----------------------
# Chunk Preparation
# ----------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_chunks = []

for filename in os.listdir(pdf_folder):
    if filename.endswith(".pdf"):
        file_path = os.path.join(pdf_folder, filename)
        print(f"📄 Processing {filename}...")
        text = extract_text(file_path)
        if not text:
            continue
        splits = splitter.split_text(text)
        for i, chunk in enumerate(splits):
            all_chunks.append({
                "id": f"{filename}-{i}",
                "text": chunk,
                "metadata": {"source": filename}
            })

# ----------------------
# Upload to Pinecone in Batches
# ----------------------
for i in range(start_batch * batch_size, len(all_chunks), batch_size):
    batch = all_chunks[i:i + batch_size]
    print(f"⬆️ Uploading batch {i // batch_size + 1} of {(len(all_chunks) - 1) // batch_size + 1}")
    vectors = []
    for item in batch:
        try:
            embedding = embedding_model.embed_query(item["text"])
            
            # --- FIX IS HERE ---
            # Create a new metadata dict that includes *both* the source and the text
            full_metadata = item["metadata"].copy()
            full_metadata['text'] = item["text"] # This is what main.py is looking for
            # --- END OF FIX ---

            vectors.append({
                "id": item["id"],
                "values": embedding,
                "metadata": full_metadata  # Use the new, complete metadata
            })
        except Exception as e:
            print(f"⚠️ Embedding failed for {item['id']}: {e}")
            continue
    if vectors:
        try:
            index.upsert(vectors=vectors)
            print(f"✅ Uploaded {len(vectors)} vectors.")
        except Exception as e:
            print(f"❌ Failed to upload batch {i // batch_size + 1}: {e}")
            break
    else:
        print("⚠️ No vectors in this batch to upload.")
    time.sleep(1)

print("🎉 Script execution completed successfully!")
