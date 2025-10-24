from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key="pcsk_6tYu9x_C52pRQ5zdKo51cBNcATbDJZJt6FkTrwdgid7gWjQ813ryWEcuEHHNL5ntzmXYmu")

index_name = "bms-rag"

# Check if index exists before deleting
if index_name in [i["name"] for i in pc.list_indexes()]:
    print(f"🗑️ Deleting old index: {index_name}")
    pc.delete_index(index_name)
else:
    print(f"ℹ️ No existing index found with name: {index_name}")

# Create new one with correct dimension (384)
print(f"📦 Creating index: {index_name} with dim=384")
pc.create_index(
    name=index_name,
    dimension=384,
    metric="cosine",
    spec=ServerlessSpec(
        cloud="aws",      # or "gcp"
        region="us-east-1"  # choose your Pinecone region
    )
)

print("✅ Index ready with dimension 384")
