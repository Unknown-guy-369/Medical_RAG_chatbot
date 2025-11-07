import os
import glob
import numpy as np
import faiss
import pickle
import gc
from tqdm import tqdm
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

PDF_DIR = "../HackACure-Dataset/Dataset/"
INDEX_PATH = "medical_faiss_index"
BATCH_SIZE = 200  # adjust for memory (200–500 recommended)

def load_and_chunk_pdfs(pdf_dir):
    print("📂 Loading all PDFs and chunking text...")
    all_chunks = []
    pdf_files = glob.glob(os.path.join(pdf_dir, "*.pdf"))

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    
    for path in tqdm(pdf_files, desc="Loading PDFs"):
        loader = PyMuPDFLoader(path)
        docs = loader.load()
        chunks = splitter.split_documents(docs)
        all_chunks.extend(chunks)
    print(f"✅ Total chunks created: {len(all_chunks)}")
    return all_chunks

def build_faiss_index(chunks, index_path):
    embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    texts = [c.page_content for c in chunks]

    print(f"⚙️ Building FAISS index for {len(texts)} chunks...")
    all_embeddings = []

    # Create embeddings in batches
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding batches"):
        batch = texts[i:i + BATCH_SIZE]
        embs = embedder.embed_documents(batch)
        all_embeddings.extend(embs)
        
        # Memory management
        gc.collect()

    embeddings = np.array(all_embeddings).astype("float32")
    print(f"💾 Embedding matrix shape: {embeddings.shape}")

    # Build FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    # Save index and metadata
    faiss.write_index(index, f"{index_path}.faiss")
    with open(f"{index_path}_meta.pkl", "wb") as f:
        pickle.dump(texts, f)

    print(f"✅ FAISS index saved at {index_path}.faiss")

def query_index(query, index_path, top_k=3):
    embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    index = faiss.read_index(f"{index_path}.faiss")

    with open(f"{index_path}_meta.pkl", "rb") as f:
        texts = pickle.load(f)

    query_vec = np.array([embedder.embed_query(query)]).astype("float32")
    D, I = index.search(query_vec, top_k)

    print("\n🔍 Top Results:")
    for idx in I[0]:
        print("-", texts[idx][:300], "...\n")

if __name__ == "__main__":
    chunks = load_and_chunk_pdfs(PDF_DIR)
    build_faiss_index(chunks, INDEX_PATH)
    query_index("side effects of chemotherapy in elderly patients", INDEX_PATH)
