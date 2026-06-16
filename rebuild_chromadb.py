import os, sys, json, re, time
from pathlib import Path
from collections import defaultdict, Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXTRACTED_DIR = os.path.join(BASE_DIR, 'extracted')

# ─── 1. LOAD EXTRACTED (FIXED) ───────────────────────────────────────────────

def load_extracted(extracted_dir):
    manifest_path = Path(extracted_dir) / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    all_records = []
    print(f"Memuat {len(manifest['documents'])} dokumen dari {extracted_dir}/:")

    for doc in manifest["documents"]:
        name = doc["name"]
        base_path = Path(doc["base_path"])

        text_path = base_path / "text.txt"
        if text_path.exists():
            full_text = text_path.read_text(encoding="utf-8")
            blocks = full_text.split("\n\n[PAGE ")
            for block in blocks:
                if not block.strip():
                    continue
                if not block.startswith("["):
                    content = block.strip()
                    page = ""
                else:
                    parts = block.split("]\n", 1)
                    page = parts[0].strip() if len(parts) > 0 else ""
                    content = parts[1].strip() if len(parts) > 1 else ""
                if content:
                    all_records.append({
                        "source_file": name, "type": "text",
                        "page": page, "image_index": "", "image_path": "",
                        "content": content
                    })

        img_path = base_path / "images_metadata.json"
        if img_path.exists():
            with open(img_path, "r", encoding="utf-8") as f:
                images = json.load(f)
            for img in images:
                ocr = img.get("ocr_text", "") or ""
                ctx = img.get("context_before", "") or ""
                content = ocr.strip() or ctx.strip()
                all_records.append({
                    "source_file": name, "type": "image_ocr",
                    "page": str(img.get("page", "")),
                    "image_index": str(img.get("image_index_on_page", "")),
                    "image_path": img.get("path", ""),
                    "content": content[:2000] if content else f'(gambar hal.{img["page"]})'
                })

        tables_path = base_path / "tables_metadata.json"
        if tables_path.exists():
            with open(tables_path, "r", encoding="utf-8") as f:
                tables = json.load(f)
            for tbl in tables:
                csv_file = tbl.get("file", "")
                csv_path = base_path / "tables" / csv_file
                if csv_path.exists():
                    csv_content = csv_path.read_text(encoding="utf-8").strip()
                    if len(csv_content) > 20:
                        all_records.append({
                            "source_file": name, "type": "image_ocr",
                            "page": str(tbl.get("page", "")),
                            "image_index": str(tbl.get("table_index_on_page", "")),
                            "image_path": tbl.get("source_image", ""),
                            "content": csv_content[:2000]
                        })

        json_search_paths = [
            base_path / "tables" / "images",
            base_path,
        ]
        loaded_jsons = {}
        for search_dir in json_search_paths:
            if search_dir.exists():
                for jf in sorted(search_dir.glob("*.json")):
                    if jf.name in ("manifest.json", "images_metadata.json", "tables_metadata.json"):
                        continue
                    if jf.name in loaded_jsons:
                        continue
                    with open(jf, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    jadwal_list = data.get("jadwal", [])
                    if not jadwal_list:
                        continue
                    loaded_jsons[jf.name] = (jf, data)
        for jf_name, (jf, data) in loaded_jsons.items():
            jadwal_list = data.get("jadwal", [])
            src_img = data.get("source_file", jf.stem)
            page_num = ""
            tbl_idx = ""
            for tbl in (json.load(open(tables_path, "r", encoding="utf-8")) if tables_path.exists() else []):
                if tbl.get("source_image") == src_img:
                    page_num = str(tbl.get("page", ""))
                    tbl_idx = str(tbl.get("table_index_on_page", ""))
                    break
            lines = []
            for j in jadwal_list:
                hari = j.get("hari", "")
                sesi = f"{j.get('sesi_mulai','')}-{j.get('sesi_selesai','')}"
                ruang = j.get("ruangan", "")
                mk = j.get("matakuliah", "")
                sks = j.get("sks", "")
                smt = j.get("semester", "")
                dosen = ", ".join(j.get("dosen", []))
                tipe = j.get("tipe", "")
                catatan = j.get("catatan", "")
                line = f"[{tipe.upper()}] {hari} {sesi} | {ruang} | {mk}"
                if sks: line += f" | {sks} SKS"
                if smt: line += f" | Smt {smt}"
                if dosen: line += f" | Dosen: {dosen}"
                if catatan: line += f" | Catatan: {catatan}"
                lines.append(line)
            if lines:
                content = f"Jadwal terstruktur ({src_img}):\n" + "\n".join(lines)
                all_records.append({
                    "source_file": name, "type": "table_structured",
                    "page": page_num,
                    "image_index": tbl_idx,
                    "image_path": src_img,
                    "content": content[:4000]
                })

        text_count = sum(1 for r in all_records if r["source_file"] == name and r["type"] == "text")
        img_count = sum(1 for r in all_records if r["source_file"] == name and r["type"] == "image_ocr")
        tbl_count = sum(1 for r in all_records if r["source_file"] == name and r["type"] == "table_structured")
        print(f"  \u2713 {name}: {text_count} halaman, {img_count} gambar, {tbl_count} tabel terstruktur")

    return all_records


print("=" * 60)
print(" STEP 1: MEMUAT DATA EKSTRAKSI")
print("=" * 60)
raw_records = load_extracted(EXTRACTED_DIR)
print(f"\nTotal record: {len(raw_records)}")

# ─── 2. CHUNKING ─────────────────────────────────────────────────────────────

from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE_SMALL = 500
CHUNK_SIZE_LARGE = 1500
CHUNK_OVERLAP = 300

LARGE_CHUNK_DOCUMENTS = [
    'Kurikulum',
    'Peraturan_Akademik',
    'Sosialisasi_Magang',
    'Jadwal_Perkuliahan',
    'Kalender-Akademik',
    'Nilai_snbt',
]

text_splitter_small = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE_SMALL, chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", ", ", " ", ""],
    length_function=len, is_separator_regex=False,
)

text_splitter_large = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE_LARGE, chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", ", ", " ", ""],
    length_function=len, is_separator_regex=False,
)

def clean_text_for_chunking(text):
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def chunk_documents(records, splitter_small, splitter_large, large_docs):
    chunks = []
    grouped = defaultdict(list)
    for r in records:
        grouped[r['source_file']].append(r)

    for source_file, source_records in grouped.items():
        splitter = splitter_large if any(d in source_file for d in large_docs) else splitter_small
        chunk_size = splitter.chunk_size if hasattr(splitter, 'chunk_size') else 1000
        text_records = [r for r in source_records if r['type'] == 'text']
        ocr_records = [r for r in source_records if r['type'] in ('image_ocr', 'table_structured')]

        text_records_sorted = sorted(text_records, key=lambda x: int(x.get('page', 0) or 0))
        combined_text = ""
        page_map = []
        for r in text_records_sorted:
            start_idx = len(combined_text)
            combined_text += "\n\n" + clean_text_for_chunking(r['content'])
            page_map.append((start_idx, len(combined_text), r.get('page', '')))

        if combined_text.strip():
            splits = splitter.split_text(combined_text)
            for idx, chunk_text in enumerate(splits):
                pos = combined_text.find(chunk_text[:50]) if len(chunk_text) > 50 else combined_text.find(chunk_text)
                page = ""
                for start, end, pg in page_map:
                    if start <= pos < end:
                        page = pg
                        break
                chunks.append({
                    'text': chunk_text,
                    'metadata': {
                        'source_file': source_file, 'page': str(page),
                        'content_type': 'text', 'chunk_index': idx
                    }
                })

        for r in ocr_records:
            ocr_text = clean_text_for_chunking(r['content'])
            if not ocr_text or len(ocr_text) < 10:
                continue
            if len(ocr_text) > chunk_size:
                splits = splitter.split_text(ocr_text)
            else:
                splits = [ocr_text]
            for idx, chunk_text in enumerate(splits):
                chunks.append({
                    'text': chunk_text,
                    'metadata': {
                        'source_file': source_file,
                        'page': str(r.get('page', '')),
                        'content_type': r['type'],
                        'chunk_index': idx,
                        'image_path': r.get('image_path', '')
                    }
                })

    return chunks

print("\n" + "=" * 60)
print(" STEP 2: CHUNKING DOKUMEN")
print("=" * 60)
all_chunks = chunk_documents(raw_records, text_splitter_small, text_splitter_large, LARGE_CHUNK_DOCUMENTS)
print(f"Total chunks: {len(all_chunks)}")

# Stats
chunk_lengths = [len(c['text']) for c in all_chunks]
import numpy as np
print("\n--- STATISTIK CHUNK ---")
print(f"  Total: {len(all_chunks)}")
print(f"  Rata-rata: {np.mean(chunk_lengths):.0f} char")
print(f"  Min: {np.min(chunk_lengths)} char")
print(f"  Max: {np.max(chunk_lengths)} char")
print("\n  --- Distribusi per dokumen ---")
source_counts = Counter(c['metadata']['source_file'] for c in all_chunks)
for src, cnt in source_counts.most_common():
    src_lens = [len(c['text']) for c in all_chunks if c['metadata']['source_file'] == src]
    print(f"  {src:<50} {cnt:>5} chunks | avg {np.mean(src_lens):.0f} char")

# ─── 3. EMBEDDING & CHROMADB ────────────────────────────────────────────────

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.config import Settings

EMBEDDING_MODEL_NAME = 'intfloat/multilingual-e5-base'
CHROMA_PERSIST_DIR = os.path.join(BASE_DIR, 'banaspati_chromadb')
COLLECTION_NAME = 'banaspati_akademik'

print("\n" + "=" * 60)
print(" STEP 3: MEMUAT MODEL EMBEDDING")
print("=" * 60)
print(f" Model: {EMBEDDING_MODEL_NAME}")
start = time.time()
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
print(f" Model dimuat dalam {time.time() - start:.2f} detik")
print(f"   Dimensi: {embedding_model.get_sentence_embedding_dimension()}")
print(f"   Max seq: {embedding_model.max_seq_length}")

print("\n" + "=" * 60)
print(" STEP 4: INDEXING KE CHROMADB")
print("=" * 60)
SharedSystemClient.clear_system_cache()

chroma_client = chromadb.PersistentClient(
    path=CHROMA_PERSIST_DIR,
    settings=Settings(allow_reset=True, anonymized_telemetry=False)
)
chroma_client.reset()
print("  Database di-reset untuk memulai fresh")

collection = chroma_client.create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)
print(f" Collection '{COLLECTION_NAME}' siap")

BATCH_SIZE = 200
print(f"\n Memproses {len(all_chunks)} chunks (batch={BATCH_SIZE})...")
start_time = time.time()

for i in range(0, len(all_chunks), BATCH_SIZE):
    batch = all_chunks[i:i + BATCH_SIZE]
    ids = [f"chunk_{i + j}" for j in range(len(batch))]
    texts = [c['text'] for c in batch]
    metadatas = [c['metadata'] for c in batch]
    prefixed_texts = [f"passage: {t}" for t in texts]
    embeddings = embedding_model.encode(prefixed_texts, show_progress_bar=True).tolist()

    collection.add(
        ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas
    )

    processed = min(i + BATCH_SIZE, len(all_chunks))
    elapsed = time.time() - start_time
    print(f"  Batch {i // BATCH_SIZE + 1}: {processed}/{len(all_chunks)} chunks ({elapsed:.0f}s)")

total_time = time.time() - start_time
print(f"\n\n Indexing selesai!")
print(f"  Total chunks  : {collection.count()}")
print(f"  Waktu indexing: {total_time:.2f} detik")

# ─── 5. BUILD BM25 INDEX ─────────────────────────────────────────────────────

import pickle
from rank_bm25 import BM25Okapi

BM25_INDEX_PATH = os.path.join(BASE_DIR, 'banaspati_bm25_index.pkl')

all_docs_texts = [c['text'] for c in all_chunks]
all_docs_ids = [f"chunk_{i}" for i in range(len(all_chunks))]
all_docs_metadatas = [c['metadata'] for c in all_chunks]

def tokenize_bm25(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return text.split()

print("\n" + "=" * 60)
print(" STEP 5: BUILDING BM25 INDEX")
print("=" * 60)

tokenized_corpus = [tokenize_bm25(doc) for doc in all_docs_texts]
bm25_index = BM25Okapi(tokenized_corpus)

with open(BM25_INDEX_PATH, 'wb') as f:
    pickle.dump({
        'bm25_index': bm25_index,
        'all_docs_texts': all_docs_texts,
        'all_docs_ids': all_docs_ids,
        'all_docs_metadatas': all_docs_metadatas,
    }, f)

print(f" BM25 index built: {len(tokenized_corpus)} documents")
print(f" Saved to: {BM25_INDEX_PATH}")

# ─── 6. VERIFIKASI ──────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print(" VERIFIKASI: Query jadwal senin")
print("=" * 60)
query = "jadwal mata kuliah kelas a semester 4 pada hari senin"
prefixed_query = f"query: {query}"
q_emb = embedding_model.encode([prefixed_query]).tolist()
results = collection.query(query_embeddings=q_emb, n_results=10)

print(f"Query: {query}\n")
print("Top 5 retrieved chunks:")
for i, (doc, meta, dist) in enumerate(zip(
    results['documents'][0][:5],
    results['metadatas'][0][:5],
    results['distances'][0][:5]
)):
    sim = 1 - dist
    print(f"\n  [{i+1}] Source: {meta.get('source_file','?')} | Page: {meta.get('page','?')} | Score: {sim:.4f}")
    print(f"       Text: {doc[:150]}...")

print("\n" + "=" * 60)
print(" SELESAI! Database telah diperbarui.")
print("=" * 60)
