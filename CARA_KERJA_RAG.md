# Cara Kerja Sistem Multimodal RAG - BANASPATI Academic Assistant

## 1. Arsitektur Sistem secara Umum

Sistem BANASPATI Academic Assistant menggunakan pendekatan **Multimodal Retrieval-Augmented Generation (RAG)** untuk menjawab pertanyaan seputar akademik berdasarkan dokumen yang tersedia. Arsitektur sistem terdiri dari beberapa komponen utama:

```
User Query → Query Processing → Document Retrieval → Context Assembly → LLM Generation → Response
```

## 2. Pipeline Pemrosesan Dokumen (Document Processing)

### 2.1 Ingesting Dokumen
Dokumen akademik (PDF, gambar, dll) diproses melalui tahap:

1. **Document Loading**: Membaca dokumen dari berbagai format (PDF, DOCX, gambar, dll)
2. **Multimodal Processing**: 
   - Teks diekstrak menggunakan OCR untuk dokumen berbasis gambar/scan
   - Tabel dan diagram diproses secara terpisah
   - Metadata (sumber, halaman, tanggal) disimpan untuk tracking
3. **Chunking**: Dokumen dibagi menjadi chunk yang optimal untuk retrieval
   - Chunk size: 500-1000 tokens (dapat dikonfigurasi)
   - Overlap: 50-100 tokens untuk menjaga konteks
   - Strategi: RecursiveCharacterTextSplitter atau Semantic Chunking
4. **Embedding Generation**: Setiap chunk dikonversi menjadi vector embedding menggunakan model embedding (contoh: `sentence-transformers/all-MiniLM-L6-v2` atau `BAAI/bge-small-en-v1.5`)
5. **Vector Storage**: Embedding disimpan ke vector database (contoh: ChromaDB, FAISS, atau Qdrant)

### 2.2 Metadata dan Indexing
Setiap chunk menyimpan metadata:
- `source`: Nama file dokumen
- `page`: Nomor halaman
- `chunk_id`: Identifier unik
- `document_type`: Tipe dokumen (kurikulum, jadwal, peraturan, dll)
- `timestamp`: Waktu ingest

## 3. Pipeline Retrieval

### 3.1 Query Processing
Ketika user mengajukan pertanyaan:

1. **Query Understanding**: Pertanyaan diproses untuk memahami intent
2. **Query Transformation** (opsional): 
   - HyDE (Hypothetical Document Embeddings): Generate hypothetical answer untuk improve retrieval
   - Query expansion: Menambah sinonim atau related terms
   - Multi-query: Generate beberapa variasi query untuk coverage lebih baik

### 3.2 Retrieval Strategy
Sistem menggunakan **Hybrid Retrieval** yang menggabungkan:

1. **Dense Retrieval (Semantic Search)**:
   - Query di-embed menggunakan model embedding yang sama dengan dokumen
   - Cosine similarity search di vector database
   - Mengembalikan top-k chunks berdasarkan semantic similarity

2. **Sparse Retrieval (Keyword Search)** (opsional):
   - BM25 atau TF-IDF untuk exact keyword matching
   - Berguna untuk query dengan istilah spesifik (kode mata kuliah, nama dosen, dll)

3. **Re-ranking** (opsional):
   - Cross-encoder model (contoh: `cross-encoder/ms-marco-MiniLM-L-6-v2`) untuk re-rank hasil retrieval
   - Meningkatkan precision dengan mempertimbangkan interaksi query-document secara lebih dalam

### 3.3 Context Assembly
Hasil retrieval diproses lebih lanjut:

1. **Context Filtering**: Hapus chunk yang tidak relevan (score threshold)
2. **Context Compression**: Gabungkan chunk yang overlap atau redundant
3. **Context Ordering**: Urutkan chunk berdasarkan relevansi atau urutan dokumen asli
4. **Source Tracking**: Simpan metadata sumber untuk setiap chunk

## 4. Pipeline Generation

### 4.1 Prompt Construction
Context yang sudah di-retrieve disusun menjadi prompt:

```
System: Kamu adalah BANASPATI, asisten akademik untuk mahasiswa IT. 
Jawab pertanyaan berdasarkan konteks yang diberikan. 
Jika informasi tidak ada dalam konteks, katakan "Maaf, informasi tersebut tidak tersedia dalam database saya."

Context:
[Chunk 1 - Source: kurikulum_2024.pdf, Page 5]
...

[Chunk 2 - Source: jadwal_kuliah.pdf, Page 12]
...

User Question: {query}

Answer:
```

### 4.2 LLM Generation
Model LLM (max 9B parameters) menghasilkan jawaban:

- **Model Options**: 
  - API-based: Gemini 1.5 Flash, GPT-4o-mini, Claude Haiku
  - Local: Llama 3.2 3B, Phi-3-mini, Qwen2 1.5B
- **Inference Parameters**:
  - Temperature: 0.1-0.3 (low untuk factual accuracy)
  - Max tokens: 512-1024
  - Top-p: 0.9
- **Grounding**: Model di-instruct untuk hanya menjawab berdasarkan context yang diberikan

### 4.3 Post-processing
Jawaban diproses untuk:
- Verifikasi bahwa jawaban grounded pada context
- Ekstrak sitasi/sumber jika ada
- Format jawaban untuk readability

## 5. Multimodal Capabilities

Sistem mendukung pemrosesan multimodal:

1. **Text Processing**: Dokumen teks biasa
2. **Image Processing**: 
   - OCR untuk teks dalam gambar (Tesseract, PaddleOCR)
   - Vision model untuk memahami diagram/chart (jika diperlukan)
3. **Table Extraction**: 
   - Deteksi tabel dari PDF/gambar
   - Konversi ke format terstruktur (markdown/HTML)
4. **Layout Analysis**: Mempertahankan struktur dokumen (heading, paragraph, list)

## 6. Fallback Mechanism

Jika informasi tidak ditemukan:

1. **Confidence Threshold**: Jika similarity score < threshold, sistem menyatakan informasi tidak tersedia
2. **Explicit Instruction**: Model di-instruct untuk tidak berhalusinasi
3. **Confidence Score**: Sistem dapat menampilkan confidence level berdasarkan retrieval scores

## 7. Evaluasi Sistem

### 7.1 Metrik Akurasi/Kualitas

**RAGAS Metrics**:
- **Faithfulness**: Seberapa setia jawaban terhadap context yang diberikan
- **Answer Relevancy**: Seberapa relevan jawaban dengan pertanyaan
- **Context Precision**: Seberapa presisi context yang di-retrieve
- **Context Recall**: Seberapa lengkap context mencakup informasi yang dibutuhkan

**LLM-as-a-Judge (Gemini 3 Flash)**:
- **Correctness**: Kebenaran factual jawaban
- **Faithfulness**: Kesetiaan terhadap source
- **Relevance**: Relevansi dengan pertanyaan
- **Completeness**: Kelengkapan jawaban
- **Source Support**: Dukungan dari sumber
- **Hallucination Detection**: Deteksi informasi yang tidak ada di source

### 7.2 Metrik Inferensi

- **Retrieval Latency**: Waktu untuk retrieve context (ms)
- **Generation Latency**: Waktu untuk generate jawaban (ms)
- **End-to-End Latency**: Total waktu dari query ke response (ms)
- **TTFT (Time to First Token)**: Waktu sampai token pertama muncul (jika streaming)
- **Token Usage**: Jumlah token yang digunakan (input + output)
- **Throughput**: Tokens per second
- **Resource Usage**: RAM/VRAM usage untuk local model
- **Cost Estimation**: Estimasi biaya untuk API-based model

## 8. Eksplorasi dan Optimasi

### 8.1 Area Eksplorasi

1. **Document Processing**:
   - Chunk size optimization (256, 512, 1024 tokens)
   - Chunking strategy comparison (recursive, semantic, document-aware)
   - Metadata enrichment strategies

2. **Retrieval Optimization**:
   - Embedding model comparison
   - Top-k parameter tuning (5, 10, 20)
   - Hybrid retrieval vs dense-only
   - Re-ranking strategies

3. **Generation Optimization**:
   - Prompt engineering (few-shot vs zero-shot)
   - Model comparison (API vs local)
   - Temperature dan parameter tuning
   - Context window utilization

4. **Multimodal Processing**:
   - OCR accuracy optimization
   - Table extraction methods
   - Image understanding approaches

### 8.2 Configuration Selection

Konfigurasi terbaik dipilih berdasarkan:
- Trade-off antara akurasi dan latency
- Cost-effectiveness
- Resource constraints
- Use case requirements

## 9. Demo Sandbox

Sistem menyediakan interface interaktif untuk:
- Menerima pertanyaan baru dari penguji
- Menampilkan full pipeline output:
  - Retrieved context dengan sumber
  - Final context yang dikirim ke model
  - Generated answer
  - Real-time metrics (latency, token usage, dll)
- Audit trail untuk setiap query

## 10. Limitasi Sistem

1. **Knowledge Cutoff**: Hanya menjawab berdasarkan dokumen dalam database
2. **Multimodal Accuracy**: OCR dan table extraction mungkin tidak 100% akurat
3. **Context Window**: Terbatas pada context window model (4K-128K tokens)
4. **Hallucination Risk**: Meskipun diminimalkan, risiko hallucination tetap ada
5. **Retrieval Quality**: Kualitas jawaban sangat bergantung pada kualitas retrieval
6. **Domain Specificity**: Hanya efektif untuk domain akademik yang terdokumentasi

## 11. Technical Stack (Contoh)

```python
# Framework
- LangChain / LlamaIndex untuk orchestration
- ChromaDB / FAISS untuk vector database

# Embedding Models
- sentence-transformers/all-MiniLM-L6-v2 (384 dim, fast)
- BAAI/bge-small-en-v1.5 (384 dim, better quality)

# LLM Models
- API: Gemini 1.5 Flash (cost-effective, good quality)
- Local: Llama 3.2 3B (privacy, no API cost)

# Document Processing
- PyMuPDF / pdfplumber untuk PDF
- PaddleOCR untuk OCR
- Unstructured.io untuk multimodal processing

# Evaluation
- RAGAS untuk automated metrics
- Gemini 3 Flash untuk LLM-as-a-Judge
```

## 12. Workflow Lengkap

```
1. User Input
   ↓
2. Query Preprocessing
   - Normalize text
   - Extract entities (optional)
   ↓
3. Retrieval
   - Embed query
   - Search vector database
   - Retrieve top-k chunks
   - Re-rank (optional)
   ↓
4. Context Assembly
   - Filter by threshold
   - Compress/merge chunks
   - Add metadata
   ↓
5. Prompt Construction
   - System prompt
   - Context dengan sumber
   - User question
   ↓
6. LLM Generation
   - Send to model
   - Stream response (optional)
   ↓
7. Post-processing
   - Extract citations
   - Format output
   ↓
8. Metrics Collection
   - Latency tracking
   - Token counting
   - Cost calculation
   ↓
9. Response Display
   - Answer
   - Retrieved context
   - Sources
   - Metrics
```

## 13. Best Practices

1. **Chunk Quality > Quantity**: Lebih baik retrieve 5 chunk yang sangat relevan daripada 20 chunk yang mediocre
2. **Metadata is Crucial**: Metadata yang baik membantu debugging dan audit
3. **Test Diverse Queries**: Uji dengan berbagai tipe pertanyaan (factual, comparative, procedural)
4. **Monitor Retrieval Scores**: Track distribution of similarity scores untuk set threshold yang optimal
5. **Iterate on Prompts**: Prompt engineering adalah iterative process
6. **Evaluate Holistically**: Jangan hanya optimize satu metrik, pertimbangkan trade-offs
7. **Document Decisions**: Catat semua keputusan teknis dan alasannya untuk reproducibility

## 14. Kesimpulan

Sistem Multimodal RAG BANASPATI Academic Assistant menggunakan pendekatan end-to-end yang terstruktur:

1. **Document Processing** yang robust untuk menangani berbagai format dokumen
2. **Hybrid Retrieval** untuk balance antara semantic understanding dan keyword matching
3. **Careful Prompt Engineering** untuk memastikan grounding dan mengurangi hallucination
4. **Comprehensive Evaluation** menggunakan RAGAS dan LLM-as-a-Judge
5. **Transparent Metrics** untuk audit dan debugging

Sistem ini dirancang untuk dapat menjawab pertanyaan akademik secara akurat berdasarkan dokumen yang tersedia, dengan mekanisme fallback untuk kasus informasi tidak tersedia, serta evaluasi yang komprehensif untuk memastikan kualitas dan performa.
