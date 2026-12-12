# Hướng dẫn deploy — FHS Book Recommender

## 1. Hiểu nhanh: cái gì load mỗi lần chạy?

| Thành phần | Lưu ở đâu | Lần đầu | Các lần sau (cùng process) |
|------------|-----------|---------|----------------------------|
| **Embedding model** (~500MB–1GB) | `~/.cache/huggingface` (mặc định) | Lần đầu tải qua mạng; mỗi lần mở app load vào RAM 1 lần | Trong cùng process: **không load lại** |
| **Chroma DB** (vector đã build) | `data/artifacts/chroma_db_new2/` | Mở index từ disk | **Cache client** — không build lại |
| **BM25 index** | `data/artifacts/bm25.pkl` | `pickle.load` 1 lần / process | Giữ trong RAM nếu bạn cache (hiện load mỗi query BM25 — nhẹ hơn model) |
| **CSV metadata** | `data/processed/books_processed.csv` | `read_csv` | Notebook/MCP có thể cache DataFrame |

**Trước đây:** mỗi lần `search_semantic()` tạo mới `HuggingFaceEmbeddings` + `Chroma` → rất chậm.

**Hiện tại:** `app/retrieval/resource_cache.py` giữ **1 model + 1 Chroma client** cho đến khi tắt process (Gradio, MCP server, Jupyter kernel).

---

## 1.1 Sơ đồ hệ thống

```mermaid
flowchart TB
  subgraph DP[Data Processing]
    DP1[Crawl raw data]
    DP2[Post processing]
    DP3[Clean and standardize]
    DP4[books_processed.csv]
    DP1 --> DP2 --> DP3 --> DP4
  end

  subgraph IDX[Indexing]
    E1[Embedding model]
    E2[ChromaDB]
    E3[BM25 index]
    E4[Vector database]
    E1 --> E2 --> E4
    DP4 --> E3
    DP4 --> E2
  end

  subgraph SRV[Serving]
    G[Gradio UI]
    MCP[MCP server]
    R1[Semantic retrieval]
    R2[BM25 retrieval]
    R3[BGE rerank]
    F[Metadata filter]
    C[Resource cache]
    G --> R1
    G --> R2
    G --> R3
    G --> F
    MCP --> R1
    MCP --> R2
    MCP --> R3
    MCP --> F
    R1 --> C
    R2 --> C
    R3 --> C
  end

  subgraph EXT[External]
    HF[HuggingFace cache]
    U[User]
    CD[Claude Desktop]
  end

  U --> G
  U --> CD
  CD --> MCP
  E1 --> HF
  C --> E2
  C --> E4
  C --> E3
  F --> DP4
```

---

## 2. Model embedding (mặc định — không cần copy vào project)

App dùng id HuggingFace: `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`

- **Lần đầu** trên máy: tải vào `C:\Users\<you>\.cache\huggingface\` (vài trăm MB–~1GB, **không** nằm trong folder project).
- **Mỗi lần chạy** Gradio/MCP/notebook: load model vào **RAM một lần**, các lần search sau trong cùng session dùng lại bộ nhớ đó.
- **Tắt app** → lần mở sau load RAM lại (bình thường).

Không bắt buộc `scripts/download_embedding_model.py` (script đó chỉ dùng khi deploy offline / copy máy không có mạng).

---

## 3. Gói artifact để chuyển máy

### Bắt buộc (runtime search)

```text
fhs_book_recommender/
  app/                          # toàn bộ code Python
  requirements.txt
  data/
    processed/books_processed.csv
    artifacts/
      chroma_db_new2/           # vector DB (~ vài trăm MB – vài GB)
      bm25.pkl
      models/   # tùy chọn, chỉ khi USE_LOCAL_EMBEDDING_MODEL=1
    CoverNotAvailable.jpg
  scripts/run_mcp_server.py     # MCP
```

### Không cần copy (có thể build lại)

- `data/raw/`, notebook, `phase_*.ipynb`
- `~/.cache/huggingface` nếu đã có `data/artifacts/models/`

### Ước lượng dung lượng

| Thành phần | ~Size |
|------------|-------|
| Model embedding | 0.5–1.2 GB |
| Chroma `chroma_db_new2` | tùy số sách |
| `books_processed.csv` | ~ vài chục MB |
| `bm25.pkl` | ~ vài chục MB |

---

## 4. Cài trên máy mới (Windows)

```powershell
# 1. Giải nén / copy folder fhs_book_recommender
cd E:\fhs_book_recommender

# 2. Python 3.11+ venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Kiểm tra (lần đầu sẽ tải model vào ~/.cache/huggingface)
python -c "from app.retrieval.resource_cache import get_chroma_db; from pathlib import Path; get_chroma_db(Path('data/artifacts/chroma_db_new2')); print('OK')"

# 5a. Gradio UI
python -m app.ui.gradio_app

# 5b. MCP — xem app/mcp_server/README.md + claude_desktop_config.example.json
python scripts\run_mcp_server.py
```

---

## 5. Docker (tùy chọn)

```powershell
cd fhs_book_recommender
docker build -t fhs-books .
docker run --rm -p 7860:7860 -v "%cd%\data:/app/data" fhs-books
```

Mở http://127.0.0.1:7860

**Lưu ý:** Image cần mount `data/` có đủ Chroma + model + CSV. Build image trên máy đã có `data/artifacts/models/` hoặc mount volume sau.

---

## 6. Biến môi trường

| Biến | Mục đích |
|------|----------|
| `EMBEDDING_MODEL_PATH` | Đường dẫn folder model local |
| `EMBEDDING_DEVICE` | `cpu` (mặc định) hoặc `cuda` nếu có GPU |
| `GOOGLE_API_KEY` | Chỉ cần cho Phase 7 LLM judge / Gemini |
| `PYTHONPATH` | Trỏ tới `fhs_book_recommender` (MCP Claude Desktop) |

Xem `.env` (neu can).

---

## 7. MCP Claude Desktop (nhắc lại)

```json
{
  "mcpServers": {
    "fhs-books": {
      "command": "E:\\...\\.venv\\Scripts\\python.exe",
      "args": ["E:\\...\\fhs_book_recommender\\scripts\\run_mcp_server.py"],
      "cwd": "E:\\...\\fhs_book_recommender",
      "env": { "PYTHONPATH": "E:\\...\\fhs_book_recommender" }
    }
  }
}


{
  "mcpServers": {
    "fhs-books": {
      "command": "E:\\NLP_Project_FHS\\.venv\\Scripts\\python.exe",
      "args": [
        "E:\\NLP_Project_FHS\\fhs_book_recommender\\scripts\\run_mcp_server.py"
      ],
      "cwd": "E:\\NLP_Project_FHS\\fhs_book_recommender",
      "env": {
        "PYTHONPATH": "E:\\NLP_Project_FHS\\fhs_book_recommender"
      }
    }
  }
}
```

Model chỉ load **1 lần** khi Claude mở MCP; giữ connection = không load lại.
E:\NLP_Project_FHS\.venv\Scripts\python.exe E:\NLP_Project_FHS\fhs_book_recommender\scripts\run_mcp_server.py

---

## 8. Gradio / MCP “xoay mãi” không trả lời

**Nguyên nhân thường gặp:**

1. **Lần đầu load model** (~1–3 phút CPU, ~500MB–1GB) — không có progress bar trong Gradio.
2. **Lần đầu trên máy** → HuggingFace tải vào cache user (~1–5 phút tùy mạng). Đợi log `[fhs] Model ready`.
3. **Sai Chroma collection** — index Phase 3 lưu ở collection `langchain`, không phải `books`. Code đã auto-detect; có thể set `CHROMA_COLLECTION=langchain`.

**Cách xử lý:**

```powershell
# Warmup thủ công (xem log)
python -c "from pathlib import Path; from app.retrieval.resource_cache import warmup_retrieval; warmup_retrieval(Path('data/artifacts/chroma_db_new2'))"

# Gradio: đợi log "Chroma ready" rồi mới bấm Tim kiem
python -m app.ui.gradio_app
```

Notebook `phase_6_gradio.ipynb`: chạy cell **warmup** trước cell `demo.launch()`.

MCP: `run_mcp_server.py` warmup khi start — xem log Claude `[fhs] Model ready`.

### MCP — luồng 2 bước (semantic rồi mới lọc)

1. `semantic_search(query, top_k=15)` — chỉ gửi **ngữ nghĩa**, không gửi author/giá/năm.
2. `filter_books(product_codes=[...], author="hugo", ...)` — lọc metadata trên kết quả bước 1.

Tác giả/NXB/dịch giả: **không phân biệt hoa thường** (so sánh lowercase, chứa chuỗi).

Gradio / notebook: cùng logic — tìm semantic trước, lọc metadata sau (xem `app/ui/gradio_app.py`).

**Notebook:** nên dùng `python -m app.ui.gradio_app` hoặc `from app.ui.gradio_app import launch` thay vì copy code cũ trong `phase_6_gradio.ipynb`.

---

## 9. FAQ

**Q: Jupyter notebook vẫn chậm lần đầu?**  
A: Lần đầu trong kernel vẫn phải load model vào RAM (~30s–2 phút CPU). Các cell sau trong **cùng kernel** dùng cache.

**Q: Chroma có “load sẵn” không?**  
A: Vector **đã lưu trên disk** trong `chroma_db_new2`. Khi chạy chỉ **mở** DB + embed query (không embed lại toàn bộ 30k sách).

**Q: Copy sang máy không có internet?**  
A: Copy `chroma_db_new2` + `bm25.pkl` + CSV + code. Máy mới cần internet lần đầu để HuggingFace cache model (hoặc copy folder `~/.cache/huggingface`).

**Q: GPU?**  
A: Set `EMBEDDING_DEVICE=cuda` và cài PyTorch có CUDA.
