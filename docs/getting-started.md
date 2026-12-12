# Getting Started - FHS Book Recommender

Tài liệu này được sinh từ source code, file cấu hình và tài liệu hiện có trong repository. Mọi thông tin dưới đây đều được suy ra trực tiếp từ code hoặc cấu hình thực tế. Nếu một mục chưa thấy trong source code, tài liệu sẽ ghi rõ: **Chưa tìm thấy trong source code.**

## 1. Giới thiệu dự án

FHS Book Recommender là hệ thống gợi ý sách tiếng Việt dựa trên:

- **ChromaDB** cho semantic retrieval
- **BM25** cho rerank/hybrid ranking
- **BGE Reranker v2 m3** cho rerank theo cặp `query, document`
- **Gradio** cho giao diện web
- **MCP Server** cho Claude Desktop
- **Jupyter Notebooks** cho các bước EDA, embedding, BM25, hybrid ranking, evaluation

Dữ liệu và artifact chính nằm trong `data/`, gồm:

- `data/raw/books.csv`
- `data/processed/books_processed.csv`
- `data/artifacts/chroma_db_new2/`
- `data/artifacts/bm25.pkl`

## 2. Kiến trúc hệ thống

### 2.1 Nhận định tổng quan

Dựa trên cấu trúc thư mục và entrypoint, đây là một **monolith Python** với các lớp chức năng tách theo module:

- Presentation Layer: Gradio UI, MCP tools
- Application Layer: search, rerank, filter orchestration
- Domain/Data Layer: metadata sách, artifact tìm kiếm, CSV, ChromaDB, BM25
- Infrastructure Layer: Hugging Face model cache, filesystem, Docker, Claude Desktop config

Không thấy dấu hiệu của microservice, event-driven, CQRS hay DDD đầy đủ. 

### 2.2 Kiến trúc phù hợp nhất

- **Monolith**: toàn bộ logic nằm trong một repo Python
- **Layered Architecture**: module chia theo chức năng rõ ràng
- **MVC/MVVM**: **Chưa tìm thấy trong source code**
- **Clean Architecture / Hexagonal Architecture**: có một số dấu hiệu tách lớp, nhưng **Chưa tìm thấy trong source code** một boundary chuẩn hóa theo kiểu clean/hexagonal

### 2.3 Sơ đồ kiến trúc

```mermaid
flowchart LR
    U[Người dùng] --> G[Gradio UI]
    U --> C[Claude Desktop]

    G --> SR[search_books]
    C --> MCP[semantic_search, filter_books, get_book_detail]

    SR --> ER[ensure_retrieval_ready]
    MCP --> ER

    ER --> HF[Hugging Face Embedding Model]
    ER --> CH[ChromaDB]

    SR --> BGE[chroma_then_bge_rerank]
    MCP --> BGE
    BGE --> BR[BGERReranker]
    BR --> TF[AutoModelForSequenceClassification]

    SR --> FIL[build_search_filters / apply_metadata_filters]
    MCP --> FIL

    SR --> DATA[books_processed.csv]
    BGE --> DATA
    MCP --> DATA

    SR --> COVER[Book cover resolver]
```

## 3. Cấu trúc thư mục

Bảng dưới đây được suy ra từ cây thư mục thực tế trong workspace.

| Thành phần | Vai trò | Folder | Chức năng | Service | Mục đích | Module | Trách nhiệm |
|---|---|---|---|---|---|---|---|
| Entry points | Điểm khởi động | `scripts/` | Chạy UI, MCP, smoke test, warmup | Python app | Khởi động hệ thống | `run_ui.py`, `run_mcp_server.py`, `smoke_test.py` | Điều phối runtime |
| UI | Giao diện web | `app/ui/` | Gradio Blocks app | Presentation | Tìm kiếm sách cho người dùng cuối | `gradio_app.py` | Render UI, gọi pipeline tìm kiếm |
| MCP | Claude Desktop tools | `app/mcp_server/` | FastMCP server | Presentation / Integration | Expose chức năng tìm sách cho Claude | `server.py`, `formatters.py`, `config.py` | Cung cấp tool MCP |
| Ranking | Xếp hạng | `app/ranking/` | Hybrid ranker, BM25 rerank, BGE rerank | Application | Sắp xếp kết quả | `hybrid_ranker.py`, `semantic_then_bm25.py`, `semantic_then_bge.py`, `bge_reranker.py` | Rerank kết quả |
| Retrieval | Retrieve | `app/retrieval/` | Semantic search, BM25 search, cache | Application / Infrastructure | Lấy candidate ban đầu | `semantic_retriever.py`, `bm25_retriever.py`, `resource_cache.py` | Truy hồi dữ liệu |
| Filters | Lọc metadata | `app/filters/` | Build filter, apply filter, options | Application | Lọc theo tác giả, giá, năm... | `search_filters.py`, `metadata_filter.py`, `post_filter.py`, `filter_options.py` | Áp metadata filters |
| Indexing | Tạo index | `app/indexing/` | BM25 index, tokenization, load CSV | Infrastructure | Build/Load index | `bm25_index.py`, `semantic_index.py` | Hỗ trợ indexing |
| Evaluation | Đánh giá | `app/evaluation/` | Retrieval modes, judges, exports | Application | So sánh phương thức tìm kiếm | `retrieval_modes.py`, `judges.py`, `export_review_csv.py` | Evaluation pipeline |
| Preprocess | Tiền xử lý | `app/preprocess/` | **Chưa thấy file thực thi** | Data prep | Tiền xử lý dữ liệu | `__init__.py` | Placeholder |
| Utils | Tiện ích | `app/utils/` | Resolve ảnh bìa | Support | Hiển thị cover | `book_cover.py` | Resolve cover URL |
| Data raw | Dữ liệu gốc | `data/raw/` | CSV nguồn | Data | Nguồn sách gốc | `books.csv` | Dataset gốc |
| Data processed | Dữ liệu đã xử lý | `data/processed/` | CSV sau preprocessing | Data | Phục vụ retrieval/filter | `books_processed.csv` | Metadata chính |
| Artifacts | Index + model | `data/artifacts/` | Chroma, BM25, model local | Infrastructure | Tăng tốc search | `chroma_db_new2`, `bm25.pkl`, `models/` | Runtime artifact |
| Docs | Tài liệu | `docs/` | Hướng dẫn triển khai | Documentation | Onboarding / deploy | `DEPLOY.md` | Deploy notes |
| Notebooks | Phân tích và thử nghiệm | root `phase_*.ipynb` | EDA, embedding, BM25, hybrid, eval | Analysis | Nghiên cứu và kiểm thử | `phase_2` đến `phase_8` | Notebook workflow |

### 3.1 Thành phần không tìm thấy

| Thành phần | Trạng thái |
|---|---|
| `package.json` | Chưa tìm thấy trong source code |
| `pyproject.toml` | Chưa tìm thấy trong source code |
| `setup.py` | Chưa tìm thấy trong source code |
| `pom.xml` | Chưa tìm thấy trong source code |
| `build.gradle` | Chưa tìm thấy trong source code |
| `docker-compose.yml` | Chưa tìm thấy trong source code |
| `Makefile` | Chưa tìm thấy trong source code |
| `infrastructure/` | Chưa tìm thấy trong source code |
| `deployment/` | Chưa tìm thấy trong source code |
| `database/` | Chưa tìm thấy trong source code |
| `migrations/` | Chưa tìm thấy trong source code |
| API routers/controllers riêng | Chưa tìm thấy trong source code |

## 4. Công nghệ sử dụng

| Nhóm | Công nghệ | Vai trò |
|---|---|---|
| Web UI | `gradio` | Giao diện tìm sách |
| MCP | `mcp` | Expose tool cho Claude Desktop |
| Vector DB | `chromadb`, `langchain-chroma` | Semantic retrieval |
| Embedding | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | Tạo embedding |
| Reranker | `BAAI/bge-reranker-v2-m3` | Rerank theo cặp query-document |
| Tokenizer / Transformer | `transformers`, `torch` | Load và chạy model reranker |
| BM25 | `rank_bm25` | Lexical retrieval/rerank |
| Data | `pandas` | Load CSV, filter metadata |
| API client | `google-genai` | Chỉ dùng cho evaluation/judge |
| Notebook | `jupyter`, `ipykernel` | Phân tích và test |
| Docker base | `python:3.11-slim` | Runtime image |

## 5. Entry point và luồng khởi động

### 5.1 Entry points chính

| Mục đích | File | Ý nghĩa |
|---|---|---|
| Gradio UI | `scripts/run_ui.py` | Chạy giao diện web |
| MCP server | `scripts/run_mcp_server.py` | Chạy MCP stdio cho Claude Desktop |
| Gradio module trực tiếp | `python -m app.ui.gradio_app` | Cách chạy thay thế |
| MCP module trực tiếp | `python -m app.mcp_server` | Có trong README cũ, nhưng entrypoint khuyến nghị là `scripts/run_mcp_server.py` |

### 5.2 Startup sequence - Gradio

1. `scripts/run_ui.py` thêm root repo vào `sys.path`.
2. Import `app.ui.gradio_app.launch`.
3. `launch()` gọi `get_default_reranker()` để warm singleton reranker.
4. `build_app()` tạo Gradio Blocks UI.
5. `demo.launch()` mở UI ở `http://127.0.0.1:7860`.

### 5.3 Startup sequence - MCP

1. `scripts/run_mcp_server.py` đặt một số biến môi trường Hugging Face.
2. Script thêm root repo vào `sys.path`.
3. Import `app.mcp_server.server.main`.
4. `main()` trong `server.py` gọi `get_default_reranker()`.
5. MCP server chạy qua stdio loop để Claude Desktop giao tiếp.

### 5.4 Smoke test / warmup

- `scripts/warmup.py` và `scripts/smoke_test.py` dùng để kiểm tra cache/model/load.
- `scripts/smoke_test.py` gọi warmup, semantic search và filter metadata.

## 6. Dependencies

### 6.1 Framework / thư viện chính

| Dependency | Vai trò |
|---|---|
| `gradio` | Giao diện người dùng |
| `gradio_client` | Client hỗ trợ Gradio |
| `mcp` | MCP server |
| `fastapi` | Có trong dependencies, nhưng **Chưa tìm thấy** router FastAPI riêng trong source hiện tại |
| `uvicorn` | ASGI server dependency |
| `chromadb` | Lưu và search vector DB |
| `langchain`, `langchain-chroma`, `langchain-community` | Wrapper cho Chroma + embeddings |
| `rank_bm25` | BM25 ranking |
| `torch` | Chạy reranker model |
| `transformers` | Load `AutoModelForSequenceClassification` và tokenizer |
| `pandas` | DataFrame, CSV, filter |
| `python-dotenv` | Hỗ trợ env config |
| `google-genai` | Evaluation judge |
| `jupyter`, `ipykernel`, `notebook`, `jupyterlab` | Notebook workflow |

### 6.2 AI models

| Model | Vai trò | Cách dùng |
|---|---|---|
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | Embedding model | Semantic retrieval |
| `BAAI/bge-reranker-v2-m3` | Reranker | Load bằng `AutoModelForSequenceClassification` |

### 6.3 External services

| Dịch vụ | Vai trò | Ghi chú |
|---|---|---|
| Hugging Face Hub | Tải model embedding / reranker | Model cache nằm ở thư mục người dùng |
| Google Gemini API | Evaluation judge | Chỉ dùng trong `app/evaluation/judges.py` |
| Claude Desktop | MCP client | Kết nối qua stdio |

### 6.4 Cache / storage / message queue

| Loại | Trạng thái |
|---|---|
| Message Queue | Chưa tìm thấy trong source code |
| Cache Redis | Chưa tìm thấy trong source code |
| Object Storage | Chưa tìm thấy trong source code |
| File storage | Có: `data/`, Hugging Face cache user |

## 7. Cài đặt môi trường

### 7.1 Prerequisites

| Thành phần | Khuyến nghị / thực tế từ source |
|---|---|
| Python | Python 3.11 (`Dockerfile` dùng `python:3.11-slim`) |
| Java | Chưa tìm thấy trong source code |
| Node.js | Chưa tìm thấy trong source code |
| Docker | Có Dockerfile, nên cài để build image |

### 7.2 Cài local development

```powershell
cd E:\NLP_Project_FHS\fhs_book_recommender
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 7.3 Kiểm tra nhanh artifact

```powershell
python -c "from app.retrieval.resource_cache import warmup_retrieval; from pathlib import Path; warmup_retrieval(Path('data/artifacts/chroma_db_new2')); print('OK')"
```

## 8. Chạy project

### 8.1 Gradio UI

```powershell
cd E:\NLP_Project_FHS\fhs_book_recommender
.\.venv\Scripts\python.exe -m app.ui.gradio_app
```

Hoặc:

```powershell
cd E:\NLP_Project_FHS\fhs_book_recommender
.\.venv\Scripts\python.exe scripts\run_ui.py
```

### 8.2 MCP server

```powershell
cd E:\NLP_Project_FHS\fhs_book_recommender
.\.venv\Scripts\python.exe scripts\run_mcp_server.py
```

### 8.3 Smoke test

```powershell
cd E:\NLP_Project_FHS\fhs_book_recommender
.\.venv\Scripts\python.exe scripts\smoke_test.py
```

### 8.4 Notebook

Các notebook chính nằm ở root repo:

- `phase_2_eda.ipynb`
- `phase_3_embedding.ipynb`
- `phase_4_bm25.ipynb`
- `phase_5_hybrid_rerank.ipynb`
- `phase_6_gradio.ipynb`
- `phase_6_bge_rerank_eval.ipynb`
- `phase_7_evaluate.ipynb`

## 9. Docker

### 9.1 Dockerfile hiện tại

Dockerfile hiện tại:

- dùng `python:3.11-slim`
- cài dependencies từ `requirements.txt`
- copy `app/` và `scripts/`
- mount `data/` ở runtime
- `CMD` mặc định chạy Gradio UI: `python -m app.ui.gradio_app`

### 9.2 Build image

```powershell
cd E:\NLP_Project_FHS\fhs_book_recommender
docker build -t fhs-books .
```

### 9.3 Run image cho Gradio

```powershell
docker run --rm -p 7860:7860 -v "%cd%\data:/app/data" fhs-books
```

### 9.4 Docker cho MCP

**Chưa tìm thấy** Dockerfile riêng hoặc docker-compose để chạy MCP trong container. 

MCP hiện được khởi động bằng `scripts/run_mcp_server.py` để phục vụ Claude Desktop qua stdio.

## 10. Database / dữ liệu

### 10.1 Nhận định

Không thấy RDBMS như PostgreSQL/MySQL/SQLite migration layer riêng. Dữ liệu chính của hệ thống là:

- CSV metadata
- ChromaDB persisted index
- BM25 pickle

### 10.2 Dữ liệu chính

| Artifact | Vai trò | Đường dẫn |
|---|---|---|
| CSV gốc | Dữ liệu nguồn sách | `data/raw/books.csv` |
| CSV đã xử lý | Metadata chính | `data/processed/books_processed.csv` |
| Chroma DB | Semantic index | `data/artifacts/chroma_db_new2/` |
| BM25 pickle | Lexical index | `data/artifacts/bm25.pkl` |

### 10.3 Các bảng / cột chính

Từ code filter và format, các cột được dùng nhiều nhất là:

- `product_code`
- `title`
- `author`
- `category_norm`
- `category`
- `description`
- `embedding_text`
- `rating`
- `price`
- `price_bucket`
- `language_norm`
- `language`
- `supplier`
- `translator`
- `publisher`
- `publish_year`
- `num_pages`
- `book_format`
- `doc_id`
- `thumbnail`
- `bm25_text`
- `is_vietnamese`
- `has_translator`
- `rating_bucket`
- `pages_bucket`
- `age`

### 10.4 Database diagram

```mermaid
erDiagram
    BOOKS_PROCESSED_CSV {
        string product_code
        string title
        string author
        string category_norm
        string description
        string embedding_text
        number rating
        number price
        string price_bucket
        string language_norm
        string supplier
        string translator
        string publisher
        number publish_year
        number num_pages
        string book_format
        string doc_id
        string thumbnail
        string bm25_text
    }

    CHROMA_INDEX {
        string collection_name
        string persist_directory
        string embedding_model
    }

    BM25_INDEX {
        string bm25_file
        string doc_ids
    }

    BOOKS_PROCESSED_CSV ||--|| CHROMA_INDEX : "semantic search uses"
    BOOKS_PROCESSED_CSV ||--|| BM25_INDEX : "bm25 uses"
```

### 10.5 Chưa tìm thấy

| Mục | Trạng thái |
|---|---|
| ORM models | Chưa tìm thấy trong source code |
| SQL migration | Chưa tìm thấy trong source code |
| Table schema RDBMS | Chưa tìm thấy trong source code |

## 11. API / tools

### 11.1 HTTP API

**Chưa tìm thấy trong source code** các router FastAPI, Flask, Express hoặc Spring Controllers.

### 11.2 MCP tools

`app/mcp_server/server.py` hiện expose các tool sau:

| Tool | Method / kiểu | Chức năng |
|---|---|---|
| `health_check` | MCP tool | Kiểm tra artifact tồn tại |
| `list_filter_options` | MCP tool | Trả về giá trị filter hợp lệ |
| `semantic_search` | MCP tool | Search theo nghĩa + rerank bằng BGE |
| `filter_books` | MCP tool | Lọc theo product codes + metadata |
| `get_book_detail` | MCP tool | Lấy chi tiết 1 sách |

### 11.3 Luồng MCP semantic search

1. Người dùng gọi `semantic_search(query, top_k, candidate_pool_size, batch_size)`.
2. MCP gọi Chroma semantic search để lấy candidate.
3. Candidate được rerank bằng BGE reranker.
4. Trả về JSON có `retrieval_score`, `rerank_score`, và metadata.
5. Nếu cần, Claude gọi tiếp `filter_books()`.

## 12. Frontend

### 12.1 Có frontend không?

Có, nhưng không phải React/Vue/Angular. Frontend hiện tại là **Gradio Blocks UI** trong `app/ui/gradio_app.py`.

**Chưa tìm thấy** SPA frontend tách riêng.

### 12.2 Cấu trúc UI

- Ô nhập truy vấn
- Gradio `Examples`
- Accordion bộ lọc
- Nút tìm kiếm
- Gallery hiển thị kết quả

### 12.3 Routing

**Chưa tìm thấy** routing kiểu SPA. Gradio render một trang đơn.

### 12.4 State management

Không có store riêng như Redux/Pinia. State chủ yếu là giá trị input form và biến runtime trong Python process.

### 12.5 Components

- `Textbox` cho truy vấn
- `Dropdown` cho thể loại/ngôn ngữ/định dạng/nhóm giá
- `Slider` cho rating
- `Number` cho giá/năm/số trang/candidate pool
- `Gallery` cho kết quả

## 13. Business Flow

### 13.1 Luồng tìm sách

```mermaid
sequenceDiagram
    actor User
    participant UI as Gradio UI
    participant Cache as resource_cache
    participant Chroma as ChromaDB
    participant Rerank as BGE Reranker
    participant Filter as Metadata Filter

    User->>UI: Nhập query + filter
    UI->>Cache: ensure_retrieval_ready()
    Cache->>Chroma: get_chroma_db()
    UI->>Chroma: semantic retrieval
    Chroma-->>UI: Top K candidates
    UI->>Rerank: score_pairs(query, documents)
    Rerank-->>UI: rerank_score
    UI->>Filter: build_search_filters + apply filter
    Filter-->>UI: final top_k
    UI-->>User: Gallery kết quả
```

### 13.2 Business rules

- Candidate pool mặc định là 50.
- Kết quả cuối mặc định là Top 10.
- BGE reranker dùng `AutoModelForSequenceClassification`.
- Metadata text match là **không phân biệt hoa/thường** đối với các trường text filter.
- `All` hoặc `0` dùng để tắt filter tương ứng.
- Reranker và embedding model được cache trong process.

### 13.3 User flow

1. Người dùng nhập mô tả sách.
2. Chọn filter nếu cần.
3. Bấm tìm kiếm.
4. Hệ thống retrieve từ ChromaDB.
5. Hệ thống rerank bằng BGE.
6. Hiển thị top kết quả.

### 13.4 Admin / developer flow

1. Chuẩn bị `data/processed/books_processed.csv`.
2. Build ChromaDB và BM25 artifact.
3. Chạy warmup nếu muốn giảm độ trễ lần đầu.
4. Chạy Gradio hoặc MCP.

## 14. Phân tích cấu hình

### 14.1 Config files tìm thấy

| File | Vai trò |
|---|---|
| `requirements.txt` | Danh sách Python dependencies |
| `Dockerfile` | Build image Gradio |
| `claude_desktop_config.example.json` | Mẫu cấu hình MCP cho Claude Desktop |
| `claude_desktop_config.json` | Cấu hình MCP hiện có |
| `.env` | Chứa khóa API môi trường |
| `docs/DEPLOY.md` | Hướng dẫn deploy |

### 14.2 Environment variables

| Biến | Ý nghĩa | Bắt buộc |
|---|---|---|
| `EMBEDDING_MODEL_PATH` | Đường dẫn local model embedding | Không |
| `USE_LOCAL_EMBEDDING_MODEL` | Dùng model local trong `data/artifacts/models/` | Không |
| `EMBEDDING_DEVICE` | `cpu` hoặc `cuda` cho embedding | Không |
| `CHROMA_COLLECTION` | Ép tên collection Chroma | Không |
| `RERANKER_MODEL_PATH` | Đường dẫn local reranker | Không |
| `RERANKER_MODEL_ID` | Ép model reranker | Không |
| `PYTHONPATH` | Trỏ về root repo cho MCP | Có cho Claude Desktop |
| `GOOGLE_API_KEY` | Chạy judge/evaluation bằng Gemini | Chỉ khi dùng evaluation |
| `GEMINI_API_KEY` | Fallback cho judge/evaluation | Chỉ khi dùng evaluation |
| `HUGGINGFACEHUB_API_TOKEN` | Token Hugging Face | Chưa thấy code dùng trực tiếp ngoài `.env` |
| `OPENAI_API_KEY` | Có trong `.env` | Chưa tìm thấy trong source code hiện tại |
| `DEEPSEEK_API_KEY` | Có trong `.env` | Chưa tìm thấy trong source code hiện tại |

### 14.3 Secrets

File `.env` hiện có các khóa API. Tài liệu này không chép lại giá trị bí mật.

## 15. Troubleshooting

### 15.1 `ModuleNotFoundError: No module named 'app'`

Nguyên nhân: chạy MCP không đặt `PYTHONPATH` về root repo.

Cách sửa:

```json
{
  "args": ["E:\\NLP_Project_FHS\\fhs_book_recommender\\scripts\\run_mcp_server.py"],
  "cwd": "E:\\NLP_Project_FHS\\fhs_book_recommender",
  "env": { "PYTHONPATH": "E:\\NLP_Project_FHS\\fhs_book_recommender" }
}
```

### 15.2 Lần tìm kiếm đầu tiên chậm

Nguyên nhân:

- Tải embedding model
- Tải BGE reranker model
- Mở ChromaDB

Giải pháp:

- Chờ log warmup hoàn tất
- Chạy `scripts/smoke_test.py`
- Giữ process sống để cache model được tái sử dụng

### 15.3 Kết quả trống hoặc quá ít

Kiểm tra:

- `data/processed/books_processed.csv` có tồn tại không
- `data/artifacts/chroma_db_new2/` có tồn tại không
- Collection Chroma có đúng không (`langchain` là default auto-detect)
- Filter metadata có đang quá chặt không

### 15.4 Docker chạy nhưng search chậm

- Đây là hành vi bình thường ở lần đầu do model load.
- Model được cache trong process, không load lại mỗi lần search.

## 16. FAQ

**Q: Project này có backend API riêng không?**  
A: Chưa tìm thấy trong source code. Hiện có Gradio UI và MCP server.

**Q: Có database SQL không?**  
A: Chưa tìm thấy. Dữ liệu chính nằm ở CSV, ChromaDB và BM25 pickle.

**Q: BGE reranker dùng model nào?**  
A: `BAAI/bge-reranker-v2-m3`.

**Q: Reranker có cache không?**  
A: Có. `get_default_reranker()` giữ singleton trong process.

**Q: Có hỗ trợ GPU không?**  
A: Có. Reranker tự chọn `cuda` nếu có, fallback `cpu`.

**Q: Có docker-compose không?**  
A: Chưa tìm thấy trong source code.

**Q: Có package.json hay frontend web riêng không?**  
A: Chưa tìm thấy trong source code.

## 17. Checklist nhanh cho người mới

- [ ] Cài Python 3.11+ và tạo virtualenv
- [ ] `pip install -r requirements.txt`
- [ ] Kiểm tra `data/processed/books_processed.csv`
- [ ] Kiểm tra `data/artifacts/chroma_db_new2/`
- [ ] Chạy `scripts/run_ui.py` để mở Gradio
- [ ] Chạy `scripts/run_mcp_server.py` để dùng với Claude Desktop
- [ ] Nếu cần, chạy `scripts/smoke_test.py`
- [ ] Nếu dùng Claude Desktop, copy `claude_desktop_config.example.json` sang `%APPDATA%\Claude\claude_desktop_config.json`

## 18. Ghi chú cuối

Tài liệu này chỉ dựa trên source code và file cấu hình hiện có. Những phần không tìm thấy trong repository được ghi rõ là **Chưa tìm thấy trong source code**.
