# FHS Book Recommender — MCP Server

MCP server exposing the same hybrid retrieval pipeline as the Gradio UI (Chroma → BM25 rerank).

## Tools (2 bước)

| Tool | Description |
|------|-------------|
| `semantic_search` | **Bước 1** — chỉ ngữ nghĩa (query + top_k), không filter metadata |
| `filter_books` | **Bước 2** — lọc theo `product_codes` + author, giá, năm, trang... |
| `health_check` | Kiểm tra artifacts |
| `list_filter_options` | Giá trị hợp lệ cho filter |
| `get_book_detail` | Chi tiết 1 sách theo `product_code` |

### Ví dụ Claude

1. User: "Tìm sách chiến tranh của Victor Hugo"
2. `semantic_search("sach ve chien tranh", top_k=15)`
3. `filter_books(product_codes=[...], author="hugo")`

### `search_books` filters

| Parameter | Description |
|-----------|-------------|
| `category`, `language`, `book_format`, `price_bucket` | Exact match (`All` = off) |
| `rating_min`, `price_min`, `price_max` | Minimum / range (`0` = off) |
| `author`, `supplier`, `translator`, `publisher` | Substring match (case-insensitive) |
| `publish_year_min`, `publish_year_max` | Year range (`0` = off) |
| `pages_min`, `pages_max` | Page count range (`0` = off) |

Cover images use CSV column `thumbnail` (CDN URL). Missing covers use `data/CoverNotAvailable.jpg`. Product page URL is in `doc_id` / `product_url` in results.

## Run locally (stdio — for Claude Desktop)

```powershell
cd E:\NLP_Project_FHS\fhs_book_recommender
.\.venv\Scripts\python.exe scripts\run_mcp_server.py
```

## Claude Desktop setup

1. Open `%APPDATA%\Claude\claude_desktop_config.json` (create if missing).
2. Copy the block from `claude_desktop_config.example.json` at the repo root.
3. **Important:** use `scripts/run_mcp_server.py` in `args` (not `-m app.mcp_server`) so imports work even if `cwd` is wrong.
4. Set `cwd` and `PYTHONPATH` to `fhs_book_recommender` (see example file).
5. Restart Claude Desktop completely (quit from tray).
6. In a new chat, confirm the hammer icon shows **fhs-books** tools.

### `ModuleNotFoundError: No module named 'app'`

Claude started Python without the project on `PYTHONPATH`. Fix:

```json
"args": ["E:\\NLP_Project_FHS\\fhs_book_recommender\\scripts\\run_mcp_server.py"],
"cwd": "E:\\NLP_Project_FHS\\fhs_book_recommender",
"env": { "PYTHONPATH": "E:\\NLP_Project_FHS\\fhs_book_recommender" }
```

Adjust drive letters if your project lives elsewhere.

## Example prompts (in Claude)

- "Tìm 5 cuốn truyện tranh phiêu lưu cho thiếu nhi, rating từ 4 trở lên."
- "Gợi ý sách kinh tế giá dưới 200k" (set `price_bucket` via `list_filter_options` first).
- "Chi tiết sách mã 8935244827873" → `get_book_detail`.

## Requirements

- `data/artifacts/chroma_db_new2`
- `data/processed/books_processed.csv`
- Package: `mcp` (see `requirements.txt`)

First `search_books` call downloads the embedding model (~500MB); later calls are faster.
