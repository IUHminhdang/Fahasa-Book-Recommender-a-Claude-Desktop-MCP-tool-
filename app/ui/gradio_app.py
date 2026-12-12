from __future__ import annotations

from pathlib import Path
from typing import Any

import gradio as gr
from gradio import themes

from app.filters.filter_options import get_filter_options
from app.filters.search_filters import build_search_filters
from app.mcp_server.config import DEFAULT_CANDIDATE_POOL_SIZE, DEFAULT_RERANK_BATCH_SIZE
from app.ranking.bge_reranker import get_default_reranker
from app.ranking.semantic_then_bge import chroma_then_bge_rerank
from app.retrieval.resource_cache import HF_MODEL_ID, ensure_retrieval_ready, resolve_embedding_model
from app.utils.book_cover import resolve_book_cover

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
COVER_FALLBACK = DATA_DIR / "CoverNotAvailable.jpg"

DEFAULT_MODEL = resolve_embedding_model(HF_MODEL_ID)
DEFAULT_CHROMA_DIR = DATA_DIR / "artifacts" / "chroma_db_new2"
DEFAULT_PROCESSED_CSV = DATA_DIR / "processed" / "books_processed.csv"
DEBUG = False

FILTER_OPTS = get_filter_options(DEFAULT_PROCESSED_CSV)


def _truncate(text: Any, limit: int = 120) -> str:
    if not isinstance(text, str):
        return ""
    words = text.split()
    if len(words) <= limit:
        return text
    return " ".join(words[:limit]) + "..."


def _format_card(meta: dict[str, Any], retrieval_score: float | None = None, rerank_score: float | None = None) -> str:
    title = meta.get("title") or ""
    author = meta.get("author") or ""
    category = meta.get("category_norm") or meta.get("category") or ""
    rating = meta.get("rating") or ""
    price = meta.get("price") or ""
    publisher = meta.get("publisher") or ""
    publish_year = meta.get("publish_year") or ""
    book_format = meta.get("book_format") or ""
    translator = meta.get("translator") or ""
    description = meta.get("description") or meta.get("embedding_text") or ""
    snippet = _truncate(description, limit=40)

    lines = [f"📖 {title}" if title else "📖 Không có tiêu đề"]
    if author:
        lines.append(f"✍️ Tác giả: {author}")
    if category:
        lines.append(f"🏷️ Thể loại: {category}")
    if rating:
        lines.append(f"⭐ Đánh giá: {rating}")
    if price:
        lines.append(f"💰 Giá: {price}")
    if publisher:
        lines.append(f"🏢 NXB: {publisher}")
    if publish_year:
        lines.append(f"📅 Năm XB: {publish_year}")
    if book_format:
        lines.append(f"📚 Định dạng: {book_format}")
    if translator:
        lines.append(f"🌍 Dịch giả: {translator}")
    if snippet:
        lines.append("📝 Mô tả:")
        lines.append(snippet)
    if DEBUG and retrieval_score is not None:
        lines.append(f"Retrieval score: {float(retrieval_score):.4f}")
    if DEBUG and rerank_score is not None:
        lines.append(f"Rerank score: {float(rerank_score):.4f}")
    return "\n".join(lines)


def search_books(
    query: str,
    category: str,
    rating_min: float,
    price_bucket: str,
    price_min: float,
    price_max: float,
    author: str,
    supplier: str,
    translator: str,
    publisher: str,
    language: str,
    book_format: str,
    publish_year_min: float,
    publish_year_max: float,
    pages_min: float,
    pages_max: float,
    candidate_pool_size: int,
    final_k: int,
) -> list[tuple[str, str]]:
    if not isinstance(query, str) or not query.strip():
        return []

    ensure_retrieval_ready(DEFAULT_CHROMA_DIR, DEFAULT_MODEL, log=True)

    filters = build_search_filters(
        category=category,
        rating_min=rating_min,
        price_bucket=price_bucket,
        price_min=price_min,
        price_max=price_max,
        author=author,
        supplier=supplier,
        translator=translator,
        publisher=publisher,
        language=language,
        book_format=book_format,
        publish_year_min=publish_year_min,
        publish_year_max=publish_year_max,
        pages_min=pages_min,
        pages_max=pages_max,
    )

    candidate_k = max(int(candidate_pool_size), int(final_k))
    hits = chroma_then_bge_rerank(
        query=query,
        chroma_dir=DEFAULT_CHROMA_DIR,
        model_name=DEFAULT_MODEL,
        processed_csv=DEFAULT_PROCESSED_CSV,
        candidate_k=candidate_k,
        final_k=max(1, int(final_k)),
        filters=filters,
        id_field="product_code",
        batch_size=DEFAULT_RERANK_BATCH_SIZE,
    )

    output: list[tuple[str, str]] = []
    for item in hits:
        meta = item["metadata"]
        thumb = resolve_book_cover(meta, COVER_FALLBACK)
        caption = _format_card(
            meta,
            retrieval_score=item.get("retrieval_score"),
            rerank_score=item.get("rerank_score", item.get("score")),
        )
        output.append((thumb, caption))
    return output


def build_app() -> gr.Blocks:
    text_filter_hint = "Không phân biệt chữ hoa/thường"

    with gr.Blocks() as demo:
        gr.Markdown(
            "# 📚 HỆ THỐNG GỢI Ý SÁCH THÔNG MINH\n\n"
            "Tìm kiếm sách bằng Semantic Search kết hợp BGE Reranker.\n\n"
            "💡 Ví dụ:\n\n"
            "- sách tâm lý học kinh điển\n"
            "- sách về chiến tranh thế giới\n"
            "- sách machine learning cho người mới\n"
            "- tiểu thuyết trinh thám hay"
        )

        query_input = gr.Textbox(
            label="Truy vấn",
            placeholder="Ví dụ: sách về chiến tranh thế giới...",
        )

        gr.Examples(
            examples=[
                ["sách tâm lý học kinh điển"],
                ["sách machine learning cho người mới"],
                ["tiểu thuyết trinh thám"],
                ["sách chiến tranh thế giới thứ hai"],
                ["sách khoa học dữ liệu"],
                ["sách kinh doanh nổi tiếng"],
            ],
            inputs=query_input,
            label="Ví dụ truy vấn",
        )

        with gr.Accordion("🔎 Bộ lọc tìm kiếm", open=True):
            gr.Markdown("## 📖 Thông tin sách")
            with gr.Row():
                category_input = gr.Dropdown(
                    FILTER_OPTS["categories"], value="All", label="Thể loại"
                )
                language_input = gr.Dropdown(
                    FILTER_OPTS["languages"], value="All", label="Ngôn ngữ"
                )
                book_format_input = gr.Dropdown(
                    FILTER_OPTS["book_formats"], value="All", label="Định dạng"
                )
                price_bucket_input = gr.Dropdown(
                    FILTER_OPTS["price_buckets"], value="All", label="Nhóm giá"
                )

            gr.Markdown("## ⭐ Đánh giá & Giá bán")
            with gr.Row():
                rating_input = gr.Slider(0, 5, value=0, step=0.5, label="Rating tối thiểu (0 = tắt)")
                price_min_input = gr.Number(value=0, label="Giá từ (VND, 0 = tắt)")
                price_max_input = gr.Number(value=0, label="Giá đến (VND, 0 = tắt)")

            gr.Markdown("## 🏢 Thông tin xuất bản")
            with gr.Row():
                author_input = gr.Textbox(
                    label=f"Tác giả ({text_filter_hint})",
                    placeholder="Ví dụ: victor hugo",
                )
                publisher_input = gr.Textbox(
                    label=f"Nhà xuất bản ({text_filter_hint})",
                    placeholder="Ví dụ: kim đồng",
                )
                supplier_input = gr.Textbox(
                    label=f"Nhà cung cấp ({text_filter_hint})",
                    placeholder="Ví dụ: fahasa",
                )

            gr.Markdown("## 📅 Năm xuất bản & Số trang")
            with gr.Row():
                translator_input = gr.Textbox(
                    label=f"Dịch giả ({text_filter_hint})",
                    placeholder="Ví dụ: nguyễn du",
                )
                publish_year_min_input = gr.Number(
                    value=0, precision=0, label="Năm XB từ (0 = tắt)"
                )
                publish_year_max_input = gr.Number(
                    value=0, precision=0, label="Năm XB đến (0 = tắt)"
                )

            with gr.Row():
                pages_min_input = gr.Number(value=0, precision=0, label="Số trang từ (0 = tắt)")
                pages_max_input = gr.Number(value=0, precision=0, label="Số trang đến (0 = tắt)")

            with gr.Accordion("⚙️ Cài đặt nâng cao", open=False):
                gr.Markdown("### ⚙️ Cài đặt nâng cao")
                with gr.Row():
                    candidate_pool_input = gr.Number(
                        value=DEFAULT_CANDIDATE_POOL_SIZE,
                        precision=0,
                        label="Candidate Pool Size",
                    )
                    final_k_input = gr.Number(value=10, label="Số kết quả", precision=0)

        submit = gr.Button("🔍 Tìm sách", variant="primary")

        gr.Markdown("⏳ Lần tìm kiếm đầu tiên có thể mất 1–2 phút do hệ thống cần tải mô hình AI.")

        gr.Markdown("## 📚 Kết quả gợi ý")
        output = gr.Gallery(label="Kết quả gợi ý", columns=5, rows=2, height=650)

        submit.click(
            fn=search_books,
            inputs=[
                query_input,
                category_input,
                rating_input,
                price_bucket_input,
                price_min_input,
                price_max_input,
                author_input,
                supplier_input,
                translator_input,
                publisher_input,
                language_input,
                book_format_input,
                publish_year_min_input,
                publish_year_max_input,
                pages_min_input,
                pages_max_input,
                candidate_pool_input,
                final_k_input,
            ],
            outputs=output,
        )

    return demo


def launch() -> None:
    get_default_reranker()
    demo = build_app()
    print("Gradio UI: http://127.0.0.1:7860")
    print("Lần tìm kiếm đầu tiên có thể mất 1–2 phút do hệ thống cần tải mô hình AI.")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=themes.Soft(),
    )


if __name__ == "__main__":
    launch()
