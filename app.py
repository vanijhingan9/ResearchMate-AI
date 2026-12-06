import os
from typing import List, Dict, Any

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

st.set_page_config(
    page_title="ResearchMate AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 180
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

st.markdown("""
<style>
    .main { background: #f7f8fc; }
    .block-container { padding-top: 2rem; max-width: 1200px; }
    .hero {
        padding: 1.5rem 1.7rem; border-radius: 18px;
        background: linear-gradient(120deg, #172554, #4338ca);
        color: white; margin-bottom: 1.2rem;
    }
    .hero h1 { color: white; margin-bottom: .25rem; }
    .hero p { color: #e0e7ff; margin-bottom: 0; }
    .source-card {
        border: 1px solid #e5e7eb; border-radius: 12px;
        padding: 12px 14px; margin: 8px 0; background: white;
    }
    .small-muted { color: #64748b; font-size: .88rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the local embedding model...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


def extract_pdf_pages(uploaded_file) -> List[Dict[str, Any]]:
    """Extract text page-by-page so source page numbers can be shown."""
    reader = PdfReader(uploaded_file)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({
                "text": text,
                "page": page_number,
                "source": uploaded_file.name,
            })
    return pages


def split_into_chunks(page_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Split each page into overlapping word-based chunks."""
    chunks = []
    for record in page_records:
        words = record["text"].split()
        start = 0
        while start < len(words):
            end = min(start + CHUNK_SIZE // 6, len(words))
            chunk_text = " ".join(words[start:end]).strip()
            if len(chunk_text) >= 40:
                chunks.append({
                    "text": chunk_text,
                    "source": record["source"],
                    "page": record["page"],
                })
            if end == len(words):
                break
            start = max(end - CHUNK_OVERLAP // 6, start + 1)
    return chunks


def build_index(chunks: List[Dict[str, Any]], model):
    texts = [item["text"] for item in chunks]
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def retrieve(question: str, chunks, vectors, model, top_k: int = 5):
    query_vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    scores = vectors @ query_vector
    best_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in best_indices:
        results.append({
            **chunks[int(idx)],
            "score": float(scores[int(idx)]),
        })
    return results


def generate_answer(question: str, retrieved_chunks, api_key: str, model_name: str):
    client = genai.Client(api_key=api_key)

    context_parts = []
    for i, item in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[Source {i}: {item['source']}, page {item['page']}]\n{item['text']}"
        )
    context = "\n\n".join(context_parts)

    prompt = f"""
You are ResearchMate AI, an assistant that answers questions about uploaded
research papers.

STRICT RULES:
1. Answer using only the research-paper context provided below.
2. Do not invent facts, results, authors, statistics, or citations.
3. If the context does not contain enough information, clearly say:
   "I couldn't find enough information in the uploaded papers to answer that."
4. Distinguish clearly between what the papers state and any cautious inference.
5. Keep the answer clear, structured, and useful to a researcher.
6. Cite supporting sources inline using [Source 1], [Source 2], etc.

RETRIEVED RESEARCH PAPER CONTEXT:
{context}

USER QUESTION:
{question}

Write the answer with relevant source citations.
"""
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )
    return response.text or "The model did not return a text response."


def clear_research_data():
    for key in ["chunks", "vectors", "document_names", "chat_history", "processed"]:
        st.session_state.pop(key, None)


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed" not in st.session_state:
    st.session_state.processed = False

with st.sidebar:
    st.title("📚 ResearchMate AI")
    st.caption("Your research paper companion")
    st.divider()
    api_key = st.text_input(
        "Gemini API key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Get an API key from Google AI Studio. Your key is not stored in the project.",
    )
    gemini_model = st.text_input("Gemini model", value=DEFAULT_GEMINI_MODEL)
    st.divider()
    st.markdown("**How it works**")
    st.markdown(
        "1. Upload PDFs\n"
        "2. Extract and split text\n"
        "3. Create local embeddings\n"
        "4. Retrieve relevant passages\n"
        "5. Generate a cited answer"
    )
    if st.button("🗑️ Clear uploaded papers", use_container_width=True):
        clear_research_data()
        st.rerun()

st.markdown("""
<div class="hero">
    <h1>ResearchMate AI</h1>
    <p>Ask questions across your research papers. Get context-grounded answers with source references.</p>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.1, 1])
with left:
    st.subheader("1. Upload research papers")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Text-based PDFs work best. Scanned PDFs may require OCR.",
    )
    process_clicked = st.button(
        "⚙️ Process research papers",
        type="primary",
        disabled=not uploaded_files,
        use_container_width=True,
    )

with right:
    st.subheader("2. Research library")
    if st.session_state.get("processed"):
        names = st.session_state.get("document_names", [])
        st.success(f"{len(names)} document(s) processed successfully")
        for name in names:
            st.write(f"📄 {name}")
        st.caption(f"{len(st.session_state.chunks)} text chunks indexed")
    else:
        st.info("Your uploaded papers will appear here after processing.")

if process_clicked:
    if not api_key:
        st.error("Please enter your Gemini API key in the sidebar before processing.")
    else:
        try:
            all_pages = []
            document_names = []
            progress = st.progress(0, text="Starting PDF processing...")
            for i, pdf in enumerate(uploaded_files):
                document_names.append(pdf.name)
                pdf.seek(0)
                pages = extract_pdf_pages(pdf)
                all_pages.extend(pages)
                progress.progress(
                    (i + 1) / (len(uploaded_files) + 1),
                    text=f"Extracted {pdf.name}",
                )

            chunks = split_into_chunks(all_pages)
            if not chunks:
                st.error(
                    "No selectable text was found. This may be a scanned PDF. "
                    "Try a text-based PDF or add OCR support."
                )
            else:
                embedding_model = load_embedding_model()
                vectors = build_index(chunks, embedding_model)
                st.session_state.chunks = chunks
                st.session_state.vectors = vectors
                st.session_state.document_names = document_names
                st.session_state.chat_history = []
                st.session_state.processed = True
                progress.progress(1.0, text="Research papers indexed!")
                st.success(
                    f"Done! Extracted {len(all_pages)} pages and created "
                    f"{len(chunks)} searchable chunks."
                )
        except Exception as exc:
            st.error(f"Could not process the PDFs: {exc}")

st.divider()
st.subheader("3. Ask your research question")

if not st.session_state.get("processed"):
    st.info("Upload and process at least one research paper to start asking questions.")
else:
    question = st.chat_input("Example: What methodology does this paper use?")
    for entry in st.session_state.chat_history:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])
            if entry.get("sources"):
                with st.expander("View retrieved sources"):
                    for source in entry["sources"]:
                        st.markdown(
                            f"<div class='source-card'><b>{source['source']}</b> "
                            f"— Page {source['page']}<br>"
                            f"<span class='small-muted'>Similarity: "
                            f"{source['score']:.3f}</span><br>{source['text'][:650]}...</div>",
                            unsafe_allow_html=True,
                        )

    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching your papers and generating an answer..."):
                    embedding_model = load_embedding_model()
                    sources = retrieve(
                        question,
                        st.session_state.chunks,
                        st.session_state.vectors,
                        embedding_model,
                        top_k=5,
                    )
                    answer = generate_answer(question, sources, api_key, gemini_model)
                st.markdown(answer)
                with st.expander("View retrieved sources"):
                    for i, source in enumerate(sources, start=1):
                        st.markdown(
                            f"<div class='source-card'><b>[Source {i}] "
                            f"{source['source']}</b> — Page {source['page']}<br>"
                            f"<span class='small-muted'>Similarity: "
                            f"{source['score']:.3f}</span><br>"
                            f"{source['text'][:650]}...</div>",
                            unsafe_allow_html=True,
                        )
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })
            except Exception as exc:
                st.error(f"Answer generation failed: {exc}")

st.divider()
st.caption(
    "ResearchMate AI is an academic assistance prototype. Always verify important "
    "claims against the original research paper. Retrieval and citations reduce, "
    "but do not completely eliminate, AI errors."
)
