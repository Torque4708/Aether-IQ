import streamlit as st

st.set_page_config(
    page_title="Aether AI — Multimodal Research Assistant",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

import os
import json
import hashlib
import shutil
import time
import tempfile
import multiprocessing
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

import pandas as pd
from PIL import Image
import chromadb
from chromadb.config import Settings
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings
from langchain_ollama.llms import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
from unstructured.partition.pdf import partition_pdf
from unstructured.partition.utils.constants import PartitionStrategy

from research_agents import (
    build_search_agent, build_reader_agent,
    writer_chain, critic_chain, chat_chain,
)
import markdown as md_lib
try:
    from weasyprint import HTML as WeasyprintHTML
    WEASYPRINT_AVAILABLE = True
except Exception:
    WEASYPRINT_AVAILABLE = False

from auth_utils import is_authenticated, get_current_user, is_admin, logout_user
from auth_ui import render_login_page, render_user_management, render_back_to_main_button

PDFS_DIRECTORY      = "data/pdfs/"
FIGURES_DIRECTORY   = "data/figures/"
TABLES_DIRECTORY    = "data/tables/"
SUMMARIES_DIRECTORY = "data/summaries/"
CHROMADB_PATH       = "data/chromadb/"
METADATA_PATH       = "data/metadata.json"

CHUNK_SIZE    = 800
CHUNK_OVERLAP = 150
MAX_WORKERS   = min(8, multiprocessing.cpu_count())

for _d in [PDFS_DIRECTORY, FIGURES_DIRECTORY, TABLES_DIRECTORY,
           SUMMARIES_DIRECTORY, CHROMADB_PATH]:
    Path(_d).mkdir(parents=True, exist_ok=True)


GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    color: #e2e8f0 !important;
}
.stApp {
    background: #0B0D17 !important;
    background-image:
        radial-gradient(ellipse 80% 50% at 20% -10%, rgba(0,212,255,0.12) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 110%, rgba(249,0,181,0.10) 0%, transparent 55%) !important;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem 4rem; max-width: 1300px; }

[data-testid="stSidebar"] {
    background: #0d0f1a !important;
    border-right: 1px solid rgba(0,212,255,0.12) !important;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

.stButton > button {
    background: linear-gradient(135deg, #00D4FF 0%, #F900B5 100%) !important;
    color: #ffffff !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.04em !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.6rem !important;
    cursor: pointer !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
    box-shadow: 0 4px 18px rgba(249,0,181,0.25) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 26px rgba(0,212,255,0.35) !important;
    opacity: 0.95 !important;
}
.stButton > button[kind="secondary"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(0,212,255,0.25) !important;
    box-shadow: none !important;
    color: #cbd5e1 !important;
}
.stButton > button[kind="secondary"]:hover {
    background: rgba(0,212,255,0.08) !important;
    border-color: rgba(0,212,255,0.5) !important;
    transform: none !important;
    box-shadow: none !important;
}

.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(0,212,255,0.25) !important;
    border-radius: 10px !important;
    color: #ffffff !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #00D4FF !important;
    box-shadow: 0 0 0 3px rgba(0,212,255,0.12) !important;
}
.stTextInput > label, .stTextArea > label,
.stSelectbox > label, .stFileUploader > label {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.68rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: #00D4FF !important;
}

.stSelectbox > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(0,212,255,0.25) !important;
    border-radius: 10px !important;
    color: #ffffff !important;
}

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.02) !important;
    border: 1px dashed rgba(0,212,255,0.3) !important;
    border-radius: 12px !important;
}

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}
[data-testid="stMetricLabel"] {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: #94a3b8 !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif !important;
    font-size: 1.7rem !important;
    font-weight: 700 !important;
    color: #ffffff !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid rgba(0,212,255,0.15) !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}

details {
    background: rgba(255,255,255,0.02) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 10px !important;
    margin-bottom: 0.5rem !important;
}
details summary {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.73rem !important;
    color: #94a3b8 !important;
    letter-spacing: 0.08em !important;
    padding: 0.7rem 1rem !important;
    cursor: pointer !important;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg, #00D4FF, #F900B5) !important;
}

.stSuccess { background: rgba(0,212,255,0.08) !important; border-color: rgba(0,212,255,0.3) !important; border-radius: 10px !important; }
.stWarning { background: rgba(249,180,0,0.08) !important; border-color: rgba(249,180,0,0.3) !important; border-radius: 10px !important; }
.stError   { background: rgba(249,0,90,0.08)  !important; border-color: rgba(249,0,90,0.3)  !important; border-radius: 10px !important; }
.stInfo    { background: rgba(0,212,255,0.05) !important; border-color: rgba(0,212,255,0.2) !important; border-radius: 10px !important; }

.stChatMessage {
    background: rgba(255,255,255,0.02) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 12px !important;
    margin-bottom: 0.6rem !important;
}
[data-testid="stChatInput"] > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(0,212,255,0.25) !important;
    border-radius: 12px !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid rgba(255,255,255,0.08) !important;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.73rem !important;
    letter-spacing: 0.1em !important;
    color: #64748b !important;
    background: transparent !important;
    border: none !important;
}
.stTabs [aria-selected="true"] {
    color: #00D4FF !important;
    border-bottom: 2px solid #00D4FF !important;
}

hr {
    border: none !important;
    height: 1px !important;
    background: linear-gradient(90deg, transparent, rgba(0,212,255,0.3), transparent) !important;
    margin: 1.8rem 0 !important;
}

.niq-page-header h2 {
    font-family: 'Syne', sans-serif;
    font-size: 1.55rem;
    font-weight: 800;
    color: #ffffff;
    margin: 0 0 0.2rem;
}
.niq-page-header p {
    font-size: 0.85rem;
    color: #64748b;
    margin: 0;
}
.niq-section-heading {
    font-family: 'Syne', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: #ffffff;
    margin: 1.6rem 0 0.8rem;
}
.niq-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.66rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
    padding-bottom: 0.5rem;
}
.niq-label-cyan  { color: #00D4FF; border-bottom: 1px solid rgba(0,212,255,0.2); }
.niq-label-pink  { color: #F900B5; border-bottom: 1px solid rgba(249,0,181,0.2); }
.niq-label-white { color: #94a3b8; border-bottom: 1px solid rgba(255,255,255,0.08); }
.niq-card {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 1.4rem 1.7rem;
    margin-bottom: 1rem;
}
.niq-card-cyan  { border-color: rgba(0,212,255,0.25);  background: rgba(0,212,255,0.03);  }
.niq-card-pink  { border-color: rgba(249,0,181,0.25);  background: rgba(249,0,181,0.03);  }

.niq-hero {
    text-align: center;
    padding: 3rem 0 2.5rem;
}
.niq-hero-eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 0.66rem;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #00D4FF;
    margin-bottom: 0.9rem;
}
.niq-hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.2rem, 5vw, 3.8rem);
    font-weight: 800;
    line-height: 1.05;
    letter-spacing: -0.03em;
    color: #ffffff;
    margin: 0 0 0.8rem;
}
.niq-hero h1 span { color: #F900B5; text-shadow: 0 0 14px rgba(249,0,181,0.4); }
.niq-hero p {
    font-size: 0.96rem;
    color: #64748b;
    max-width: 480px;
    margin: 0 auto;
    line-height: 1.65;
}

.niq-mode-card {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 1.6rem 1.8rem;
    margin-bottom: 0.8rem;
    transition: border-color 0.2s, background 0.2s;
}
.niq-mode-icon  { font-size: 1.9rem; margin-bottom: 0.6rem; }
.niq-mode-title { font-family: 'Syne', sans-serif; font-size: 1rem; font-weight: 700; color: #ffffff; margin-bottom: 0.35rem; }
.niq-mode-desc  { font-size: 0.8rem; color: #64748b; line-height: 1.55; }

.niq-step-card {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 11px;
    padding: 0.95rem 1.2rem;
    margin-bottom: 0.65rem;
    position: relative;
    overflow: hidden;
}
.niq-step-card::before {
    content: '';
    position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
    background: rgba(255,255,255,0.05);
}
.niq-step-card.active { border-color: rgba(0,212,255,0.45); background: rgba(0,212,255,0.04); }
.niq-step-card.active::before { background: #00D4FF; box-shadow: 0 0 8px #00D4FF; }
.niq-step-card.done   { border-color: rgba(249,0,181,0.35); background: rgba(249,0,181,0.03); }
.niq-step-card.done::before   { background: #F900B5; box-shadow: 0 0 8px #F900B5; }
.niq-step-num   { font-family: 'DM Mono',monospace; font-size: 0.6rem; color: #F900B5; letter-spacing: 0.15em; }
.niq-step-title { font-family: 'Syne',sans-serif; font-size: 0.88rem; font-weight: 700; color: #e2e8f0; margin-left: 0.55rem; }
.niq-step-desc  { font-size: 0.76rem; color: #64748b; margin-top: 0.2rem; }
.niq-status-waiting { color: #475569; font-size: 0.63rem; font-family: 'DM Mono',monospace; }
.niq-status-running { color: #00D4FF; font-size: 0.63rem; font-family: 'DM Mono',monospace; text-shadow: 0 0 5px rgba(0,212,255,0.5); }
.niq-status-done    { color: #F900B5; font-size: 0.63rem; font-family: 'DM Mono',monospace; }

.back-btn .stButton > button {
    background: transparent !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    color: #94a3b8 !important;
    font-size: 0.78rem !important;
    padding: 0.35rem 0.9rem !important;
    box-shadow: none !important;
    font-family: 'DM Mono', monospace !important;
    font-weight: 400 !important;
    letter-spacing: 0.05em !important;
}
.back-btn .stButton > button:hover {
    border-color: rgba(0,212,255,0.35) !important;
    color: #00D4FF !important;
    transform: none !important;
    box-shadow: none !important;
    background: transparent !important;
}

.niq-footer {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    color: #1e293b;
    text-align: center;
    margin-top: 3rem;
    letter-spacing: 0.08em;
}
</style>
"""

def inject_theme():
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

def page_header(icon: str, title: str, subtitle: str = ""):
    st.markdown(f"""
    <div class="niq-page-header">
        <h2>{icon} {title}</h2>
        {"<p>" + subtitle + "</p>" if subtitle else ""}
    </div>
    """, unsafe_allow_html=True)

def divider():
    st.markdown("<hr>", unsafe_allow_html=True)

def back_button(label: str = "← Back", key: str = "back") -> bool:
    st.markdown('<div class="back-btn">', unsafe_allow_html=True)
    clicked = st.button(label, key=key)
    st.markdown("</div>", unsafe_allow_html=True)
    return clicked

def step_card(num: str, title: str, state: str, desc: str = ""):
    status_map = {
        "waiting": ("WAITING",    "niq-status-waiting"),
        "running": ("● RUNNING",  "niq-status-running"),
        "done":    ("✓ DONE",     "niq-status-done"),
    }
    label, cls = status_map.get(state, ("", ""))
    card_cls = {"running": "active", "done": "done"}.get(state, "")
    st.markdown(f"""
    <div class="niq-step-card {card_cls}">
        <div style="display:flex;align-items:center;">
            <span class="niq-step-num">{num}</span>
            <span class="niq-step-title">{title}</span>
            <span style="margin-left:auto;" class="{cls}">{label}</span>
        </div>
        {"<div class='niq-step-desc'>" + desc + "</div>" if desc else ""}
    </div>
    """, unsafe_allow_html=True)

MULTIMODAL_RAG_TEMPLATE = """
You are an advanced multimodal AI assistant. Use the retrieved context to answer the question comprehensively.

Context includes:
- Text chunks with summaries
- Table data with summaries
- Image descriptions with visual content

Question: {question}

Retrieved Context:
{context}

Instructions:
- Synthesize information from ALL modalities (text, tables, images)
- Reference specific sources when making claims
- If images or tables are relevant, describe what they show
- Keep answer comprehensive but concise
- If you cannot answer based on the provided context, say so clearly

Answer:
"""

TEXT_SUMMARIZATION_TEMPLATE = """
Summarize the following text chunk in 2-3 concise sentences. Focus on key information, facts, and concepts that would be useful for question-answering:

Text: {text}

Summary:
"""

TABLE_SUMMARIZATION_TEMPLATE = """
Analyze and summarize this table data. Describe what the table shows, key patterns, and important values:

Table Data:
{table_data}

Table Summary:
"""

IMAGE_ANALYSIS_TEMPLATE = """
Analyze this image comprehensively. Describe:
1. Any text content (OCR)
2. Charts, graphs, or data visualizations
3. Key visual elements and their relationships
4. Important information for question-answering

Provide a detailed but concise description:
"""

GENERAL_CHAT_TEMPLATE = """
You are a helpful and knowledgeable AI assistant. Respond to the user's question or request in a clear, informative, and engaging way.

User: {question}
"""

@dataclass
class DocumentChunk:
    content: str
    chunk_type: str
    summary: str
    source_file: str
    chunk_id: int
    raw_data_path: Optional[str] = None
    position_metadata: Optional[Dict] = None
    table_data: Optional[pd.DataFrame] = None
    image_path: Optional[str] = None

class EnhancedMultimodalRAG:
    def __init__(self):
        self.embeddings = None
        self.llm = None
        self.chroma_client = None
        self.collection = None
        self.initialize_models()
        self.initialize_chromadb()

    def initialize_models(self):
        try:
            import ollama
            ollama.list()
            self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
            self.llm = OllamaLLM(model="llava:13b", temperature=0.1, num_ctx=4096)
        except Exception as e:
            st.error(f"Model initialization failed: {e}")
            st.error("Ensure Ollama is running and llava:13b + nomic-embed-text are pulled.")
            st.stop()

    def initialize_chromadb(self):
        try:
            self.chroma_client = chromadb.PersistentClient(
                path=CHROMADB_PATH,
                settings=Settings(anonymized_telemetry=False),
            )
            try:
                self.collection = self.chroma_client.get_collection("multimodal_rag")
            except Exception:
                self.collection = self.chroma_client.create_collection(
                    name="multimodal_rag",
                    metadata={"description": "Enhanced multimodal RAG collection"},
                )
        except Exception as e:
            st.error(f"ChromaDB init failed: {e}")
            st.stop()

    def extract_pdf_elements(self, file_path: str, filename: str):
        with st.spinner(f"Extracting elements from {filename}…"):
            pdf_name = os.path.splitext(filename)[0]
            figures_dir = os.path.join(FIGURES_DIRECTORY, pdf_name)
            tables_dir  = os.path.join(TABLES_DIRECTORY,  pdf_name)
            Path(figures_dir).mkdir(parents=True, exist_ok=True)
            Path(tables_dir).mkdir(parents=True, exist_ok=True)
            try:
                elements = partition_pdf(
                    file_path,
                    strategy=PartitionStrategy.HI_RES,
                    extract_image_block_types=["Image", "Table"],
                    extract_image_block_output_dir=figures_dir,
                    extract_image_block_to_payload=False,
                    infer_table_structure=True,
                )
                texts, tables, images = [], [], []
                for i, el in enumerate(elements):
                    try:
                        if hasattr(el, "category"):
                            if el.category == "Table":
                                td = {"content": getattr(el, "text", ""),
                                      "position": i, "source": filename}
                                if hasattr(el, "metadata") and el.metadata:
                                    md = el.metadata
                                    if hasattr(md, "__dict__"): md = md.__dict__
                                    elif not isinstance(md, dict): md = {}
                                    if "text_as_html" in md:
                                        try:
                                            df = pd.read_html(md["text_as_html"])[0]
                                            tp = os.path.join(tables_dir, f"table_{i}.csv")
                                            df.to_csv(tp, index=False)
                                            td["csv_path"] = tp
                                            td["dataframe"] = df
                                        except Exception as e:
                                            st.warning(f"Table HTML parse failed: {e}")
                                tables.append(td)
                            elif el.category not in ["Image", "Table"]:
                                if hasattr(el, "text") and el.text and el.text.strip():
                                    texts.append(el.text.strip())
                    except Exception as e:
                        st.warning(f"Element {i} skipped: {e}")
                if os.path.exists(figures_dir):
                    images = [os.path.join(figures_dir, f)
                              for f in os.listdir(figures_dir)
                              if f.lower().endswith((".png", ".jpg", ".jpeg"))]
                return texts, tables, images
            except Exception as e:
                st.error(f"PDF extraction failed for {filename}: {e}")
                return [], [], []

    def summarize_text_chunk(self, text: str) -> str:
        try:
            chain = ChatPromptTemplate.from_template(TEXT_SUMMARIZATION_TEMPLATE) | self.llm
            return chain.invoke({"text": text[:2000]}).strip()
        except Exception:
            return text[:200] + "…" if len(text) > 200 else text

    def summarize_table(self, td: Dict) -> str:
        try:
            ts = td["dataframe"].to_string(max_rows=10, max_cols=10) if "dataframe" in td else td.get("content","")[:1000]
            chain = ChatPromptTemplate.from_template(TABLE_SUMMARIZATION_TEMPLATE) | self.llm
            return chain.invoke({"table_data": ts}).strip()
        except Exception:
            return f"Table from {td.get('source','unknown')}"

    def analyze_image(self, path: str) -> str:
        try:
            return self.llm.invoke(IMAGE_ANALYSIS_TEMPLATE, images=[path]).strip()
        except Exception:
            return f"Image: {os.path.basename(path)}"

    def process_elements_parallel(self, texts, tables, images, filename) -> List[DocumentChunk]:
        chunks: List[DocumentChunk] = []
        total = len(texts) + len(tables) + len(images)
        with st.spinner(f"Processing {total} elements…"):
            if texts:
                splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
                all_text = []
                for t in texts:
                    all_text.extend(splitter.split_text(t) if len(t) > CHUNK_SIZE else [t])
                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                    futs = {ex.submit(self.summarize_text_chunk, c): (i, c) for i, c in enumerate(all_text)}
                    bar = st.progress(0)
                    for n, fut in enumerate(as_completed(futs), 1):
                        i, c = futs[fut]
                        try:
                            chunks.append(DocumentChunk(content=c, chunk_type="text",
                                summary=fut.result(), source_file=filename, chunk_id=len(chunks),
                                position_metadata={"text_index": i}))
                        except Exception as e:
                            st.warning(f"Text chunk {i} failed: {e}")
                        bar.progress(n / len(futs))
            if tables:
                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                    futs = {ex.submit(self.summarize_table, t): (i, t) for i, t in enumerate(tables)}
                    for fut in as_completed(futs):
                        i, t = futs[fut]
                        try:
                            chunks.append(DocumentChunk(content=t.get("content",""), chunk_type="table",
                                summary=fut.result(), source_file=filename, chunk_id=len(chunks),
                                raw_data_path=t.get("csv_path"), table_data=t.get("dataframe"),
                                position_metadata={"table_index": i}))
                        except Exception as e:
                            st.warning(f"Table {i} failed: {e}")
            if images:
                with ThreadPoolExecutor(max_workers=min(4, MAX_WORKERS)) as ex:
                    futs = {ex.submit(self.analyze_image, p): (i, p) for i, p in enumerate(images)}
                    for fut in as_completed(futs):
                        i, p = futs[fut]
                        try:
                            desc = fut.result()
                            chunks.append(DocumentChunk(content=desc, chunk_type="image",
                                summary=desc, source_file=filename, chunk_id=len(chunks),
                                image_path=p, position_metadata={"image_index": i}))
                        except Exception as e:
                            st.warning(f"Image {i} failed: {e}")
        return chunks

    def embed_and_store_chunks(self, chunks: List[DocumentChunk]) -> bool:
        if not chunks: return False
        try:
            with st.spinner(f"Generating embeddings for {len(chunks)} chunks…"):
                docs, metas, ids = [], [], []
                for c in chunks:
                    docs.append(c.summary)
                    m = {"source_file": c.source_file, "chunk_type": c.chunk_type,
                         "chunk_id": c.chunk_id, "content": c.content[:1000],
                         "processed_at": datetime.now().isoformat()}
                    if c.raw_data_path: m["raw_data_path"] = c.raw_data_path
                    if c.image_path:    m["image_path"]    = c.image_path
                    if c.position_metadata: m.update(c.position_metadata)
                    metas.append(m)
                    ids.append(f"{c.source_file}__{c.chunk_type}__{c.chunk_id}")
                self.collection.add(documents=docs, metadatas=metas, ids=ids)
                return True
        except Exception as e:
            st.error(f"Embedding/storage failed: {e}")
            return False

    def process_pdf(self, file_path: str, filename: str) -> bool:
        try:
            texts, tables, images = self.extract_pdf_elements(file_path, filename)
            if not any((texts, tables, images)):
                st.warning("No content extracted.")
                return False
            st.success(f"Extracted: {len(texts)} text · {len(tables)} tables · {len(images)} images")
            chunks = self.process_elements_parallel(texts, tables, images, filename)
            if not chunks:
                st.warning("No chunks created.")
                return False
            if self.embed_and_store_chunks(chunks):
                st.success(f"✓ {filename} — {len(chunks)} chunks indexed")
                return True
            return False
        except Exception as e:
            st.error(f"Processing failed for {filename}: {e}")
            return False

    def multi_vector_retrieve(self, query: str, k: int = 6) -> List[Dict]:
        try:
            res = self.collection.query(query_texts=[query], n_results=k,
                                         include=["documents", "metadatas", "distances"])
            if not res["documents"][0]: return []
            out = []
            for i in range(len(res["documents"][0])):
                m = res["metadatas"][0][i]
                chunk = {"summary": res["documents"][0][i], "content": m.get("content",""),
                         "chunk_type": m.get("chunk_type","text"),
                         "source_file": m.get("source_file",""),
                         "distance": res["distances"][0][i]}
                if m.get("chunk_type") == "table" and m.get("raw_data_path"):
                    try: chunk["table_data"] = pd.read_csv(m["raw_data_path"])
                    except Exception: pass
                if m.get("chunk_type") == "image" and m.get("image_path"):
                    chunk["image_path"] = m["image_path"]
                out.append(chunk)
            return out
        except Exception as e:
            st.error(f"Retrieval failed: {e}")
            return []

    def generate_multimodal_answer(self, query: str, chunks: List[Dict]) -> str:
        if not chunks: return "No relevant information found."
        try:
            parts, imgs = [], []
            for i, c in enumerate(chunks):
                parts += [f"\n--- Source {i+1}: {c.get('source_file','')} ({c.get('chunk_type','').upper()}) ---",
                          f"Summary: {c['summary']}"]
                ct = c.get("chunk_type","")
                if ct == "text":
                    parts.append(f"Full Text: {c['content']}")
                elif ct == "table" and "table_data" in c:
                    parts.append(f"Table:\n{c['table_data'].to_string(max_rows=20)}")
                elif ct == "image" and "image_path" in c:
                    parts.append(f"Image: {c['summary']}")
                    if os.path.exists(c["image_path"]): imgs.append(c["image_path"])
            ctx = "\n".join(parts)
            prompt = ChatPromptTemplate.from_template(MULTIMODAL_RAG_TEMPLATE)
            with st.spinner("Generating multimodal answer…"):
                if imgs:
                    return self.llm.invoke(prompt.format(question=query, context=ctx), images=imgs[:3])
                return (prompt | self.llm).invoke({"question": query, "context": ctx})
        except Exception as e:
            st.error(f"Answer generation failed: {e}")
            return "Sorry, an error occurred."

    def get_collection_stats(self) -> Dict:
        try:
            count = self.collection.count()
            if count > 0:
                sample = self.collection.query(query_texts=["sample"],
                                               n_results=min(100, count), include=["metadatas"])
                type_counts: Dict[str, int] = {}
                sources: set = set()
                for m in sample["metadatas"][0]:
                    ct = m.get("chunk_type","unknown")
                    type_counts[ct] = type_counts.get(ct, 0) + 1
                    sources.add(m.get("source_file","unknown"))
                return {"total_chunks": count, "type_distribution": type_counts,
                        "unique_documents": len(sources), "document_names": list(sources)}
            return {"total_chunks": 0, "type_distribution": {}, "unique_documents": 0, "document_names": []}
        except Exception as e:
            st.error(f"Stats error: {e}")
            return {"total_chunks": 0, "type_distribution": {}, "unique_documents": 0, "document_names": []}

    def clear_all_data(self) -> bool:
        try:
            self.chroma_client.delete_collection("multimodal_rag")
            self.collection = self.chroma_client.create_collection(
                name="multimodal_rag", metadata={"description": "Enhanced multimodal RAG collection"})
            for d in [PDFS_DIRECTORY, FIGURES_DIRECTORY, TABLES_DIRECTORY, SUMMARIES_DIRECTORY]:
                if os.path.exists(d):
                    shutil.rmtree(d)
                    Path(d).mkdir(parents=True, exist_ok=True)
            if os.path.exists(METADATA_PATH): os.remove(METADATA_PATH)
            return True
        except Exception as e:
            st.error(f"Clear failed: {e}")
            return False

    def general_multimodal_chat(self, query: str, image=None) -> str:
        try:
            prompt = ChatPromptTemplate.from_template(GENERAL_CHAT_TEMPLATE)
            with st.spinner("Generating response…"):
                if image:
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                        image.save(tmp.name)
                        tmp_path = tmp.name
                    try:
                        resp = self.llm.invoke(prompt.format(question=query), images=[tmp_path])
                    finally:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                    return resp
                return (prompt | self.llm).invoke({"question": query})
        except Exception as e:
            st.error(f"Chat error: {e}")
            return "Sorry, an error occurred."


def get_file_hash(content: bytes) -> str:
    return hashlib.md5(content).hexdigest()

def load_metadata() -> Dict:
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH) as f: return json.load(f)
        except Exception: pass
    return {}

def save_metadata(meta: Dict):
    with open(METADATA_PATH, "w") as f: json.dump(meta, f, indent=2)

def upload_pdf(file) -> Optional[str]:
    try:
        fp = os.path.join(PDFS_DIRECTORY, file.name)
        with open(fp, "wb") as f: f.write(file.getbuffer())
        return fp
    except Exception as e:
        st.error(f"Upload failed: {e}")
        return None


def render_sidebar():
    user = get_current_user()
    if not user: return
    with st.sidebar:
        st.markdown("""
        <div style="padding:1.2rem 0 0.5rem;">
            <div style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:800;color:#ffffff;">
                🌌 Aether AI
            </div>
            <div style="font-family:'DM Mono',monospace;font-size:0.62rem;
                        color:#00D4FF;letter-spacing:0.2em;margin-top:0.15rem;">
                MULTIMODAL RESEARCH PLATFORM
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
                    border-radius:10px;padding:0.85rem 1rem;margin-bottom:0.8rem;">
            <div style="font-family:'DM Mono',monospace;font-size:0.6rem;
                        color:#475569;letter-spacing:0.15em;margin-bottom:0.35rem;">SIGNED IN AS</div>
            <div style="font-weight:600;color:#ffffff;font-size:0.88rem;">{user['username']}</div>
            <div style="font-family:'DM Mono',monospace;font-size:0.62rem;
                        color:#F900B5;margin-top:0.12rem;">{user['role'].upper()}</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("🚪 Sign Out", use_container_width=True, key="sidebar_logout"):
            logout_user()
            st.rerun()
        if is_admin():
            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown("""
            <div style="font-family:'DM Mono',monospace;font-size:0.6rem;
                        color:#475569;letter-spacing:0.15em;margin-bottom:0.5rem;">ADMIN</div>
            """, unsafe_allow_html=True)
            if st.button("👥 User Management", use_container_width=True, key="sidebar_usermgmt"):
                st.session_state.current_mode = "user_management"
                st.rerun()


def render_mode_selector():
    st.markdown("""
    <div class="niq-hero">
        <div class="niq-hero-eyebrow">Multimodal Research Platform</div>
        <h1>Aether<span> AI</span></h1>
        <p>Index your documents, chat with your knowledge base,
        and run deep web research — all in one place.</p>
    </div>
    """, unsafe_allow_html=True)
    divider()

    modes = [
        ("📚", "create_index",  "Document Indexing",
         "Upload PDFs and build a searchable multimodal knowledge base from text, tables, and images."),
        ("💬", "chat_index",    "Chat with Index",
         "Ask questions about your indexed documents using multimodal RAG with LLaVA 13B."),
        ("🤖", "general_chat",  "General LLM Chat",
         "Free-form multimodal chat with LLaVA 13B — upload images or just ask anything."),
        ("🔬", "deep_research", "Deep Research",
         "4-agent web pipeline: Search → Scrape → Write → Critique, powered by Groq + Tavily."),
    ]

    c1, c2 = st.columns(2, gap="large")
    for idx, (icon, mode, title, desc) in enumerate(modes):
        col = c1 if idx % 2 == 0 else c2
        with col:
            st.markdown(f"""
            <div class="niq-mode-card">
                <div class="niq-mode-icon">{icon}</div>
                <div class="niq-mode-title">{title}</div>
                <div class="niq-mode-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button(f"Open {title}", key=f"mode_{mode}", use_container_width=True):
                st.session_state.current_mode = mode
                st.rerun()
    divider()


def render_create_index_mode(rag: EnhancedMultimodalRAG):
    page_header("📚", "Document Indexing", "Upload and process PDFs to build your knowledge base")
    divider()

    if back_button("← Back", "ci_back"):
        st.session_state.current_mode = "main"; st.rerun()

    stats = rag.get_collection_stats()
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Total Chunks",   stats["total_chunks"])
    with c2: st.metric("Documents",       stats["unique_documents"])
    with c3: st.metric("Text Chunks",     stats["type_distribution"].get("text", 0))
    with c4: st.metric("Images + Tables",
                        stats["type_distribution"].get("image", 0) +
                        stats["type_distribution"].get("table", 0))
    divider()

    col_up, col_mgmt = st.columns([2, 1], gap="large")

    with col_up:
        st.markdown('<div class="niq-label niq-label-cyan">Upload Document</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("PDF", type="pdf", label_visibility="collapsed")
        if uploaded:
            content = uploaded.getvalue()
            fhash   = get_file_hash(content)
            meta    = load_metadata()
            if any(v.get("file_hash") == fhash for v in meta.values()):
                st.warning("⚠ This file has already been processed.")
            else:
                st.markdown(f"""
                <div class="niq-card niq-card-cyan" style="margin-top:0.8rem;">
                    <div class="niq-label niq-label-cyan">Selected</div>
                    <span style="font-family:'DM Mono',monospace;font-size:0.82rem;color:#e2e8f0;">
                        {uploaded.name}</span>
                    <span style="font-size:0.75rem;color:#475569;margin-left:1rem;">
                        {len(content):,} bytes</span>
                </div>""", unsafe_allow_html=True)
                if st.button("⚡ Process Document", type="primary", use_container_width=True):
                    fp = upload_pdf(uploaded)
                    if fp and rag.process_pdf(fp, uploaded.name):
                        meta[uploaded.name] = {"file_hash": fhash,
                                               "processed_at": datetime.now().isoformat(),
                                               "file_size": len(content)}
                        save_metadata(meta)
                        st.rerun()

    with col_mgmt:
        st.markdown('<div class="niq-label niq-label-white">Index Management</div>', unsafe_allow_html=True)
        if stats["total_chunks"] > 0:
            if st.button("🗑 Clear All Data", use_container_width=True, key="clear_data"):
                if st.session_state.get("confirm_clear"):
                    if rag.clear_all_data():
                        st.session_state.confirm_clear = False; st.rerun()
                else:
                    st.session_state.confirm_clear = True
                    st.error("⚠ Click again to confirm")
        if st.button("📊 Analytics", use_container_width=True, key="analytics_toggle"):
            st.session_state.show_analytics = not st.session_state.get("show_analytics", False)

    if stats["unique_documents"] > 0:
        divider()
        st.markdown('<div class="niq-section-heading">Processed Documents</div>', unsafe_allow_html=True)
        meta = load_metadata()
        for doc in stats["document_names"]:
            info = meta.get(doc, {})
            with st.expander(f"📄 {doc}"):
                if info:
                    st.markdown(f"""
                    <div style="font-size:0.8rem;color:#64748b;font-family:'DM Mono',monospace;">
                        Processed: {info.get('processed_at','—')[:19]}<br>
                        Size: {info.get('file_size',0):,} bytes
                    </div>""", unsafe_allow_html=True)

    if st.session_state.get("show_analytics") and stats["total_chunks"] > 0:
        divider()
        st.markdown('<div class="niq-section-heading">Index Analytics</div>', unsafe_allow_html=True)
        tc   = stats["type_distribution"]
        cols = st.columns(len(tc))
        for col, (ctype, count) in zip(cols, tc.items()):
            with col:
                st.metric(ctype.title(), count, f"{count/stats['total_chunks']*100:.1f}%")


def render_chat_index_mode(rag: EnhancedMultimodalRAG):
    page_header("💬", "Chat with Index", "Ask questions about your processed documents")
    divider()

    col_b, col_s = st.columns([1, 5])
    with col_b:
        if back_button("← Back", "rag_back"):
            st.session_state.current_mode = "main"; st.rerun()
    with col_s:
        stats = rag.get_collection_stats()
        if stats["total_chunks"] > 0:
            st.markdown(f"""
            <div style="font-family:'DM Mono',monospace;font-size:0.72rem;color:#00D4FF;
                        background:rgba(0,212,255,0.06);border:1px solid rgba(0,212,255,0.2);
                        border-radius:8px;padding:0.45rem 1rem;display:inline-block;">
                ✓ {stats['total_chunks']} chunks · {stats['unique_documents']} documents ready
            </div>""", unsafe_allow_html=True)
        else:
            st.warning("No documents indexed yet — go to Document Indexing first.")
            return

    divider()

    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = []

    for msg in st.session_state.rag_messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                with st.expander("📖 View Sources"):
                    for i, src in enumerate(msg["sources"]):
                        st.markdown(f"""
                        <div style="font-family:'DM Mono',monospace;font-size:0.68rem;
                                    color:#00D4FF;letter-spacing:0.1em;margin-bottom:0.25rem;">
                            SOURCE {i+1} · {src['source_file']} · {src['chunk_type'].upper()}
                        </div>
                        <div style="font-size:0.76rem;color:#475569;margin-bottom:0.5rem;">
                            Relevance: {1 - src.get('distance',0):.3f}
                        </div>""", unsafe_allow_html=True)
                        if src["chunk_type"] == "text":
                            st.caption(f"Summary: {src['summary']}")
                            with st.expander("Full Text"):
                                st.markdown(src["content"])
                        elif src["chunk_type"] == "table":
                            st.caption(f"Table: {src['summary']}")
                            if "table_data" in src:
                                with st.expander("View Table"): st.dataframe(src["table_data"])
                        elif src["chunk_type"] == "image":
                            st.caption(f"Image: {src['summary']}")
                            if src.get("image_path") and os.path.exists(src["image_path"]):
                                with st.expander("View Image"):
                                    st.image(src["image_path"], caption=src["source_file"])
                        st.markdown("<hr>", unsafe_allow_html=True)

    if question := st.chat_input("Ask anything about your documents…"):
        st.session_state.rag_messages.append({"role": "user", "content": question})
        with st.chat_message("user"): st.write(question)
        with st.chat_message("assistant"):
            chunks = rag.multi_vector_retrieve(question, k=8)
            if chunks:
                answer = rag.generate_multimodal_answer(question, chunks)
                st.write(answer)
                st.session_state.rag_messages.append({"role":"assistant","content":answer,"sources":chunks})
                divider()
                c1, c2, c3, c4 = st.columns(4)
                with c1: st.metric("📄 Text",   sum(1 for c in chunks if c["chunk_type"]=="text"))
                with c2: st.metric("📊 Tables", sum(1 for c in chunks if c["chunk_type"]=="table"))
                with c3: st.metric("🖼 Images", sum(1 for c in chunks if c["chunk_type"]=="image"))
                with c4: st.metric("📚 Docs",   len({c["source_file"] for c in chunks}))
            else:
                answer = "No relevant information found. Try rephrasing your question."
                st.write(answer)
                st.session_state.rag_messages.append({"role":"assistant","content":answer})


def render_general_chat_mode(rag: EnhancedMultimodalRAG):
    page_header("🤖", "General Multimodal Chat", "Chat with LLaVA 13B — upload images or ask anything")
    divider()

    if back_button("← Back", "gc_back"):
        st.session_state.current_mode = "main"; st.rerun()

    if "general_messages" not in st.session_state:
        st.session_state.general_messages = []

    col_up, col_prev = st.columns([2, 1], gap="large")
    with col_up:
        uploaded_image = st.file_uploader("Upload an image (optional)", type=["png","jpg","jpeg"])
    with col_prev:
        if uploaded_image:
            st.image(uploaded_image, caption="Uploaded image", use_column_width=True)
        else:
            st.markdown("""
            <div class="niq-card" style="text-align:center;padding:1.5rem;">
                <div style="font-size:2rem;margin-bottom:0.4rem;">🖼</div>
                <div style="font-size:0.78rem;color:#475569;">
                    Upload an image for visual analysis</div>
            </div>""", unsafe_allow_html=True)

    divider()

    for msg in st.session_state.general_messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "user" and msg.get("had_image"):
                st.caption("🖼 Message included an image")

    if not st.session_state.general_messages:
        st.markdown('<div class="niq-section-heading">Try a sample prompt</div>', unsafe_allow_html=True)
        samples = ["Explain quantum computing in simple terms",
                   "Help me write a Python function to sort a list",
                   "What are the latest trends in AI?",
                   "Describe what you see in the uploaded image",
                   "Can you help me plan a workout routine?",
                   "Write a haiku about machine learning"]
        c1, c2 = st.columns(2)
        for i, s in enumerate(samples):
            with (c1 if i%2==0 else c2):
                if st.button(f"💬 {s}", key=f"sample_{i}", use_container_width=True):
                    st.session_state._pending_prompt = s
                    st.rerun()

    pending = st.session_state.pop("_pending_prompt", None)
    question = pending or st.chat_input("Ask anything or describe the uploaded image…")

    if question:
        img = Image.open(uploaded_image) if uploaded_image else None
        had = uploaded_image is not None
        st.session_state.general_messages.append({"role":"user","content":question,"had_image":had})
        with st.chat_message("user"):
            st.write(question)
            if had: st.caption("🖼 Including uploaded image")
        with st.chat_message("assistant"):
            answer = rag.general_multimodal_chat(question, img)
            st.write(answer)
            st.session_state.general_messages.append({"role":"assistant","content":answer})
        if pending:
            st.rerun()

    if st.session_state.general_messages:
        divider()
        if st.button("🗑 Clear Chat", key="gc_clear"):
            st.session_state.general_messages = []; st.rerun()


def render_deep_research_mode():
    page_header("🔬", "Deep Research",
                "4-agent web pipeline: Search → Scrape → Write → Critique")
    divider()

    if back_button("← Back", "dr_back"):
        st.session_state.current_mode = "main"; st.rerun()

    for k, v in [("dr_results",{}),("dr_running",False),
                 ("dr_done",False),("dr_chat_history",[])]:
        if k not in st.session_state:
            st.session_state[k] = v

    col_in, _, col_pipe = st.columns([5, 0.4, 4])

    with col_in:
        topic    = st.text_input("Research Topic",
                                 placeholder="e.g. Quantum computing breakthroughs in 2025",
                                 key="dr_topic")
        audience = st.selectbox("Target Audience",
                                ["General Public","Academic / Expert","5th Grader","Executive Summary"],
                                key="dr_audience")
        run_btn  = st.button("⚡ Run Research Pipeline", use_container_width=True, key="dr_run")
        st.markdown("""
        <div style="margin-top:0.5rem;font-size:0.73rem;color:#334155;">
            <span style="font-family:'DM Mono',monospace;letter-spacing:0.1em;">TRY → </span>
            LLM agents 2025 &nbsp;·&nbsp; CRISPR gene editing &nbsp;·&nbsp; Fusion energy
        </div>""", unsafe_allow_html=True)

    with col_pipe:
        st.markdown('<div class="niq-label niq-label-white">Pipeline Status</div>',
                    unsafe_allow_html=True)
        r = st.session_state.dr_results
        steps = ["search","reader","writer","critic"]

        def _s(step):
            if not r and not st.session_state.dr_running: return "waiting"
            if step in r: return "done"
            if st.session_state.dr_running:
                for k in steps:
                    if k not in r: return "running" if k == step else "waiting"
            return "waiting"

        step_card("01", "Search Agent",  _s("search"), "Gathers recent web information")
        step_card("02", "Reader Agent",  _s("reader"), "Scrapes & extracts deep content")
        step_card("03", "Writer Agent",  _s("writer"), "Drafts the full research report")
        step_card("04", "Critic Agent",  _s("critic"), "Reviews & scores the report")

    if run_btn:
        if not topic.strip():
            st.warning("Please enter a research topic first.")
        else:
            st.session_state.update(dr_results={}, dr_running=True,
                                    dr_done=False, dr_chat_history=[])
            st.rerun()

    if st.session_state.dr_running and not st.session_state.dr_done:
        res = st.session_state.dr_results
        tv  = st.session_state.get("dr_topic","")
        av  = st.session_state.get("dr_audience","General Public")

        if "search" not in res:
            with st.spinner("🔍 Search Agent is working…"):
                try:
                    out = build_search_agent().invoke(
                        {"input": f"Find recent, reliable and detailed information about: {tv}"})
                    res["search"] = out.get("output","No results found.")
                except Exception as e:
                    res["search"] = f"Search failed: {e}"
            st.session_state.dr_results = res; st.rerun()

        elif "reader" not in res:
            with st.spinner("📄 Reader Agent is scraping top resources…"):
                try:
                    out = build_reader_agent().invoke({"input": (
                        f"Based on these search results about '{tv}', pick the most "
                        f"relevant URL and scrape it.\n\nSearch Results:\n{res['search'][:800]}")})
                    res["reader"] = out.get("output","No content scraped.")
                except Exception as e:
                    res["reader"] = f"Scraping failed: {e}"
            st.session_state.dr_results = res; st.rerun()

        elif "writer" not in res:
            with st.spinner("✍ Writer is drafting the report…"):
                try:
                    combined = (f"SEARCH RESULTS:\n{res['search']}\n\n"
                                f"SCRAPED CONTENT:\n{res['reader']}")
                    res["writer"] = writer_chain.invoke(
                        {"topic": tv, "audience": av, "research": combined})
                except Exception as e:
                    res["writer"] = f"Report generation failed: {e}"
            st.session_state.dr_results = res; st.rerun()

        elif "critic" not in res:
            with st.spinner("🧐 Critic is reviewing the report…"):
                try:
                    res["critic"] = critic_chain.invoke({"report": res["writer"]})
                except Exception as e:
                    res["critic"] = f"Critique failed: {e}"
            st.session_state.dr_results = res; st.rerun()

        else:
            st.session_state.dr_running = False
            st.session_state.dr_done    = True
            st.rerun()

    r = st.session_state.dr_results
    if r:
        divider()
        if "search" in r:
            with st.expander("🔍 Search Results (raw)"): st.text(r["search"])
        if "reader" in r:
            with st.expander("📄 Scraped Content (raw)"): st.text(r["reader"])

        if "writer" in r:
            st.markdown("""
            <div class="niq-card niq-card-cyan">
                <div class="niq-label niq-label-cyan">📝 Final Research Report</div>
            </div>""", unsafe_allow_html=True)
            st.markdown(r["writer"])

            c1, c2 = st.columns(2)
            with c1:
                st.download_button("⬇ Download (.md)", data=r["writer"],
                                   file_name=f"report_{int(time.time())}.md",
                                   mime="text/markdown", use_container_width=True, key="dr_dl_md")
            with c2:
                if WEASYPRINT_AVAILABLE:
                    try:
                        html = md_lib.markdown(r["writer"], extensions=["extra","codehilite"])
                        styled = (
                            f"<html><head><style>body{{font-family:sans-serif;line-height:1.6;"
                            f"padding:20px;}}h1,h2,h3{{color:#333;}}code{{background:#f4f4f4;"
                            f"padding:2px 5px;border-radius:4px;}}</style></head><body>{html}</body></html>"
                        )
                        pdf = WeasyprintHTML(string=styled).write_pdf()
                        st.download_button("⬇ Download (.pdf)", data=pdf,
                                           file_name=f"report_{int(time.time())}.pdf",
                                           mime="application/pdf", use_container_width=True, key="dr_dl_pdf")
                    except Exception as e:
                        st.warning(f"PDF generation failed: {e}")
                else:
                    st.info("Install weasyprint to enable PDF export.")

        if "critic" in r:
            st.markdown("""
            <div class="niq-card niq-card-pink">
                <div class="niq-label niq-label-pink">🧐 Critic Feedback</div>
            </div>""", unsafe_allow_html=True)
            st.markdown(r["critic"])

            divider()
            st.markdown('<div class="niq-section-heading">💬 Chat with the Report</div>',
                        unsafe_allow_html=True)
            st.markdown('<div style="font-size:0.78rem;color:#475569;margin-bottom:1rem;">'
                        'Answers are based strictly on the research report above.</div>',
                        unsafe_allow_html=True)
            for msg in st.session_state.dr_chat_history:
                with st.chat_message(msg["role"]): st.markdown(msg["content"])

            if prompt := st.chat_input("Ask a question about the report…", key="dr_chat_input"):
                st.session_state.dr_chat_history.append({"role":"user","content":prompt})
                with st.chat_message("user"): st.markdown(prompt)
                with st.chat_message("assistant"):
                    with st.spinner("Thinking…"):
                        try:
                            resp = chat_chain.invoke({"report": r["writer"], "question": prompt})
                        except Exception as e:
                            resp = f"Error: {e}"
                        st.markdown(resp)
                        st.session_state.dr_chat_history.append({"role":"assistant","content":resp})


def main():
    inject_theme()

    if not is_authenticated():
        render_login_page()
        return

    if "current_mode" not in st.session_state:
        st.session_state.current_mode = "main"

    if "rag_system" not in st.session_state:
        with st.spinner("Initializing Multimodal AI System…"):
            st.session_state.rag_system = EnhancedMultimodalRAG()

    rag  = st.session_state.rag_system
    mode = st.session_state.current_mode

    render_sidebar()

    if   mode == "main":            render_mode_selector()
    elif mode == "create_index":    render_create_index_mode(rag)
    elif mode == "chat_index":      render_chat_index_mode(rag)
    elif mode == "general_chat":    render_general_chat_mode(rag)
    elif mode == "deep_research":   render_deep_research_mode()
    elif mode == "user_management":
        if is_admin():
            render_user_management()
            render_back_to_main_button()
        else:
            st.error("Access denied.")
            st.session_state.current_mode = "main"; st.rerun()

    st.markdown("""
    <div class="niq-footer">
        Aether AI &nbsp;·&nbsp; LLaVA 13B &nbsp;·&nbsp; Nomic Embeddings &nbsp;·&nbsp;
        ChromaDB &nbsp;·&nbsp; Groq &nbsp;·&nbsp; Tavily
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()