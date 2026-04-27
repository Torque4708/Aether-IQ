# 🌌 Aether AI — Multimodal Research Assistant

Aether AI is a premium, high-performance multimodal research platform designed to bridge the gap between local knowledge and web-scale intelligence. Built with a state-of-the-art AI stack, it enables users to index heterogeneous documents, interact with them using multimodal RAG, and execute complex autonomous research pipelines.

---

## 🚀 Key Features

*   **📚 Multimodal Document Indexing**: Process complex PDFs to extract and index text, structured tables, and images. 
*   **💬 Intelligent Multimodal RAG**: Chat with your indexed knowledge base using **LLaVA 13B** and **Nomic Embeddings**, powered by **Ollama** and **ChromaDB**.
*   **🤖 General AI Chat**: A free-form multimodal chat interface for general-purpose reasoning and image analysis.
*   **🔬 Deep Research Pipeline**: An autonomous 4-agent orchestration (Search → Scrape → Write → Critique) powered by **Llama 3.3 70B (Groq)** and **Tavily**.
*   **🔐 Secure Multi-User Auth**: Built-in authentication system with role-based access control (Admin/User), login limits, and session management.
*   **📊 Index Analytics**: Real-time insights into your knowledge base composition (chunk types, sources, and storage distribution).

---

## 🛠 Tech Stack

| Component | Technology |
| :--- | :--- |
| **Frontend** | Streamlit (Custom Syne/DM Sans Theme) |
| **Orchestration** | LangChain |
| **Local LLM/VLM** | LLaVA 13B (via Ollama) |
| **Embeddings** | Nomic-Embed-Text (via Ollama) |
| **Cloud LLM** | Llama 3.3 70B (via Groq) |
| **Search Engine** | Tavily AI |
| **Vector Database** | ChromaDB (Persistent) |
| **Authentication** | SQLite + Passlib (Bcrypt) |
| **Document Parsing** | Unstructured (PDF / OCR / Table Extraction) |

---

## 📦 Installation & Setup

### Prerequisites
- [Docker](https://www.docker.com/) & [Docker Compose](https://docs.docker.com/compose/)
- API Keys for **Groq** and **Tavily**

### 1. Configure Environment
Create a `.env` file from the example:
```bash
cp .env.example .env
```
Edit `.env` and provide your API keys:
```env
GROQ_API_KEY=gsk_...
TAVILY_API_KEY=tvly-...
```

### 2. Deploy with Docker
Launch the entire stack (App + Ollama) with a single command:
```bash
docker-compose up -d
```
*The first run will automatically pull the required models (`llava:13b` and `nomic-embed-text`), which may take several minutes.*

### 3. Access the Platform
Once ready, open your browser and navigate to:
**`http://localhost:8501`**

**Default Credentials:**
- **Username**: `anand`
- **Password**: `anand123`

---

## 📂 Project Structure

```text
.
├── auth_ui.py          # Authentication frontend components
├── auth_utils.py       # Auth logic, SQLite manager, and session handling
├── core.py             # Main application logic & Multimodal RAG engine
├── research_agents.py  # Deep research agent definitions & tool chains
├── Dockerfile          # Multi-stage container definition
├── docker-compose.yml  # Service orchestration (App + Ollama)
├── entrypoint.sh       # Startup script for model verification
└── data/               # Persistent storage for PDFs and Vector DB (Git ignored)
```

---

## 🧪 Development

### Manual Setup (Without Docker)
If you prefer running locally:
1. Install system dependencies: `tesseract-ocr`, `poppler-utils`, `libpango-1.0-0`.
2. Install Python requirements: `pip install -r requirements.txt`.
3. Ensure Ollama is running and models are pulled:
   ```bash
   ollama pull llava:13b
   ollama pull nomic-embed-text
   ```
4. Run the app:
   ```bash
   streamlit run core.py
   ```

---

## 🛡 Disclaimer
Aether AI is designed for research purposes. Ensure you comply with the terms of service of the third-party API providers (Groq, Tavily, Ollama) and respect document copyrights when indexing content.
