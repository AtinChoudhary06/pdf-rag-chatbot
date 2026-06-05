
<div align="center">

# 📄 RAG PDF Chatbot

### Ask anything from your documents. Get grounded, intelligent answers.

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Hugging_Face_Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/spaces/atin-ds-choudhary/rag_pdf_chatbot)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Groq](https://img.shields.io/badge/Groq-LLaMA_3.1-F55036?style=for-the-badge)](https://groq.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

---

<!-- Replace the URL below with your actual screenshot -->

> 💡 **[👉  Live Demo ](https://huggingface.co/spaces/atin-ds-choudhary/rag_pdf_chatbot)**

![RAG PDF Chatbot Preview](bot_preview.png)



</div>

---

## ✨ What It Does

Upload any PDF or text file and instantly start asking natural language questions. The chatbot uses a full **Retrieval-Augmented Generation (RAG)** pipeline to find the most relevant sections from your document and generate precise, grounded answers — powered by **Groq's ultra-fast LLaMA 3.1**.

No hallucinations. No guessing. Just answers from *your* documents.

---

## 🏗️ Architecture — Full RAG Pipeline

```
📄 PDF Upload
     │
     ▼
┌─────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  INGESTION  │───▶│  TOKENIZATION /  │───▶│   EMBEDDING     │
│  pdfplumber │    │    CHUNKING      │    │ all-MiniLM-L6-v2│
│             │    │ RecursiveText    │    │  (384-dim, local)│
└─────────────┘    │   Splitter       │    └────────┬────────┘
                   └──────────────────┘             │
                                                    ▼
┌─────────────────┐    ┌──────────────┐    ┌───────────────────┐
│ ANSWER GENERATION│◀──│  TOP-K       │◀───│   VECTOR STORE    │
│  Groq LLaMA 3.1 │    │  RETRIEVAL   │    │   ChromaDB        │
│  (llama-3.1-8b) │    │  (cosine sim)│    │   (local, cosine) │
└─────────────────┘    └──────────────┘    └───────────────────┘
```

| Phase | Component | Description |
|-------|-----------|-------------|
| **1. Ingestion** | `pdfplumber` | Extracts clean text from PDFs, page by page |
| **2. Chunking** | `RecursiveCharacterTextSplitter` | Splits into 500-char chunks with 50-char overlap |
| **3. Embedding** | `all-MiniLM-L6-v2` | Encodes chunks into 384-dim vectors (runs locally, free) |
| **4. Vector Store** | `ChromaDB` | Stores and indexes embeddings with cosine similarity |
| **5. Retrieval** | Cosine Search | Embeds query → fetches Top-K most relevant chunks |
| **6. Generation** | `Groq + LLaMA 3.1` | Builds a RAG prompt → generates grounded answer |

---

## 🚀 Features

- 📤 **Multi-file upload** — Upload multiple PDFs or TXT files at once
- ⚡ **Blazing fast** — Groq inference runs at thousands of tokens/second
- 🧠 **Fully local embeddings** — No OpenAI API needed for embeddings
- 🔒 **No hallucinations** — Answers strictly from your documents
- 💾 **Persistent vector store** — ChromaDB persists across sessions, skips duplicate chunks
- 🎛️ **Tunable Top-K** — Adjust how many chunks to retrieve via the sidebar slider
- 💬 **Chat memory** — Full conversation history preserved in session

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **UI** | Streamlit |
| **LLM** | Groq API — `llama-3.1-8b-instant` |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` |
| **Vector DB** | ChromaDB (local, no server) |
| **PDF Parsing** | pdfplumber |
| **Text Splitting** | LangChain Text Splitters |
| **Deployment** | Hugging Face Spaces |

---

## 🏃 Run Locally

**1. Clone the repo**
```bash
git clone https://huggingface.co/spaces/atin-ds-choudhary/rag_pdf_chatbot
cd rag_pdf_chatbot
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Set your Groq API key**
```bash
# Create a .env file
echo "GROQ_API_KEY=your_key_here" > .env
```
> Get your free API key at [console.groq.com](https://console.groq.com)

**4. Run the app**
```bash
streamlit run app.py
```

---

## ☁️ Deploy on Hugging Face Spaces

1. Fork this Space on Hugging Face
2. Go to **Settings → Variables and Secrets**
3. Add a new secret: `GROQ_API_KEY` = your Groq API key
4. The app deploys automatically — no extra config needed ✅

---

## 📁 Project Structure

```
rag_pdf_chatbot/
├── app.py               # Full RAG pipeline + Streamlit UI
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── chroma_store/        # Auto-created: local ChromaDB storage
```

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 👨‍💻 Author

**atin-ds-choudhary**

[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Profile-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/atin-ds-choudhary)

---

<div align="center">


Made with ❤️ using Groq + LangChain + ChromaDB + Streamlit

</div>
