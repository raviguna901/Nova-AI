# ✳️ Nova AI — Private Local AI Assistant

A privacy-focused AI chatbot powered by locally hosted Large Language Models (LLMs) using Ollama. Nova AI combines conversational intelligence, persistent chat memory, and Retrieval-Augmented Generation (RAG) to answer questions from uploaded PDF documents without relying on cloud-based AI APIs.

## 🚀 Overview

Nova AI is a locally running personal AI assistant designed to provide conversational AI and document-based question answering while keeping user data on the local machine.

With a Streamlit-based interface and Ollama-powered inference, Nova AI enables users to interact with an LLM, upload documents, retrieve relevant information, and maintain conversation history.

## ✨ Features

- **Local LLM Inference** — Run AI models locally through Ollama.
- **Private AI Chat** — Chat with your assistant without sending prompts to a cloud AI API.
- **Retrieval-Augmented Generation (RAG)** — Retrieve relevant information from uploaded PDF documents.
- **PDF Knowledge Base** — Upload and process documents to build a searchable knowledge base.
- **Semantic Search** — Use vector embeddings to retrieve relevant document passages.
- **Persistent Memory** — Store user-defined memories for future conversations.
- **Conversation History** — Maintain chat history using local SQLite storage.
- **Source References** — Display document sources and page references for retrieved information.
- **Streamlit UI** — Interactive chatbot interface with a modern dark-themed design.
- **Offline Capable** — Chat locally after the required models and dependencies have been downloaded.

## 🧠 Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Chat Interface]
    B --> C[Conversation Handler]
    C --> D[Persistent Memory - SQLite]
    C --> E[PDF Knowledge Base]
    E --> F[PDF Text Extraction]
    F --> G[Text Chunking]
    G --> H[Ollama Embeddings]
    H --> I[Vector Storage - SQLite]
    C --> J[Semantic Retrieval]
    I --> J
    J --> K[Retrieved Context]
    D --> L[Prompt Construction]
    K --> L
    L --> M[Ollama Local LLM]
    M --> N[Generated Response]
    N --> B
```

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | Chatbot web interface |
| Ollama | Local LLM inference and embeddings |
| Qwen3 1.7B | Conversational language model |
| nomic-embed-text | Text embedding generation |
| SQLite | Chat history, memory, and document storage |
| PyMuPDF | PDF text extraction |
| NumPy | Vector similarity calculations |
| Requests | Communication with Ollama API |

## 📂 Project Structure

```text
Nova-AI/
│
├── app.py                 # Streamlit chatbot application
├── rag.py                 # PDF processing and retrieval pipeline
├── chatbot.db             # Local SQLite database (not committed)
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── .gitignore             # Git ignored files
│
├── uploads/               # Uploaded PDF documents (local)
├── .venv/                 # Python virtual environment
│
└── assets/                # Screenshots and project visuals
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/raviguna901/Nova-AI.git
cd Nova-AI
```

### 2. Install Ollama

Download Ollama:

https://ollama.com

Verify the installation:

```bash
ollama --version
```

### 3. Download Required Models

```bash
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
```

Start Ollama if it is not already running.

### 4. Create a Python Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run Nova AI

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## 📚 How It Works

1. The user interacts with Nova AI through the Streamlit interface.
2. Uploaded PDF documents are processed and divided into smaller text chunks.
3. The embedding model converts document chunks into numerical vectors.
4. Relevant passages are retrieved using semantic similarity when the user asks a question.
5. Retrieved passages and relevant conversation memory are added to the prompt.
6. The local Qwen3 model generates a response.
7. The response and conversation history are stored locally.

## 🔒 Privacy

Nova AI is designed around local processing.

- Conversations are handled by a locally hosted model.
- Uploaded documents are processed locally.
- Embeddings are generated through Ollama.
- Conversation history and persistent memory are stored in SQLite.

**Privacy depends on the application's configuration and the services it uses.** The default local setup does not require a cloud AI API, but external integrations or future changes may introduce network communication.

## 🖥️ Hardware Considerations

Nova AI was developed and tested using a local Ollama setup with Qwen3 1.7B.

Smaller models generally require less memory and provide faster responses on consumer hardware. Performance depends on model size, context length, available RAM, and document retrieval workload.

## 🔮 Future Improvements

- Improved retrieval accuracy and relevance ranking
- More robust source-grounded responses
- Automatic memory extraction and management
- Support for additional document formats
- Advanced conversation search
- Improved handling of large PDF collections
- Model selection from the UI
- Docker-based deployment
- Automated testing and evaluation of RAG quality

## 👨‍💻 Author

**Ravi Kiran**

- GitHub: https://github.com/raviguna901
- LinkedIn: Add your LinkedIn profile URL

## 📄 License

This project is available for educational and portfolio purposes. Add a license file if you intend to define reuse and distribution permissions.
