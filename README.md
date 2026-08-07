# CourseMate AI

CourseMate AI is an AI-powered learning assistant that enables students to interact with their study materials through natural language. By leveraging Retrieval-Augmented Generation (RAG), the application retrieves relevant information from uploaded documents and generates accurate, context-aware responses using Large Language Models (LLMs).

The project is designed to improve the learning experience by allowing users to upload PDF documents, ask questions, and receive intelligent answers based on the document content.

---

## Features

* Upload and process PDF documents
* Ask questions in natural language
* Context-aware responses using Retrieval-Augmented Generation (RAG)
* Semantic search powered by vector embeddings
* Fast document retrieval using FAISS
* Interactive web interface built with Streamlit
* Support for multiple LLM providers

---

## Tech Stack

| Category               | Technologies                               |
| ---------------------- | ------------------------------------------ |
| Programming Language   | Python                                     |
| Frontend               | Streamlit                                  |
| AI Framework           | LangChain                                  |
| Large Language Models  | Google Gemini, OpenAI, Mistral, Groq       |
| Vector Database        | FAISS                                      |
| Embedding Models       | HuggingFace Embeddings / Gemini Embeddings |
| Document Processing    | PyPDF                                      |
| Environment Management | python-dotenv                              |

---

## System Architecture

```text id="arch001"
                   User Uploads PDF
                           │
                           ▼
                  Document Loader (PyPDF)
                           │
                           ▼
                     Text Splitter
                           │
                           ▼
                  Embedding Generation
                           │
                           ▼
                FAISS Vector Database
                           │
                           ▼
                     User Query
                           │
                           ▼
                  Similarity Search
                           │
                           ▼
                 Large Language Model
                           │
                           ▼
                    Generated Response
```

---

## Project Structure

```text id="proj001"
CourseMateAI/
│
├── app.py                 # Streamlit application
├── chatbot_ui.py          # Chat interface
├── requirements.txt
├── .env
├── data/                  # Uploaded documents
├── vectorstore/           # FAISS index
├── utils/                 # Helper modules
└── README.md
```

---

## Installation

### Clone the Repository

```bash id="clone001"
git clone https://github.com/your-username/CourseMateAI.git
cd CourseMateAI
```

### Create a Virtual Environment

**Windows**

```bash id="venv001"
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS**

```bash id="venv002"
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash id="install001"
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file in the project root and add the required API key(s).

```env id="env001"
GOOGLE_API_KEY=your_api_key
OPENAI_API_KEY=your_api_key
MISTRAL_API_KEY=your_api_key
GROQ_API_KEY=your_api_key
```

Only configure the provider(s) you intend to use.

### Run the Application

```bash id="run001"
streamlit run app.py
```

---

## How It Works

1. Users upload one or more PDF documents.
2. The documents are parsed and divided into smaller text chunks.
3. Embeddings are generated for each chunk.
4. The embeddings are stored in a FAISS vector database.
5. When a user submits a query, the most relevant document chunks are retrieved.
6. The retrieved context is provided to the LLM.
7. The model generates a context-aware response based on the uploaded documents.

---

## Future Enhancements

* Support for additional document formats (DOCX, PPTX, TXT)
* Conversation history
* Source citations for generated responses
* Quiz and flashcard generation
* Multi-document knowledge base
* User authentication
* Cloud deployment

---

## Contributing

Contributions are welcome. If you would like to improve the project, please fork the repository, create a feature branch, and submit a pull request.

---

## License

This project is licensed under the MIT License.
