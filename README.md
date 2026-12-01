# Course Notes AI Tutor – Domain-Specific RAG Application

An AI-powered study assistant built as a **Domain-Specific RAG Chatbot for Course Notes & Textbooks**, helping students ask questions grounded directly in uploaded course PDFs and textbooks.

The application uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant passages with source and page metadata and generate grounded answers using Google Gemini.

## 1. Project Overview

Students often spend time searching through lengthy textbooks and lecture notes to find clear explanations for specific concepts. This application allows students to register subjects, upload course PDFs, and ask natural-language questions backed by retrieved passages from their uploaded materials.

## 2. Key Features

- **Multi-Subject Support:** Register and manage multiple academic subjects with status tracking (`pending`, `processing`, `ready`).
- **Validated PDF Upload & Replacement:** Upload PDFs with file-type and size validation, and replace/re-process existing subject documents when needed.
- **Text Extraction:** Extract selectable text with page numbers using PyMuPDF.
- **Text Chunking:** Clean and split extracted text into overlapping chunks while preserving source filename and page metadata.
- **Semantic Search:** Retrieve top matching passages using `BAAI/bge-small-en-v1.5` embeddings via FastEmbed and NumPy similarity scoring.
- **Strict Grounding & Guardrails:** Answer only from retrieved document context, ignore instructions embedded inside documents, and return `"I could not find this information in the uploaded documents."` when context is absent or insufficient.
- **Document Sources:** Display retrieved passages separately with source PDF filename and page number.
- **Chat History:** Save, reopen, and delete past conversations per subject.
- **Automatic Pipeline & Retries:** Run extraction, chunking, and embedding generation automatically on upload, with retry handling for temporary Gemini service errors.

## 3. Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| PDF Text Extraction | PyMuPDF |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Embedding Framework | FastEmbed |
| Vector Operations | NumPy |
| Generative AI | Google Gemini API |
| Database | SQLite |
| Environment Configuration | python-dotenv |
| Testing | pytest |

## 4. System Architecture

The application follows a Retrieval-Augmented Generation architecture.

### Document Processing Pipeline

1. Student registers a subject (`data/subjects.json`).
2. Student uploads the subject's course notes or textbook PDF (`data/raw/<subject_slug>/`).
3. PyMuPDF extracts text page by page (`pages.jsonl`) with `source` filename and `page` number.
4. Extracted text is normalized and split into overlapping chunks (`chunks.jsonl`).
5. FastEmbed generates vector embeddings (`embeddings.npy`) and chunk metadata (`embedding_metadata.jsonl`).

### Question Answering Pipeline

1. Student selects a ready subject and enters a question.
2. The question is embedded and compared against the subject's chunk embeddings.
3. Top matching passages are checked against relevance and similarity criteria.
4. Qualifying passages are passed inside a guarded context block to Google Gemini.
5. Gemini generates an answer strictly from the supplied context (or returns the fallback message if unsupported).
6. The answer and source passages (with PDF filename and page number) are displayed in the UI.
7. Conversations and messages are persisted in SQLite (`data/chat_history.db`).

## 5. Project Structure

```text
course-notes-ai-tutor/
│
├── app.py
│
├── app/
│   ├── __init__.py
│   ├── cli.py
│   ├── core.py
│   ├── llm.py
│   ├── storage.py
│   └── subject_manager.py
│
├── scripts/
│   ├── extract_pdf.py
│   ├── extract_dbms.py
│   ├── chunk_text.py
│   ├── generate_embeddings.py
│   ├── retrieve.py
│   ├── ask_tutor.py
│   └── process_subject.py
│
├── tests/
│   ├── test_core.py
│   ├── test_smoke.py
│   └── test_questions.csv
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── subjects.json
│   └── chat_history.db
│
├── .env.example
├── .gitignore
├── requirements.txt
├── pytest.ini
└── README.md