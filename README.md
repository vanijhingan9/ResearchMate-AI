# ResearchMate AI — RAG-Based Research Paper Assistant

ResearchMate AI is a Generative AI application that helps researchers ask questions about uploaded research papers. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant passages from PDF documents and provide context-grounded answers with source document and page references.

## Features

- Upload multiple research papers in PDF format.
- Extract text page-by-page.
- Split extracted text into overlapping chunks.
- Generate semantic embeddings using Sentence Transformers.
- Retrieve the most relevant chunks using cosine similarity.
- Generate answers with Google Gemini.
- Display retrieved source passages, filenames, page numbers, and similarity scores.
- Ask follow-up questions during the same session.

## Architecture

```text
Research Paper PDFs
        |
        v
   PDF Text Extraction
        |
        v
   Text Chunking
        |
        v
 Sentence Transformer
   (Local Embeddings)
        |
        v
 Vector Similarity Search
        |
        v
 Top Relevant Text Chunks
        |
        v
 Context + User Question
        |
        v
     Gemini LLM
        |
        v
 Answer with Source References
```

## Technology Stack

- Python
- Streamlit
- PyPDF
- Sentence Transformers (`all-MiniLM-L6-v2`)
- NumPy
- Google Gemini API

## Requirements

- Python 3.10 or newer (Python 3.11 is recommended).
- Internet connection for installing packages, downloading the embedding model, and calling Gemini.
- Google Gemini API key.

## Run locally (Windows PowerShell)

1. Download and extract this repository.
2. Open PowerShell in the project folder.
3. Create a virtual environment:

```powershell
py -3.11 -m venv .venv
```

4. Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

5. Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

6. Create a `.env` file by copying `.env.example`, then add your Gemini API key:

```text
GEMINI_API_KEY=your_actual_api_key
```

You can obtain a key from Google AI Studio: https://aistudio.google.com/app/apikey

7. Start the app:

```powershell
streamlit run app.py
```

The application will open in your browser, usually at `http://localhost:8501`.

You can also paste your Gemini API key into the sidebar instead of using a `.env` file.

## How to use

1. Open ResearchMate AI.
2. Upload one or more text-based PDF research papers.
3. Select **Process research papers**.
4. Wait for extraction, chunking, and embedding generation to finish.
5. Ask a question in the chat box.
6. Expand **View retrieved sources** to inspect the passages and page numbers used.

## Example questions

- What is the main objective of this research paper?
- Which methodology did the researchers use?
- What dataset was used in the experiment?
- What are the key findings?
- What limitations do the authors mention?
- Compare the methodologies discussed in the uploaded papers.

## Important notes and limitations

- Scanned/image-only PDFs are not supported by the current version because OCR has not been added.
- Embeddings and document indexes are kept in application memory for the current session; reprocess documents after restarting the app.
- The Gemini API requires an API key and may have usage limits or charges depending on the account and current plan.
- Similarity retrieval and prompting help reduce unsupported answers, but do not guarantee that every answer is correct. Verify important claims against the original paper.
- Do not upload confidential or restricted research documents unless you have permission to use the selected services.

## GitHub upload

Do not upload your `.env` file or expose your API key.

```powershell
git init
git add .
git commit -m "Initial commit: ResearchMate AI RAG application"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/ResearchMate-AI.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

## Future enhancements

- OCR support for scanned PDFs.
- Persistent vector database.
- Downloadable summaries and answers.
- Side-by-side comparison of research papers.
- Improved citation validation and retrieval evaluation.
- User authentication and deployment.
