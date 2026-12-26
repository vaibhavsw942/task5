# Hostel Help Desk (RAG)
Flow: docs -> chunks -> Gemini embeddings -> FAISS -> top 4 chunks -> Gemini answers as JSON.

## Run locally
    pip install -r requirements.txt
    cp .env.example .env    # add your key from Google AI Studio
    python app.py

## Deploy on Render
New > Web Service > connect GitHub repo.
- Build: `pip install -r requirements.txt`
- Start: `gunicorn app:app --timeout 120`
- Environment: add `GEMINI_API_KEY`

## Your own documents
Put .md, .txt or text PDFs in docs/ and restart. Scanned PDFs will not work.
