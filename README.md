# MemoryMesh — SNH'26 (SNH-AI-03)

Conflict-Aware Long-Term AI Memory. This package preserves the Streamlit interface and SQLite database from MemoryMesh_1, with optional semantic retrieval, optional AI extraction, audit history, temporal transitions and richer evidence provenance.

## Requirements
- **Python 3.11 recommended** (64-bit Windows/macOS/Linux)
- Internet access for initial package installation and ChromaDB's default embedding model download
- OpenAI API key is optional; the app works without it

## Windows setup (PowerShell)
```powershell
cd MemoryMesh_SNH26_Upgraded
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL printed by Streamlit (usually http://localhost:8501).

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal and activate again.

## Optional OpenAI extraction
By default, fact extraction uses the built-in rule-based extractor. To enable structured OpenAI extraction:

```powershell
pip install -r requirements-ai.txt
$env:OPENAI_API_KEY="your_api_key_here"
$env:MM_MODEL="gpt-4o-mini"
streamlit run app.py
```
Never commit or share your API key. If the key is missing, the OpenAI package is missing, or the API request fails, MemoryMesh automatically falls back to rule-based extraction. Review suggested fields before saving.

## Features
- Original Streamlit pages retained: Overview, Add Memory, Memory Explorer, Conflict Center, Ask Memory, About & Demo.
- SQLite is the source of truth; existing `memorymesh.db` is retained and schema upgrades are applied automatically.
- ChromaDB semantic index with hybrid lexical + semantic retrieval. ChromaDB is rebuildable from SQLite; lexical search remains available if ChromaDB/model setup fails.
- Optional OpenAI JSON fact extraction with rule-based fallback.
- Audit trail for memory creation, edits, conflict decisions and attached evidence.
- Temporal reasoning: explicit change language (e.g. migrated, upgraded, switched, replaced) can supersede a prior current value, retaining the earlier record as historical. Ambiguous disagreements remain conflicts for human review.
- Evidence provenance: each memory records its initial source; additional evidence sources, types, reliability and notes can be attached in Memory Explorer.
- Conflict detection still matches subject + attribute + context; distinct contexts can coexist.

## First-run / migration notes
1. Start the app once. New audit and evidence tables are created automatically.
2. The app checks whether ChromaDB has all SQLite memories indexed. If not, it rebuilds the vector index from SQLite.
3. You can manually rebuild it in **About & Demo → Rebuild semantic index**.
4. Do not delete `memorymesh.db` if you want to preserve your memories. `chroma_db/` is only a derived index and can be rebuilt.

## Suggested demo
1. Load demo dataset.
2. Ask Memory: search for `backend runtime` and try a paraphrase such as `which language powers the server?`.
3. Add an explicit migration statement, e.g. `We migrated our production backend to Python 3.13`, and show the old value becoming historical.
4. Add a hedged or uncertain alternative without change language and show that it remains a conflict for review.
5. Attach another source to a memory and show its provenance.
6. Open About & Demo and show the audit trail.
7. Restart Streamlit and confirm SQLite persistence.

## Important limitations
- Semantic retrieval depends on ChromaDB's configured embedding function/model. If unavailable, the app transparently falls back to lexical retrieval.
- AI extraction is optional and depends on your own OpenAI API key, network access and account/API availability.
- Rule-based extraction is a fallback, not a general-purpose language understanding model. Review extracted fields before saving.
- Temporal supersession is triggered only by explicit change wording. It does not prove that the source is truthful; provenance and human review remain important.
- This is a hackathon prototype, not a multi-user production service. Authentication, per-user isolation, encryption-at-rest and formal security review are not included.

## Files
- `app.py` — Streamlit UI and SQLite business logic
- `intelligence.py` — optional ChromaDB and OpenAI integrations
- `memorymesh.db` — retained starter database (keep or replace with your own data)
- `chroma_db/` — generated local vector index (created automatically)
- `requirements.txt` — core dependencies
- `requirements-ai.txt` — optional OpenAI dependency
