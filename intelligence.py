"""Optional AI extraction and ChromaDB semantic retrieval for MemoryMesh.
SQLite remains the source of truth; ChromaDB is a rebuildable search index.
"""
import os, re
from typing import Optional

_CHANGE_RE = re.compile(r"\b(migrat(?:ed|ion)|upgrad(?:ed|e)|downgrad(?:ed|e)|switched|replaced|changed|moved to|now uses|now runs)\b", re.I)

def extract_with_ai(statement: str) -> Optional[dict]:
    """Return structured fields when OPENAI_API_KEY is configured; otherwise None."""
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from openai import OpenAI
        import json
        model = os.getenv("MM_MODEL", "gpt-4o-mini")
        response = OpenAI().chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": (
                    'Extract one factual memory from the user statement. Return JSON with '
                    'subject, attribute, value, context. Use concise strings. If context is '
                    'not explicit, return an empty string. Do not invent facts.'
                )},
                {"role": "user", "content": statement},
            ], temperature=0,
        )
        data = json.loads(response.choices[0].message.content)
        required = ("subject", "attribute", "value")
        if not all(str(data.get(k, "")).strip() for k in required):
            return None
        return {k: str(data.get(k, "")).strip() for k in (*required, "context")}
    except Exception:
        return None

class SemanticIndex:
    """Persistent Chroma index. Import/model errors degrade gracefully to lexical search."""
    def __init__(self, path: str):
        self.collection = None
        self.error = None
        try:
            import chromadb
            self.client = chromadb.PersistentClient(path=path)
            self.collection = self.client.get_or_create_collection(
                name="memorymesh_memories_v1", metadata={"hnsw:space": "cosine"}
            )
        except Exception as exc:
            self.error = str(exc)

    @staticmethod
    def document(m):
        return " | ".join(str(m.get(k) or "") for k in
                          ("subject", "attribute", "value", "context", "source", "notes"))

    def upsert(self, memory):
        if not self.collection: return False
        try:
            self.collection.upsert(ids=[str(memory["id"])], documents=[self.document(memory)],
                                   metadatas=[{"memory_id": int(memory["id"]), "status": memory.get("status", "current")}])
            return True
        except Exception as exc:
            self.error = str(exc); return False

    def search(self, query, limit=20):
        if not self.collection or self.collection.count() == 0: return {}
        try:
            result = self.collection.query(query_texts=[query], n_results=min(limit, self.collection.count()))
            ids = result.get("ids", [[]])[0]
            distances = result.get("distances", [[]])[0]
            return {int(mid): max(0.0, 1.0 - float(dist)) for mid, dist in zip(ids, distances)}
        except Exception as exc:
            self.error = str(exc); return {}

    def rebuild(self, memories):
        if not self.collection: return False
        try:
            existing = self.collection.get()
            if existing.get("ids"): self.collection.delete(ids=existing["ids"])
            for m in memories: self.upsert(m)
            return True
        except Exception as exc:
            self.error = str(exc); return False

def is_explicit_change(statement: str) -> bool:
    return bool(_CHANGE_RE.search(statement or ""))
