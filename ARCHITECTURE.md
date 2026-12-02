# MemoryMesh Architecture

```mermaid
flowchart TD
    A[User statement] --> B{Optional OpenAI extraction}
    B -->|Available| C[Structured subject / attribute / value / context]
    B -->|Unavailable or error| D[Rule-based fallback]
    C --> E[Human review in Streamlit]
    D --> E
    E --> F[SQLite source of truth]
    F --> G[Context-aware duplicate and conflict detection]
    F --> H[Temporal transition logic]
    F --> I[Audit log and evidence provenance]
    F --> J[ChromaDB semantic index]
    J --> K[Hybrid semantic + lexical retrieval]
    F --> K
    K --> L[Evidence-grounded answer with source/status]
    G --> M[Conflict Center / human resolution]
    M --> F
```

## Design principles
- SQLite is authoritative. ChromaDB is a derived, rebuildable search index only.
- Conflict matching uses subject + attribute + context. Different contexts may coexist.
- Explicit change events may supersede a prior value; the prior record is retained as historical.
- Ambiguous contradictions are not silently overwritten; they remain reviewable.
- Every stored memory retains source name/type, reliability, confidence and validity dates. Additional evidence is attached as separate records.
- Audit events record memory creation, updates, conflict decisions and evidence additions.
- Optional AI extraction never bypasses user review and falls back to deterministic rules.
