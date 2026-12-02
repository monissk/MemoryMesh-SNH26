import streamlit as st
import sqlite3, json, re, os
from datetime import datetime, timezone
from difflib import SequenceMatcher
from collections import defaultdict
from intelligence import SemanticIndex, extract_with_ai, is_explicit_change
import pandas as pd
import networkx as nx
import plotly.graph_objects as go

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "memorymesh.db")
CHROMA_PATH = os.path.join(APP_DIR, "chroma_db")
semantic_index = SemanticIndex(CHROMA_PATH)

st.set_page_config(page_title="MemoryMesh | SNH'26", page_icon="🧠", layout="wide")

# ---------- Persistence ----------
def conn():
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c

def init_db():
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS memories(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT NOT NULL,
            attribute TEXT NOT NULL,
            value TEXT NOT NULL,
            context TEXT DEFAULT '',
            source TEXT DEFAULT 'User input',
            source_type TEXT DEFAULT 'user',
            reliability REAL DEFAULT 0.80,
            confidence REAL DEFAULT 0.80,
            created_at TEXT NOT NULL,
            valid_from TEXT NOT NULL,
            valid_to TEXT,
            status TEXT DEFAULT 'current',
            notes TEXT DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS conflicts(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            memory_a INTEGER NOT NULL,
            memory_b INTEGER NOT NULL,
            conflict_type TEXT NOT NULL,
            resolution TEXT DEFAULT 'needs_review',
            explanation TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            UNIQUE(memory_a,memory_b)
        );
        CREATE TABLE IF NOT EXISTS audit_log(
            id INTEGER PRIMARY KEY AUTOINCREMENT, memory_id INTEGER,
            action TEXT NOT NULL, details TEXT DEFAULT '', created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS memory_evidence(
            id INTEGER PRIMARY KEY AUTOINCREMENT, memory_id INTEGER NOT NULL,
            source TEXT NOT NULL, source_type TEXT DEFAULT 'other',
            reliability REAL DEFAULT 0.8, note TEXT DEFAULT '', created_at TEXT NOT NULL
        );
        """)

def audit(memory_id, action, details):
    with conn() as c:
        c.execute("INSERT INTO audit_log(memory_id,action,details,created_at) VALUES(?,?,?,?)",
                  (memory_id, action, details, now_iso()))

def add_evidence(memory_id, source, source_type, reliability, note=''):
    if not source.strip(): raise ValueError('Evidence source is required.')
    with conn() as c:
        c.execute("INSERT INTO memory_evidence(memory_id,source,source_type,reliability,note,created_at) VALUES(?,?,?,?,?,?)",
                  (memory_id, source.strip(), source_type, float(reliability), note.strip(), now_iso()))
        c.execute("UPDATE memories SET confidence=MIN(1.0, confidence + ?) WHERE id=?",
                  (0.05 * float(reliability), memory_id))
    audit(memory_id, 'EVIDENCE_ADDED', f'Added evidence from {source.strip()} (reliability {reliability:.2f}).')

init_db()

def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def all_memories():
    with conn() as c:
        return [dict(x) for x in c.execute("SELECT * FROM memories ORDER BY created_at DESC").fetchall()]

def get_conflicts():
    with conn() as c:
        return [dict(x) for x in c.execute("""
        SELECT f.*, a.subject, a.attribute, a.value AS value_a, a.source AS source_a,
               b.value AS value_b, b.source AS source_b
        FROM conflicts f JOIN memories a ON a.id=f.memory_a
        JOIN memories b ON b.id=f.memory_b ORDER BY f.created_at DESC
        """).fetchall()]

def normalize(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())

def extract_fields(text):
    """Transparent rule-based fallback; users can edit fields before saving."""
    # Specific technical fact pattern: "our production backend uses Python 3.12".
    tech = re.search(r"(?i)\b(?:our|the|my)?\s*(?:(production|staging|development)\s+)?(backend|server|application|app)\s+(?:currently\s+)?(?:uses|runs on|is using|runs|migrated to|upgraded to|switched to|replaced with)\s+([A-Za-z][\w.+-]*(?:\s+\d+(?:\.\d+)*))", text.strip().rstrip("."))
    if tech:
        environment, entity, technology = tech.groups()
        return entity.title(), "runtime" if technology.lower().startswith(("python", "node", "java")) else "technology", technology.strip()
    patterns = [
        (r"(?i)(?:our |the )?(?:backend|server|application|app|project) (?:uses|runs on|is using) ([\w.\- ]+)", "system", "technology"),
        (r"(?i)([\w .'-]+?) (?:is located in|works in|is based in) ([\w .'-]+)", "person_or_org", "location"),
        (r"(?i)([\w .'-]+?) (?:has|uses|prefers) ([\w .'-]+)", "entity", "property"),
        (r"(?i)([\w .'-]+?) (?:is|are) ([\w .'-]+)", "entity", "state"),
    ]
    for pat, subject, attr in patterns:
        m=re.search(pat, text.strip().rstrip("."))
        if m:
            if len(m.groups()) == 1:
                return subject, attr, m.group(1).strip()
            return m.group(1).strip(), attr, m.group(2).strip()
    # Safe fallback: preserve the full statement as an observation.
    return "General", "observation", text.strip()

def find_conflict(subject, attribute, value, context, exclude_id=None):
    rows=all_memories()
    matches=[]
    for m in rows:
        if exclude_id and m["id"] == exclude_id: continue
        same_entity = normalize(m["subject"]) == normalize(subject)
        same_attr = normalize(m["attribute"]) == normalize(attribute)
        same_context = normalize(m["context"]) == normalize(context)
        if same_entity and same_attr and same_context:
            if normalize(m["value"]) == normalize(value):
                matches.append((m,"duplicate"))
            elif m["status"] == "current":
                matches.append((m,"contradiction"))
    return matches

def add_memory(subject, attribute, value, context, source, source_type, reliability, confidence, valid_from, notes, raw_statement=""):
    subject=subject.strip(); attribute=attribute.strip(); value=value.strip()
    if not subject or not attribute or not value:
        raise ValueError("Subject, attribute and value are required.")
    try:
        datetime.strptime(valid_from, "%Y-%m-%d")
    except (TypeError, ValueError):
        raise ValueError("Valid from must be a valid date in YYYY-MM-DD format.")
    matches=find_conflict(subject,attribute,value,context)
    status="current"
    if any(k=="contradiction" for _,k in matches):
        status="conflicting"
    created=now_iso()
    with conn() as c:
        cur=c.execute("""INSERT INTO memories
        (subject,attribute,value,context,source,source_type,reliability,confidence,created_at,valid_from,status,notes)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
        (subject,attribute,value,context,source,source_type,float(reliability),float(confidence),
         created,valid_from,status,notes))
        new_id=cur.lastrowid
        c.execute("INSERT INTO memory_evidence(memory_id,source,source_type,reliability,note,created_at) VALUES(?,?,?,?,?,?)",
                  (new_id, source or 'User input', source_type or 'user', float(reliability), notes or '', created))
        explicit_change = is_explicit_change(raw_statement) or is_explicit_change(notes) or is_explicit_change(value)
        if explicit_change and not any(k == 'duplicate' for _, k in matches):
            # Explicit migration/change language is treated as a temporal transition,
            # not an unresolved contradiction. Preserve old facts as history.
            c.execute("UPDATE memories SET status='current', valid_to=NULL WHERE id=?", (new_id,))
            for old, kind in matches:
                if kind == 'contradiction' and old.get('status') == 'current':
                    c.execute("UPDATE memories SET status='historical', valid_to=? WHERE id=?", (valid_from, old['id']))
                    c.execute("UPDATE conflicts SET resolution='resolved_temporal_change', explanation=? WHERE memory_a=? AND memory_b=?",
                              ('Superseded by an explicitly stated change event.', min(old['id'], new_id), max(old['id'], new_id)))
        else:
            for old, kind in matches:
                if kind=="duplicate":
                    c.execute("UPDATE memories SET confidence=MIN(1.0, confidence+0.05) WHERE id=?", (old["id"],))
                else:
                    c.execute("""INSERT OR IGNORE INTO conflicts
                    (memory_a,memory_b,conflict_type,resolution,explanation,created_at)
                    VALUES(?,?,?,?,?,?)""",
                    (old["id"],new_id,"same subject + attribute + context",
                     "needs_review","Different values were reported for the same fact and context.",created))
    audit(new_id, 'MEMORY_ADDED', f'Added {subject}.{attribute}={value}; source={source}; valid_from={valid_from}.')
    if explicit_change and any(k == 'contradiction' for _, k in matches):
        audit(new_id, 'TEMPORAL_SUPERSESSION', 'Explicit change event superseded earlier current value(s); previous records retained as historical.')
    saved = next((m for m in all_memories() if int(m['id']) == int(new_id)), None)
    if saved: semantic_index.upsert(saved)
    return new_id, matches

def resolve_conflict(conflict_id, chosen_memory_id, action):
    with conn() as c:
        row=c.execute("SELECT * FROM conflicts WHERE id=?", (conflict_id,)).fetchone()
        if not row: return
        if action=="Mark selected as current":
            other = row["memory_b"] if chosen_memory_id==row["memory_a"] else row["memory_a"]
            c.execute("UPDATE memories SET status='historical', valid_to=? WHERE id=?", (now_iso(),other))
            c.execute("UPDATE memories SET status='current', valid_to=NULL WHERE id=?", (chosen_memory_id,))
            resolution="resolved_selected"
        else:
            c.execute("UPDATE memories SET status='conflicting' WHERE id IN (?,?)",(row["memory_a"],row["memory_b"]))
            resolution="kept_unresolved"
        c.execute("UPDATE conflicts SET resolution=? WHERE id=?", (resolution,conflict_id))
    audit(chosen_memory_id, 'CONFLICT_RESOLVED' if resolution == 'resolved_selected' else 'CONFLICT_RETAINED',
          f'Conflict #{conflict_id}: {resolution}; action={action}.')


def update_memory(memory_id, subject, attribute, value, context, source, source_type,
                  reliability, confidence, valid_from, notes):
    subject = subject.strip()
    attribute = attribute.strip()
    value = value.strip()
    if not subject or not attribute or not value:
        raise ValueError("Subject, attribute and value are required.")
    try:
        datetime.strptime(valid_from, "%Y-%m-%d")
    except (TypeError, ValueError):
        raise ValueError("Valid from must be a valid date in YYYY-MM-DD format.")

    matches = find_conflict(subject, attribute, value, context, exclude_id=memory_id)
    has_contradiction = any(kind == "contradiction" for _, kind in matches)

    with conn() as c:
        old = c.execute("SELECT status FROM memories WHERE id=?", (memory_id,)).fetchone()
        if old is None:
            raise ValueError(f"Memory M{memory_id} was not found.")

        new_status = "conflicting" if has_contradiction else (
            "historical" if old["status"] == "historical" else "current"
        )
        c.execute("""
            UPDATE memories
            SET subject=?, attribute=?, value=?, context=?, source=?, source_type=?,
                reliability=?, confidence=?, valid_from=?, notes=?, status=?
            WHERE id=?
        """, (subject, attribute, value, context, source, source_type,
              float(reliability), float(confidence), valid_from, notes, new_status, memory_id))

        for other, kind in matches:
            if kind == "duplicate":
                c.execute(
                    "UPDATE memories SET confidence=MIN(1.0, confidence+0.05) WHERE id=?",
                    (other["id"],)
                )
            elif kind == "contradiction":
                a, b = sorted((int(other["id"]), int(memory_id)))
                c.execute("""
                    INSERT OR IGNORE INTO conflicts
                    (memory_a, memory_b, conflict_type, resolution, explanation, created_at)
                    VALUES(?,?,?,?,?,?)
                """, (a, b, "same subject + attribute + context", "needs_review",
                      "Different values were reported for the same fact and context.", now_iso()))
    audit(memory_id, 'MEMORY_UPDATED', f'Updated to {subject}.{attribute}={value}; source={source}; valid_from={valid_from}.')
    saved = next((m for m in all_memories() if int(m['id']) == int(memory_id)), None)
    if saved: semantic_index.upsert(saved)
    return matches

def seed_demo():
    if all_memories(): return
    examples=[
        ("Backend","runtime","Python 3.10","Production backend","Architecture document","document",0.95,0.95,"2026-01-10","Initial deployment"),
        ("Backend","runtime","Python 3.12","Production backend","Migration release note","document",0.98,0.97,"2026-02-15","Migration announcement"),
        ("Backend","runtime","Python 3.11","Production backend","Team chat","chat",0.65,0.70,"2026-03-02","Unverified later report"),
        ("Asha","work_location","Pune","Employment","HR profile","record",0.95,0.95,"2026-01-01","Primary office"),
        ("Asha","work_location","Mumbai","Business travel","Travel calendar","calendar",0.90,0.90,"2026-03-01","Temporary trip; different context"),
        ("Support bot","model","GPT-4.1","Staging environment","Deployment log","system",0.98,0.98,"2026-03-05","Staging deployment")
    ]
    for x in examples:
        add_memory(*x)

def retrieve(query, limit=8):
    rows=all_memories()
    terms=set(re.findall(r"\w+",normalize(query)))
    semantic_scores = semantic_index.search(query, limit=max(limit * 3, 20))
    scored=[]
    for m in rows:
        blob=normalize(" ".join(str(m[k]) for k in ["subject","attribute","value","context","source","notes"]))
        mt=set(re.findall(r"\w+",blob))
        overlap=len(terms & mt)/(len(terms) or 1)
        phrase=SequenceMatcher(None,normalize(query),blob).ratio()
        lexical=overlap*0.75 + phrase*0.25
        semantic=semantic_scores.get(int(m['id']), 0.0)
        score=(0.55*semantic + 0.45*lexical) if semantic_scores else lexical
        if score>0.015: scored.append((score,m))
    return [dict(score=round(s,3), search_mode='hybrid' if semantic_scores else 'lexical fallback', **m)
            for s,m in sorted(scored,key=lambda x:x[0],reverse=True)[:limit]]

def make_graph(rows):
    g=nx.Graph()
    for m in rows:
        entity=m["subject"]
        mem=f'M{m["id"]}: {m["attribute"]}={m["value"]}'
        g.add_node(entity,kind="entity")
        g.add_node(mem,kind=m["status"])
        g.add_edge(entity,mem,relation="has memory")
    for f in get_conflicts():
        a=f'M{f["memory_a"]}: {f["attribute"]}={f["value_a"]}'
        b=f'M{f["memory_b"]}: {f["attribute"]}={f["value_b"]}'
        if a in g and b in g: g.add_edge(a,b,relation="conflicts")
    return g

def graph_figure(g):
    if not g.nodes: return None
    pos=nx.spring_layout(g,seed=8,k=0.8)
    edge_x=[]; edge_y=[]
    for a,b in g.edges():
        x0,y0=pos[a]; x1,y1=pos[b]
        edge_x += [x0,x1,None]; edge_y += [y0,y1,None]
    edge=go.Scatter(x=edge_x,y=edge_y,mode="lines",line=dict(width=1,color="#64748b"),hoverinfo="none")
    xs=[];ys=[];labels=[];colors=[];sizes=[]
    for n,d in g.nodes(data=True):
        x,y=pos[n]; xs.append(x);ys.append(y);labels.append(n)
        colors.append("#2563eb" if d.get("kind")=="entity" else "#16a34a" if d.get("kind")=="current" else "#f59e0b")
        sizes.append(22 if d.get("kind")=="entity" else 15)
    nodes=go.Scatter(x=xs,y=ys,mode="markers+text",text=labels,textposition="bottom center",
                     marker=dict(size=sizes,color=colors,line=dict(width=1,color="white")),
                     hovertext=labels,hoverinfo="text")
    fig=go.Figure([edge,nodes])
    fig.update_layout(height=550,showlegend=False,margin=dict(l=10,r=10,t=10,b=10),
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(visible=False),yaxis=dict(visible=False))
    return fig

# ---------- UI ----------
st.markdown("""
<style>
.block-container{padding-top:1.6rem;max-width:1450px}
.hero{padding:1.3rem 1.5rem;border:1px solid #334155;border-radius:18px;background:linear-gradient(120deg,#101827,#172554);margin-bottom:1rem}
.hero h1{margin:0;color:#f8fafc;font-size:2.2rem}
.hero p{color:#cbd5e1;margin:.35rem 0 0}
.small-muted{color:#94a3b8;font-size:.85rem}
</style>
<div class="hero">
<h1>🧠 MemoryMesh</h1>
<p>Conflict-aware long-term AI memory · SNH'26 · SNH-AI-03</p>
</div>
""",unsafe_allow_html=True)

with st.sidebar:
    st.title("MemoryMesh")
    st.caption("SNH'26 · AI Track")
    page=st.radio("Workspace",["Overview","Add Memory","Memory Explorer","Conflict Center","Ask Memory","About & Demo"])
    st.divider()
    if st.button("Load demo dataset",use_container_width=True):
        seed_demo()
        st.success("Demo memories loaded.")
    if st.button("Reset all data",use_container_width=True):
        with conn() as c:
            c.execute("DELETE FROM conflicts"); c.execute("DELETE FROM memories")
            c.execute("DELETE FROM audit_log"); c.execute("DELETE FROM memory_evidence")
        semantic_index.rebuild([])
        st.success("Database cleared.")
        st.rerun()
    st.caption("Data is stored locally in memorymesh.db")

rows=all_memories()
if semantic_index.collection:
    try:
        indexed_ids = set(semantic_index.collection.get().get("ids", []))
        database_ids = {str(m["id"]) for m in rows}
        if indexed_ids != database_ids:
            semantic_index.rebuild(rows)
    except Exception:
        semantic_index.rebuild(rows)
conflicts=get_conflicts()
current=[m for m in rows if m["status"]=="current"]
historical=[m for m in rows if m["status"]=="historical"]
unresolved=[f for f in conflicts if f["resolution"]=="needs_review"]

if page=="Overview":
    st.subheader("Memory intelligence at a glance")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Total memories",len(rows))
    c2.metric("Current memories",len(current))
    c3.metric("Historical",len(historical))
    c4.metric("Unresolved conflicts",len(unresolved))
    left,right=st.columns([1.35,1])
    with left:
        st.markdown("#### Recent memory activity")
        if rows:
            df=pd.DataFrame(rows)[["id","subject","attribute","value","context","status","created_at"]].head(8)
            st.dataframe(df,use_container_width=True,hide_index=True)
        else:
            st.info("No memories yet. Add a memory or load the demo dataset.")
    with right:
        st.markdown("#### Memory status")
        status_counts=pd.Series([m["status"] for m in rows]).value_counts()
        if len(status_counts):
            st.bar_chart(status_counts)
        else: st.caption("Status chart will appear after adding memories.")
    st.markdown("#### How MemoryMesh works")
    st.markdown("**Ingest → Normalize → Match entity/context → Detect conflict → Track time & source → Retrieve with context**")
    st.info("A conflict is not silently overwritten. The system flags competing facts and lets a reviewer decide which record is current.")

elif page=="Add Memory":
    st.subheader("Add a new memory")
    st.write("Enter a statement. The lightweight extractor suggests fields; review them before saving.")
    statement=st.text_area("Natural-language statement",placeholder="Example: Our production backend currently uses Python 3.12.",height=90)
    if st.button("Suggest fields"):
        if statement.strip():
            ai_fields = extract_with_ai(statement)
            if ai_fields:
                s,a,v = ai_fields['subject'], ai_fields['attribute'], ai_fields['value']
                st.session_state.suggested=(s,a,v)
                st.session_state.suggested_context=ai_fields.get('context','')
                st.session_state.extraction_mode='OpenAI structured extraction'
            else:
                s,a,v=extract_fields(statement)
                st.session_state.suggested=(s,a,v)
                st.session_state.suggested_context=''
                st.session_state.extraction_mode='Rule-based fallback'
            st.info(f"Extraction: {st.session_state.extraction_mode}")
        else: st.warning("Enter a statement first.")
    suggested=st.session_state.get("suggested",("","",""))
    with st.form("memory_form"):
        col1,col2=st.columns(2)
        with col1:
            subject=st.text_input("Subject / entity",value=suggested[0])
            attribute=st.text_input("Attribute",value=suggested[1])
            value=st.text_input("Value",value=suggested[2])
            context=st.text_input("Context",value=st.session_state.get("suggested_context", ""),placeholder="e.g. Production backend")
        with col2:
            source=st.text_input("Source name",value="User input")
            source_type=st.selectbox("Source type",["user","document","chat","calendar","system","record","other"])
            valid_from=st.date_input("Valid from",value=datetime.now().date()).isoformat()
            reliability=st.slider("Source reliability",0.0,1.0,0.80,0.05)
            confidence=st.slider("Extraction confidence",0.0,1.0,0.80,0.05)
        notes=st.text_input("Notes (optional)")
        submitted=st.form_submit_button("Save memory",type="primary")
        if submitted:
            try:
                mid,matches=add_memory(subject,attribute,value,context,source,source_type,reliability,confidence,valid_from,notes,statement)
                st.success(f"Memory M{mid} saved.")
                if matches:
                    for old,k in matches:
                        if k=="duplicate": st.info(f"Possible duplicate of M{old['id']}. Confidence was increased.")
                        else: st.warning(f"Potential contradiction with M{old['id']} ({old['value']}). It has been flagged for review.")
                st.session_state.suggested=("","","")
            except Exception as e: st.error(str(e))

elif page=="Memory Explorer":
    st.subheader("Memory Explorer")
    q=st.text_input("Filter by subject, value, source or context")
    status=st.multiselect("Status",["current","historical","conflicting"],default=["current","historical","conflicting"])
    filtered=[m for m in rows if m["status"] in status and (not q or normalize(q) in normalize(" ".join(str(m[k]) for k in ["subject","attribute","value","context","source"])))]
    if filtered:
        st.dataframe(pd.DataFrame(filtered)[["id","subject","attribute","value","context","source","reliability","confidence","valid_from","valid_to","status"]],use_container_width=True,hide_index=True)

        st.markdown("#### Evidence & provenance")
        evidence_id = st.selectbox("Select memory for evidence", [int(m['id']) for m in filtered], key="evidence_memory_id")
        with st.form("add_evidence_form"):
            ev_source = st.text_input("Additional evidence source", placeholder="e.g. Release note URL or document name")
            ev_type = st.selectbox("Evidence type", ["document", "system", "chat", "calendar", "record", "user", "other"], key="ev_type")
            ev_rel = st.slider("Evidence reliability", 0.0, 1.0, 0.85, 0.05, key="ev_rel")
            ev_note = st.text_input("Evidence note", placeholder="What does this source support?")
            if st.form_submit_button("Attach evidence"):
                try:
                    add_evidence(evidence_id, ev_source, ev_type, ev_rel, ev_note)
                    st.success("Evidence attached and audit logged.")
                    st.rerun()
                except Exception as e: st.error(str(e))
        with conn() as c:
            evidence_rows = [dict(r) for r in c.execute("SELECT * FROM memory_evidence WHERE memory_id=? ORDER BY created_at DESC", (evidence_id,)).fetchall()]
        if evidence_rows: st.dataframe(pd.DataFrame(evidence_rows), use_container_width=True, hide_index=True)
        else: st.caption("No additional evidence attached yet.")

        st.markdown("#### Edit an existing memory")
        editable_ids = [int(m["id"]) for m in filtered]
        selected_id = st.selectbox(
            "Select memory ID to edit",
            editable_ids,
            format_func=lambda mid: f"M{mid} — {next(m['subject'] for m in filtered if int(m['id']) == mid)}"
        )
        selected_memory = next(m for m in filtered if int(m["id"]) == selected_id)

        with st.form(f"edit_memory_form_{selected_id}"):
            edit_col1, edit_col2 = st.columns(2)
            with edit_col1:
                edit_subject = st.text_input("Subject / entity", value=selected_memory["subject"])
                edit_attribute = st.text_input("Attribute", value=selected_memory["attribute"])
                edit_value = st.text_input("Value", value=selected_memory["value"])
                edit_context = st.text_input("Context", value=selected_memory["context"] or "")
            with edit_col2:
                edit_source = st.text_input("Source name", value=selected_memory["source"] or "")
                source_types = ["user","document","chat","calendar","system","record","other"]
                current_source_type = selected_memory["source_type"]
                source_type_index = source_types.index(current_source_type) if current_source_type in source_types else 0
                edit_source_type = st.selectbox("Source type", source_types, index=source_type_index)
                edit_valid_from = st.text_input("Valid from (YYYY-MM-DD)", value=selected_memory["valid_from"])
                edit_reliability = st.slider("Source reliability", 0.0, 1.0,
                                             float(selected_memory["reliability"]), 0.05, key=f"edit_rel_{selected_id}")
                edit_confidence = st.slider("Extraction confidence", 0.0, 1.0,
                                            float(selected_memory["confidence"]), 0.05, key=f"edit_conf_{selected_id}")
            edit_notes = st.text_input("Notes (optional)", value=selected_memory["notes"] or "")
            update_submitted = st.form_submit_button("Update Memory", type="primary")
            if update_submitted:
                try:
                    edit_matches = update_memory(
                        selected_id, edit_subject, edit_attribute, edit_value, edit_context,
                        edit_source, edit_source_type, edit_reliability, edit_confidence,
                        edit_valid_from, edit_notes
                    )
                    st.success(f"Memory M{selected_id} updated successfully.")
                    for other, kind in edit_matches:
                        if kind == "duplicate":
                            st.info(f"Matching duplicate found: M{other['id']}. Its confidence was increased.")
                        else:
                            st.warning(f"Potential contradiction with M{other['id']} ({other['value']}). Review it in Conflict Center.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

        st.markdown("#### Memory relationship graph")
        fig=graph_figure(make_graph(filtered))
        if fig: st.plotly_chart(fig,use_container_width=True)
    else: st.info("No matching memories.")

elif page=="Conflict Center":
    st.subheader("Conflict Center")
    st.write("Review competing claims. MemoryMesh preserves both records until a reviewer resolves the conflict.")
    if not conflicts: st.success("No conflicts detected yet. Add different values for the same subject, attribute and context.")
    for f in conflicts:
        with st.container(border=True):
            st.markdown(f"**Conflict #{f['id']} · {f['subject']} / {f['attribute']}**")
            a,b=st.columns(2)
            with a:
                st.markdown(f"**M{f['memory_a']} — {f['value_a']}**")
                st.caption(f"Source: {f['source_a']}")
            with b:
                st.markdown(f"**M{f['memory_b']} — {f['value_b']}**")
                st.caption(f"Source: {f['source_b']}")
            st.caption(f"Resolution status: {f['resolution']}")
            if f["resolution"]=="needs_review":
                choice=st.radio("Select the record to mark current", [f["memory_a"],f["memory_b"]],format_func=lambda x:f"M{x}",horizontal=True,key=f"choice{f['id']}")
                if st.button("Mark selected as current",key=f"resolve{f['id']}"):
                    resolve_conflict(f["id"],choice,"Mark selected as current")
                    st.success("Conflict resolved. The other record is now historical.")
                    st.rerun()
                if st.button("Keep both flagged",key=f"keep{f['id']}"):
                    resolve_conflict(f["id"],choice,"Keep both")
                    st.rerun()

elif page=="Ask Memory":
    st.subheader("Ask your memory")
    st.write("Searches stored facts using ChromaDB semantic similarity combined with lexical matching. SQLite remains the source of truth.")
    query=st.text_input("Ask a question",placeholder="What runtime does the backend use?")
    if st.button("Search memories",type="primary") and query.strip():
        results=retrieve(query)
        if not results: st.warning("No matching evidence found.")
        else:
            st.markdown("#### Retrieved evidence")
            for r in results:
                with st.container(border=True):
                    st.markdown(f"**{r['subject']} — {r['attribute']}: {r['value']}**")
                    st.caption(f"Status: {r['status']} · Context: {r['context'] or 'General'} · Source: {r['source']} · Match score: {r['score']} · {r.get('search_mode','lexical')}")
            relevant=[r for r in results if r["score"]>=0.15]
            if any(r["status"]=="conflicting" for r in relevant) or len(set(normalize(r["value"]) for r in relevant if r["status"]=="current"))>1:
                st.warning("The retrieved evidence may contain conflicting claims. Review the Conflict Center before treating one value as authoritative.")
            else:
                st.info("Answer should be grounded in the evidence above. Check validity dates and source reliability before acting.")
    st.caption("Hybrid retrieval uses ChromaDB when available and automatically falls back to lexical matching otherwise.")

elif page=="About & Demo":
    st.subheader("Project information")
    st.markdown("#### Memory audit trail")
    with conn() as c:
        audit_rows = [dict(r) for r in c.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT 100").fetchall()]
    if audit_rows: st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
    else: st.caption("Audit events will appear as memories are added, edited or evidence is attached.")
    st.markdown("#### Semantic index")
    if semantic_index.collection:
        st.success(f"ChromaDB available · {semantic_index.collection.count()} indexed memories")
    else:
        st.warning("ChromaDB unavailable. Search will use the built-in lexical fallback. Install requirements and restart to enable semantic search.")
    if st.button("Rebuild semantic index"):
        ok = semantic_index.rebuild(all_memories())
        st.success("Semantic index rebuilt from SQLite.") if ok else st.error("Could not rebuild ChromaDB index; lexical search remains available.")

    st.markdown("""
**Problem statement:** SNH-AI-03 — MemoryMesh: Conflict-Aware Long-Term AI Memory.

**Core capabilities**
- Temporal validity: records when a memory was reported and allows older records to be marked historical.
- Provenance: stores source name, source type and reliability.
- Conflict detection: flags different values for the same subject, attribute and context.
- Context-aware matching: different contexts can coexist (for example, office location versus business travel).
- Memory graph: displays entity-to-memory links and detected conflicts.
- Retrieval: returns relevant stored evidence with status and source metadata.

**Design principle:** MemoryMesh does not silently decide that the newest statement is true. It preserves conflicting claims and asks for review. A human can mark one claim current, moving the other to historical status.

**Limitations:** This hackathon MVP uses optional OpenAI structured extraction with a rule-based fallback and ChromaDB semantic retrieval with lexical fallback. It does not guarantee factual verification or fully automated reasoning. Human review remains important.
""")
    st.markdown("#### Suggested live demo")
    st.markdown("""
1. Click **Load demo dataset** in the sidebar.
2. Open **Memory Explorer** and show current, historical and conflicting facts.
3. Open **Conflict Center** and resolve the Python runtime conflict.
4. Open **Ask Memory** and search for `backend runtime`.
5. Add a new memory with the same subject/attribute/context but a different value to trigger a new conflict.
6. Explain why the system preserves provenance and history rather than overwriting facts.
""")
    st.warning("Before submission, test the app on the same machine and confirm the official hackathon rules for allowed frameworks, external APIs, and AI-assisted development.")

st.divider()
st.markdown("<div class='small-muted'>MemoryMesh · SNH'26 · Local-first demonstration prototype</div>",unsafe_allow_html=True)
