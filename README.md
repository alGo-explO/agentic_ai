# Agentic AI Assessment Design Assistant (Milestone 2)

🚀 **Live app**: [https://algo-explo-agentic-ai-app-gw76vv.streamlit.app/](https://algo-explo-agentic-ai-app-gw76vv.streamlit.app/)

An agentic assessment design assistant built with **LangGraph**, **ChromaDB**, **Groq**, and **Streamlit** (implementing **Milestone 2** of `Project 12_AI_ML.pdf`). It analyzes assessment design queries, retrieves pedagogical guidelines via RAG, generates structured and citation-backed improvement recommendations, and runs a lightweight grounding/citation audit.

> [!NOTE]
> This repository intentionally implements **Milestone 2 only** (agentic reasoning + RAG + heuristic analytics + grounding evaluation) and does not include Milestone 1 classical ML difficulty prediction models.

---

## Features

- **4-Stage LangGraph Workflow**: Explicit `AgentState` pipeline executing `analyze → retrieve → recommend → evaluate`.
- **ChromaDB RAG with Auto-Seeding**: Automatically seeds `rag_seed/pedagogy_guidelines.md` into a persistent local Chroma collection (`.chroma/`, cosine similarity) on first run, and supports adding custom institutional policy text from the UI.
- **Offline-Safe Embeddings Fallback**: Uses `all-MiniLM-L6-v2` via `sentence-transformers`, with an automatic deterministic 384-dimensional SHA-256 token-hashing fallback (`HashEmbeddingFunction`) if model weights cannot be downloaded.
- **Structured & Validated Recommendations**: Uses Groq production models (`openai/gpt-oss-120b` default/fallback, `openai/gpt-oss-20b` selectable in the sidebar) to output strict JSON validated against Pydantic v2 schemas (`AssessmentReportModel`), complete with JSON extraction and LLM-assisted JSON repair.
- **Grounding & Citation Self-Audit**: Computes deterministic recommendation citation coverage percentages and performs a low-temperature LLM audit to flag unsupported claims and rate overall groundedness (`low` / `medium` / `high`).
- **JSON Report Export**: Download the complete run metadata, inputs, structured recommendations, references, and grounding evaluation as `assessment_report.json`.

---

## Architecture

The application compiles a sequential LangGraph `StateGraph` over `AgentState` in `app.py`:

```mermaid
flowchart TD
  UI["Streamlit UI (Run / RAG / About)"] -->|"query + optional course_context"| A["1. analyze (node_analyze)<br/>Heuristic stats & item flags"]
  A --> R["2. retrieve (node_retrieve)<br/>ChromaDB cosine search (top k=8)"]
  R --> REC["3. recommend (node_recommend)<br/>Groq LLM + JSON repair + Pydantic validation"]
  REC --> EV["4. evaluate (node_grounding_check)<br/>Citation coverage % + unsupported-claim audit"]
  EV --> OUT["Structured Report UI & JSON Export"]
```

### Workflow Stages

1. **`analyze` (`node_analyze`)**: Runs `_analyze_performance()` over `performance_rows` to compute difficulty proxies (`correct_rate` or `avg_score / max_marks`), discrimination proxies (`high_group_avg - low_group_avg`), difficulty buckets (`hard` < 0.3, `medium` 0.3–0.8, `easy` > 0.8), heuristic flags (`low_discrimination` < 0.05, `extreme_difficulty` < 0.2 or > 0.9), and `common_wrong` learning-gap signals.
   - *Note*: The current Streamlit **Run** tab accepts `query` and `course_context` (passing `performance_rows=[]` by default); item-level performance row analysis is built into the graph state and helper functions for programmatic use or future UI inputs.
2. **`retrieve` (`node_retrieve`)**: Connects to `.chroma/` (collection `pedagogy_guidelines`), seeds `rag_seed/pedagogy_guidelines.md` by `## ` heading chunks if empty, and retrieves the top `8` chunks labeled `[R1]`–`[R8]`.
3. **`recommend` (`node_recommend`)**: Prompts the selected Groq model (`temperature=0.2`) to produce strict JSON matching `AssessmentReportModel`:
   - `summary.assessment_quality_and_difficulty_summary`
   - `gaps` (identified learning gaps)
   - `recommendations` (`recommendation`, `rationale`, `citations`)
   - `refs` (cited reference IDs)
   - `disclaimer` (educational use, bias, and instructor-review notice)
4. **`evaluate` (`node_grounding_check`)**: Audits the generated report against the retrieved `[R1]`–`[R8]` chunks (`temperature=0.1`), producing `citation_coverage.recommendations_with_citations_pct`, `unsupported_claims`, `overall_groundedness`, and audit `notes`.

---

## Tech Stack

| Component | Technology | Details |
| :--- | :--- | :--- |
| **UI & Hosting** | Streamlit (`>=1.36.0`) | 3-tab interface (`Run`, `RAG`, `About`) + sidebar model selector |
| **Agent Framework** | LangGraph (`>=0.2.0`) | `StateGraph` orchestrating `AgentState` |
| **LLM Provider** | Groq (`>=0.9.0`) | `openai/gpt-oss-120b` (default/fallback), `openai/gpt-oss-20b` |
| **Vector Database** | ChromaDB (`>=1.0.0`) | `PersistentClient` at `.chroma/` (`hnsw:space: cosine`) |
| **Embeddings** | SentenceTransformers (`>=3.0.0`) | `all-MiniLM-L6-v2` with `HashEmbeddingFunction` fallback |
| **Validation & Env** | Pydantic (`>=2.7.0`), `python-dotenv` | Strict report schema coercion & `.env` support |
| **Python Runtime** | Python `3.12` | Pinned in `runtime.txt` |

---

## Project Structure

```text
.
├── app.py                           # Streamlit UI, LangGraph workflow, Chroma RAG, Groq client, schemas
├── rag_seed/
│   └── pedagogy_guidelines.md       # Built-in seed corpus (8 pedagogical guideline sections)
├── requirements.txt                 # Python dependencies
├── runtime.txt                      # Python runtime pin (python-3.12) for Streamlit Cloud
├── .streamlit/
│   ├── config.toml                  # Streamlit server/browser settings (headless, CORS, telemetry off)
│   └── secrets.toml.example         # Template for local GROQ_API_KEY secret
├── .devcontainer/
│   └── devcontainer.json            # VS Code Dev Container / GitHub Codespaces configuration
└── README.md
```

---

## Run Locally

### 1. Clone and create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure `GROQ_API_KEY`

The app resolves `GROQ_API_KEY` in the following order:
1. Streamlit secrets (`st.secrets["GROQ_API_KEY"]`)
2. Environment variable (`GROQ_API_KEY`, including values loaded from `.env`)

Choose **one** of the options below:

- **Option A — Shell environment variable**:
  ```bash
  export GROQ_API_KEY="your_groq_api_key_here"
  ```
- **Option B — `.env` file** (gitignored):
  ```bash
  echo 'GROQ_API_KEY="your_groq_api_key_here"' > .env
  ```
- **Option C — Streamlit secrets file** (gitignored):
  ```bash
  cp .streamlit/secrets.toml.example .streamlit/secrets.toml
  # Edit .streamlit/secrets.toml and replace "your_groq_api_key_here"
  ```

### 3. Start the Streamlit app

```bash
streamlit run app.py
```

### Optional: VS Code Dev Container / GitHub Codespaces

A `.devcontainer/devcontainer.json` configuration is included (Python 3.11 base image). It automatically installs `requirements.txt`, forwards port `8501`, and launches `streamlit run app.py`.

---

## Using the App

1. **Select a model** in the left sidebar (`openai/gpt-oss-120b` or `openai/gpt-oss-20b`).
2. **Run tab**:
   - Enter an **Assessment design query** (e.g., question text, improvement goals, or common student misconceptions).
   - Optionally provide **Course context** (course name, topic, academic level, allowed tools).
   - Click **Generate report** to view:
     - **Assessment quality & difficulty** summary
     - **Learning gaps** identified by the assistant
     - **Recommendations** with rationale and `[R#]` citations
     - **References** (with expandable retrieved chunks and cosine distances)
     - **Disclaimer**, **Evaluation (grounding report)**, **Raw structured JSON**, and a **Download report JSON** button (`assessment_report.json`)
3. **RAG tab**:
   - View the local Chroma storage path (`.chroma/`).
   - Click **Initialize / seed guidelines corpus** to load `rag_seed/pedagogy_guidelines.md` (covering learning outcomes, Bloom-style cognitive levels, item writing, difficulty vs. discrimination, rubrics, fairness/accessibility, feedback, and academic integrity).
   - Paste custom departmental policies or rubric standards under **Add extra guidelines text to Chroma** (split on blank lines into paragraphs of 40+ characters).
4. **About tab**:
   - View the built-in Mermaid architecture diagram and Milestone 2 input–output specification.

---

## Deployment (Streamlit Community Cloud)

- **Secrets**: Never commit `.env` or `.streamlit/secrets.toml`. On Streamlit Community Cloud, set `GROQ_API_KEY` under **App settings → Secrets** (without a `[secrets]` wrapper):
  ```toml
  GROQ_API_KEY = "your_groq_api_key_here"
  ```
  On other hosting platforms, set `GROQ_API_KEY` as a standard environment variable.
- **Python Version**: Keep `runtime.txt` (`python-3.12`). Newer default runtimes (such as Python 3.14) can cause `chromadb` / `protobuf` import errors.
- **Ephemeral Storage**: On Streamlit Community Cloud, the filesystem is ephemeral. The seed corpus in `rag_seed/pedagogy_guidelines.md` is re-indexed automatically on cold starts, whereas custom text added through the **RAG** tab does not persist across app restarts.
