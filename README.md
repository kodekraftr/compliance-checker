# Automated Compliance Checker Prototype

An end-to-end prototype for an automated corporate regulatory compliance checker. Built with **LangGraph**, **LangChain**, **Google Gemini**, and **LangSmith**, this application indexes company policies into a vector store, evaluates them against new regulatory mandates using an agentic workflow, traces runs via observability platforms, and returns structured JSON audit verification reports.

---

## 📌 Features

- **Vector Indexing**: In-memory policy vector search using `InMemoryVectorStore` and HuggingFace sentence embeddings (`all-MiniLM-L6-v2`).
- **Agentic Logic (LangGraph)**: Multi-step stateful graph architecture with:
  1. **Query Generation Node**: Extracts search keywords from regulatory mandates.
  2. **Policy Retrieval Node**: Fetches relevant internal policies.
  3. **Auditor Node**: Performs compliance audit using Pydantic structured output.
  4. **Conditional Refinement Node**: Refines remediation actions when policy violations are detected.
- **Observability**: Built-in tracing with **LangSmith** (`@traceable` decorator and run-tree `trace_id` capture).
- **Environment Validation**: Startup verification of API keys and tracing configurations.
- **Structured Verification**: Strict JSON response adhering to `ComplianceReport` Pydantic schema.

---

## 🏗 Workflow Architecture

```
                       ┌─────────────────────────┐
                       │  Target Regulation ID   │
                       │   & Mandate Description │
                       └────────────┬────────────┘
                                    │
                                    ▼
                      ┌──────────────────────────┐
                      │  generate_query (Node)   │
                      │  Extracts Search Terms   │
                      └─────────────┬────────────┘
                                    │
                                    ▼
                      ┌──────────────────────────┐
                      │ retrieve_policies (Node) │
                      │ Vector Similarity Search │
                      └─────────────┬────────────┘
                                    │
                                    ▼
                      ┌──────────────────────────┐
                      │   audit_policies (Node)  │
                      │ LLM Structured Audit     │
                      └─────────────┬────────────┘
                                    │
                                    ▼
                        / Conflict Detected? \
                       /                      \
                      <                        >
                       \                      /
                        \________  __________/
                                 │
                        YES      │      NO
          ┌──────────────────────┴──────────────────────┐
          │                                             │
          ▼                                             ▼
┌──────────────────────────┐                         ┌─────┐
│  refine_report (Node)    │                         │ END │
│  Refines Recommendation  │                         └─────┘
└───────────┬──────────────┘                            ▲
            │                                           │
            └───────────────────────────────────────────┘
```

---

## 📂 Project Structure

```text
compliance-checker/
├── main.py                # Entry point, datasets, env validation & orchestration
├── pyproject.toml         # UV package manager dependencies
├── requirements.txt       # Pip dependency specification
├── README.md              # Project documentation
├── .env                   # Environment variables (API keys)
└── src/
    ├── __init__.py        # Package initialization
    ├── schemas.py         # Pydantic schemas (ComplianceReport, ConflictingPolicy)
    ├── vector_store.py    # Vector store setup & HuggingFace embedding retriever
    └── graph.py           # LangGraph state machine & node logic
```

---

## 🛠 Quickstart Guide

### 1. Prerequisites
- **Python 3.10+** installed
- **Google Gemini API Key** (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)
- *(Optional)* **LangSmith API Key** for trace monitoring

### 2. Environment Setup

Create a `.env` file in the root directory:

```env
# Required: LLM API Key
GEMINI_API_KEY=your_gemini_api_key_here

# Optional: LangSmith Observability Tracing
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=compliance-checker
```

### 3. Installation

Install dependencies using `pip` or `uv`:

```bash
# Using pip
pip install -r requirements.txt

# Or using uv
uv sync
```

---

## 🚀 Running the Audit

To execute the compliance audit against target regulations:

```bash
python main.py
```

### Sample Verification Output

```json
================ FINAL AUDIT VERIFICATION OUTPUT ================
{
  "target_regulation": "REG_2026_PR_COMPLIANCE",
  "conflict_detected": true,
  "conflicting_policies": [
    {
      "policy_id": "policy_001",
      "reason": "Policy 001 allows employees to post general project updates freely without pre-approval as long as client names are omitted. This directly contradicts the new regulation REG_2026_PR_COMPLIANCE which mandates explicit, documented pre-approval from the PR Compliance Committee for all external public communications."
    }
  ],
  "recommended_action": "Update Policy 001 to mandate that all external public communications, social media updates, or project milestones receive documented pre-approval from the PR Compliance Committee prior to publication.",
  "trace_id": "4b6e80d4-1a3b-4c5d-9e8f-7a6b5c4d3e2f"
}
=================================================================
```

---

## 🔬 Observability & Tracing

The script connects with **LangSmith** for full execution tracing.

1. Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY=your_key` in `.env`.
2. When executed, `main.py` validates tracing configuration and outputs:
   ```text
   [INFO] LangSmith observability enabled (Project: compliance-checker).
   ```
3. Each output JSON includes a unique `trace_id` corresponding to the execution run in your LangSmith dashboard.

---

## 🧪 Testing & Verification

To verify component functionality:

```bash
# Verify environment & imports
python -c "from src.vector_store import get_default_embeddings; print(get_default_embeddings())"

# Execute audit pipeline
python main.py
```

---

## 📜 License

Distributed under the MIT License.
