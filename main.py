
import os
import json
from dotenv import load_dotenv
from typing import Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from src.vector_store import setup_policy_vector_store, get_policy_retriever
from src.graph import create_compliance_chain

load_dotenv()

POLICIES = [
    {
        "id": "policy_001",
        "section": "Corporate Communications",
        "text": "Employees are encouraged to share general project milestones and team updates on public social media platforms like LinkedIn and X (formerly Twitter), provided that specific client names, proprietary code snippets, or internal revenue figures are strictly omitted."
    },
    {
        "id": "policy_002",
        "section": "Data Security & Sharing",
        "text": "All internal source code must be hosted on enterprise Git repositories. Sharing anonymized architecture diagrams for educational purposes or tech blogs is permissible only after a peer review by a Senior Engineer."
    },
    {
        "id": "policy_003",
        "section": "Vendor Management",
        "text": "Procurement of third-party SaaS tools under $5,000 annually can be approved directly by Department Heads without requiring a formal review from the legal or information security teams."
    }
]

REGULATION_RULE_A = {
    "id": "REG_2026_PR_COMPLIANCE",
    "mandate": "To mitigate insider trading and reputational risk, all external public communications, social media updates, or technical publications regarding active company projects must receive explicit, documented pre-approval from the PR Compliance Committee prior to publication."
}

REGULATION_RULE_B = {
    "id": "REG_2026_SEC_VENDOR",
    "mandate": "All external software vendors, micro-services, and digital tools interacting with company data—regardless of contract value or tier—must undergo a mandatory automated security scanning and static analysis review by the central InfoSec team."
}


def validate_environment():
    """Validates required environment variables for LLM and LangSmith tracing."""
    llm_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not llm_key:
        raise ValueError(
            "No supported LLM API key found in environment variables. "
            "Please set GEMINI_API_KEY or GOOGLE_API_KEY in your .env file."
        )

    tracing_enabled = os.getenv("LANGSMITH_TRACING", "").lower() in ("true", "1")
    langsmith_key = os.getenv("LANGSMITH_API_KEY")

    if tracing_enabled and not langsmith_key:
        print("[WARNING] LANGSMITH_TRACING is enabled, but no LANGSMITH_API_KEY was found. LangSmith traces will not be logged.")
    elif not tracing_enabled:
        print("[INFO] LangSmith tracing is currently disabled. Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env to enable observability.")
    else:
        project_name = os.getenv("LANGSMITH_PROJECT", "default")
        print(f"[INFO] LangSmith observability enabled (Project: {project_name}).")


def get_llm():
    """Instantiates an available chat LLM based on environment variables."""
    validate_environment()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.0, google_api_key=api_key)

@traceable(name="compliance_audit")
def run_compliance_audit(target_regulation: Dict[str, str]) -> Dict[str, Any]:
    """
    Runs the complete compliance audit workflow for a given regulation.
    """
    print(f"\n--- Starting Audit for Regulation: {target_regulation['id']} ---")

    # 1. Initialize vector store & retriever
    print("Indexing company policies into in-memory vector store...")
    vector_store = setup_policy_vector_store(POLICIES)
    print("vector store created")
    retriever = get_policy_retriever(vector_store, k=2)

    # 2. Instantiate LLM & create 2-step audit chain
    llm = get_llm()
    chain = create_compliance_chain(retriever, llm)

    # 3. Execute chain
    print("Evaluating policies against regulation using LLM Auditor...")
    report = chain.invoke({
        "regulation_id": target_regulation["id"],
        "regulation_mandate": target_regulation["mandate"]
    })

    report_dict = report.model_dump()
    run_tree = get_current_run_tree()
    if run_tree is not None:
        report_dict["trace_id"] = str(run_tree.trace_id)

    return report_dict


if __name__ == "__main__":
    # Audit against Target Regulation Rule A
    report_output = run_compliance_audit(REGULATION_RULE_A)

    # Print Expected Structured Output JSON
    print("\n================ FINAL AUDIT VERIFICATION OUTPUT ================")
    print(json.dumps(report_output, indent=2))
    print("=================================================================")
