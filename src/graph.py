from typing import Dict, Any, List, TypedDict, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseChatModel
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END

from .schemas import ComplianceReport


SYSTEM_PROMPT = """You are a Senior Corporate Regulatory Compliance Auditor.
Your task is to analyze company policies against a newly introduced regulatory mandate and determine if any policy violates or contradicts the regulation.

Target Regulation ID: {regulation_id}
Mandate Description:
{regulation_mandate}

Retrieved Company Policies to Inspect:
{retrieved_policies}

Instructions:
1. Carefully compare each retrieved internal policy against the regulation mandate.
2. Determine if any policy conflicts with, violates, or contradicts the regulatory mandate (e.g. allowing something prohibited, or omitting a mandatory required approval step).
3. If a conflict is found:
   - Set 'conflict_detected' to true.
   - List each conflicting policy ID and explain precisely why it violates the mandate under 'conflicting_policies'.
   - Provide an actionable 'recommended_action' detailing how to amend the policy to reach full compliance.
4. If NO conflict is found:
   - Set 'conflict_detected' to false.
   - Leave 'conflicting_policies' empty.
   - Provide a confirmation note in 'recommended_action'.
"""


def format_docs(docs: List[Document]) -> str:
    """Formats retrieved Document objects into a clean string for the LLM context."""
    formatted = []
    for doc in docs:
        policy_id = doc.metadata.get("policy_id", "Unknown ID")
        section = doc.metadata.get("section", "General")
        formatted.append(f"--- Policy ID: {policy_id} (Section: {section}) ---\nText: {doc.page_content}")
    return "\n\n".join(formatted)


class ComplianceState(TypedDict):
    regulation_id: str
    regulation_mandate: str
    search_query: str
    retrieved_policies: List[Document]
    audit_report: Optional[ComplianceReport]
    retry_count: int


class CompiledGraphWrapper:
    """Wraps the compiled LangGraph to match the expected .invoke interface."""
    def __init__(self, graph):
        self.graph = graph

    def invoke(self, inputs: Dict[str, Any]) -> ComplianceReport:
        initial_state = {
            "regulation_id": inputs["regulation_id"],
            "regulation_mandate": inputs["regulation_mandate"],
            "search_query": "",
            "retrieved_policies": [],
            "audit_report": None,
            "retry_count": 0
        }
        final_state = self.graph.invoke(initial_state)
        return final_state["audit_report"]


def create_compliance_chain(retriever: Any, llm: BaseChatModel) -> CompiledGraphWrapper:
    """
    Creates a multi-step compliance evaluation graph using LangGraph.

    Args:
        retriever: Vector store retriever instance.
        llm: Instantiated chat model.

    Returns:
        CompiledGraphWrapper wrapping the compiled StateGraph.
    """

    # 1. Node to extract keywords/search queries from mandate
    def generate_query_node(state: ComplianceState) -> Dict[str, Any]:
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an assistant that extracts key search terms for retrieval. Extract 2-4 keywords or phrases (e.g. 'social media approval', 'external communication') from the given regulatory mandate to query a corporate policy database. Output ONLY the keywords separated by spaces. Do not add intro/outro or markdown."),
            ("human", "Extract keywords from: {mandate}")
        ])
        chain = prompt | llm
        response = chain.invoke({"mandate": state["regulation_mandate"]})
        
        # Handle string content or other structures returned by some models/chains
        if hasattr(response, "content"):
            content = response.content
        elif isinstance(response, dict):
            content = response.get("content", "")
        else:
            content = str(response)
            
        if isinstance(content, list):
            # Sometimes content is a list of dicts (e.g., in some multimodal formats)
            text_parts = []
            for part in content:
                if isinstance(part, dict) and "text" in part:
                    text_parts.append(part["text"])
                elif isinstance(part, str):
                    text_parts.append(part)
            query_text = " ".join(text_parts)
        else:
            query_text = str(content)
            
        query_text = query_text.strip()
        return {"search_query": query_text}

    # 2. Node to retrieve documents from vector store using extracted keywords
    def retrieve_policies_node(state: ComplianceState) -> Dict[str, Any]:
        query = state["search_query"]
        docs = retriever.invoke(query)
        return {"retrieved_policies": docs}

    # 3. Node to perform compliance audit and generate report
    def audit_node(state: ComplianceState) -> Dict[str, Any]:
        formatted_policies = format_docs(state["retrieved_policies"])
        structured_llm = llm.with_structured_output(ComplianceReport)
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "Audit the target regulation '{regulation_id}' against the company policies.")
        ])
        
        chain = prompt | structured_llm
        report = chain.invoke({
            "regulation_id": state["regulation_id"],
            "regulation_mandate": state["regulation_mandate"],
            "retrieved_policies": formatted_policies
        })
        return {"audit_report": report}

    # 4. Node to refine audit recommended action (if conflict found)
    def refine_report_node(state: ComplianceState) -> Dict[str, Any]:
        report = state["audit_report"]
        if not report or not report.conflict_detected:
            return {}

        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a senior compliance editor. Your job is to refine the recommended action of a compliance audit report to make it highly specific, actionable, and make sure it clearly references the exact conflicting policy ID and the regulation. Return the updated recommended action string only."),
            ("human", "Regulation Mandate: {regulation_mandate}\nConflicting Policy: {conflicting_policy}\nCurrent Recommendation: {current_recommendation}")
        ])
        
        chain = prompt | llm
        response = chain.invoke({
            "regulation_mandate": state["regulation_mandate"],
            "conflicting_policy": str(report.conflicting_policies),
            "current_recommendation": report.recommended_action
        })
        
        if hasattr(response, "content"):
            content = response.content
        elif isinstance(response, dict):
            content = response.get("content", "")
        else:
            content = str(response)
            
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict) and "text" in part:
                    text_parts.append(part["text"])
                elif isinstance(part, str):
                    text_parts.append(part)
            refined_rec = " ".join(text_parts)
        else:
            refined_rec = str(content)
            
        report.recommended_action = refined_rec.strip()
        return {"audit_report": report, "retry_count": state["retry_count"] + 1}

    # 5. Routing logic
    def should_refine(state: ComplianceState) -> str:
        report = state["audit_report"]
        if report and report.conflict_detected and state["retry_count"] < 1:
            return "refine"
        return "end"

    # Define Graph
    workflow = StateGraph(ComplianceState)

    # Add Nodes
    workflow.add_node("generate_query", generate_query_node)
    workflow.add_node("retrieve_policies", retrieve_policies_node)
    workflow.add_node("audit_policies", audit_node)
    workflow.add_node("refine_report", refine_report_node)

    # Set Entry Point
    workflow.set_entry_point("generate_query")

    # Add Edges
    workflow.add_edge("generate_query", "retrieve_policies")
    workflow.add_edge("retrieve_policies", "audit_policies")
    
    # Add Conditional Edges
    workflow.add_conditional_edges(
        "audit_policies",
        should_refine,
        {
            "refine": "refine_report",
            "end": END
        }
    )
    workflow.add_edge("refine_report", END)

    # Compile Graph
    compiled_graph = workflow.compile()
    
    return CompiledGraphWrapper(compiled_graph)
