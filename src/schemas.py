from typing import List, Optional
from pydantic import BaseModel, Field


class ConflictingPolicy(BaseModel):
    """Details of a single internal policy that conflicts with the regulation."""
    policy_id: str = Field(
        ...,
        description="Unique identifier of the conflicting policy (e.g., 'policy_001')"
    )
    reason: str = Field(
        ...,
        description="Detailed explanation of how and why the policy conflicts with or violates the regulation"
    )


class ComplianceReport(BaseModel):
    """Final structured verification report for compliance checking."""
    target_regulation: str = Field(
        ...,
        description="The ID of the target regulation evaluated (e.g., 'REG_2026_PR_COMPLIANCE')"
    )
    conflict_detected: bool = Field(
        ...,
        description="Boolean flag indicating whether any policy violates or contradicts the target regulation"
    )
    conflicting_policies: List[ConflictingPolicy] = Field(
        default_factory=list,
        description="List of internal policies identified as conflicting with the regulation"
    )
    recommended_action: str = Field(
        ...,
        description="Actionable recommendation on how to remediate the identified conflicts or update company policies"
    )
    trace_id: Optional[str] = Field(
        default="PENDING_TRACE_ID",
        description="Observability platform trace ID (e.g. LangSmith Run ID) associated with this analysis"
    )