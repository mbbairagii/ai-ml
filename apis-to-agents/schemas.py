from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class TicketExtraction(BaseModel):

    model_config = ConfigDict(
        extra="forbid", #rejects unexpected fields.
        strict=True
    )

    category: Literal[
        "PAYMENT",
        "AUTHENTICATION",
        "TECHNICAL",
        "FEATURE_REQUEST",
        "OTHER"
    ]

    priority: Literal["LOW", "MEDIUM", "HIGH"]

    summary: str

    amount: float | None = Field(
        default=None,
        ge=0
    )

    order_id: str | None = None

    requires_human: bool