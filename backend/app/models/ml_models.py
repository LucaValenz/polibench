from datetime import UTC, datetime
from enum import Enum
from typing import Annotated, Any
from uuid import UUID, uuid4

from beanie import Document, Indexed, PydanticObjectId
from pydantic import BaseModel, Field


class HyperparamType(str, Enum):
    INT = "int"
    FLOAT = "float"
    STRING = "string"
    BOOL = "bool"


class HyperparamDefinition(BaseModel):
    name: str
    type: HyperparamType = HyperparamType.STRING
    description: str | None = None
    default: int | float | str | bool | None = None
    required: bool = False


class MLModel(Document):
    uuid: Annotated[UUID, Indexed(unique=True)] = Field(default_factory=uuid4)
    name: Annotated[str, Indexed(unique=True)]
    family: str | None = None
    paper_url: str | None = None
    implementation: str | None = None
    hyperparams_schema: list[HyperparamDefinition] = Field(default_factory=list)
    # Legacy field kept only so pre-existing MongoDB documents deserialize safely.
    hyperparams: dict[str, Any] | None = None
    created_by_user_id: Annotated[PydanticObjectId | None, Indexed()] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    class Settings:
        name = "models"
