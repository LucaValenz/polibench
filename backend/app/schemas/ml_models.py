"""
schemas/ml_models.py
=====================

    MLModelBase       campi condivisi tra Create e Public
         ├── MLModelCreate   quello che il CLIENT manda
         └── MLModelPublic   quello che l'API RITORNA

    MLModelUpdate     aggiornamento parziale di un MLModel esistente
    MLModelSummary    FUORI dalla gerarchia — versione ridotta per liste.

Principio UUID-first:
    Le response usano uuid come identificatore primario, mai _id MongoDB.
    created_by_user_uuid è UUID, non ObjectId.

Nota su hyperparams_schema:
    MLModel descrive lo schema degli iperparametri previsti dall'algoritmo
    (nome, tipo, descrizione, eventuale default opzionale e obbligatorietà),
    non i valori concreti di un singolo esperimento.
    I valori usati in ciascuna run appartengono a Experiment.training_config.
"""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.models.ml_models import HyperparamDefinition, HyperparamType


def _validate_hyperparams_schema(
    items: list[HyperparamDefinition],
) -> list[HyperparamDefinition]:
    seen: set[str] = set()
    validated: list[HyperparamDefinition] = []
    for item in items:
        clean_name = item.name.strip()
        if not clean_name:
            raise ValueError("Il nome di un iperparametro non può essere vuoto")
        if clean_name in seen:
            raise ValueError(f"Iperparametro duplicato nello schema: '{clean_name}'")
        seen.add(clean_name)

        default = item.default
        if default is not None:
            if item.type == HyperparamType.BOOL:
                if not isinstance(default, bool):
                    raise ValueError(
                        f"Default non valido per '{clean_name}': atteso bool"
                    )
            elif item.type == HyperparamType.INT:
                if isinstance(default, bool) or not isinstance(default, int):
                    raise ValueError(
                        f"Default non valido per '{clean_name}': atteso int"
                    )
            elif item.type == HyperparamType.FLOAT:
                if isinstance(default, bool) or not isinstance(default, (int, float)):
                    raise ValueError(
                        f"Default non valido per '{clean_name}': atteso float"
                    )
                default = float(default)
            elif item.type == HyperparamType.STRING:
                if not isinstance(default, str):
                    raise ValueError(
                        f"Default non valido per '{clean_name}': atteso string"
                    )

        clean_desc = item.description.strip() if item.description else None
        validated.append(
            HyperparamDefinition(
                name=clean_name,
                type=item.type,
                description=clean_desc or None,
                default=default,
                required=item.required,
            )
        )
    return validated


class MLModelBase(BaseModel):
    """Campi condivisi tra Create e Public."""

    name: str
    family: str | None = None
    paper_url: str | None = None
    implementation: str | None = None
    hyperparams_schema: list[HyperparamDefinition] = Field(default_factory=list)

    @field_validator("hyperparams_schema")
    @classmethod
    def validate_schema(
        cls, value: list[HyperparamDefinition]
    ) -> list[HyperparamDefinition]:
        return _validate_hyperparams_schema(value)


class MLModelCreate(MLModelBase):
    """
    Quello che il client manda per registrare un nuovo algoritmo.
    Il server calcola: uuid, created_at, created_by_user_uuid.
    """

    pass


class MLModelUpdate(BaseModel):
    """Aggiornamento parziale di un MLModel esistente."""

    family: str | None = None
    paper_url: str | None = None
    implementation: str | None = None
    hyperparams_schema: list[HyperparamDefinition] | None = None

    @field_validator("hyperparams_schema")
    @classmethod
    def validate_schema(
        cls, value: list[HyperparamDefinition] | None
    ) -> list[HyperparamDefinition] | None:
        if value is None:
            return None
        return _validate_hyperparams_schema(value)


class MLModelPublic(MLModelBase):
    """
    Risposta completa per un singolo MLModel.
    uuid è l'identificatore pubblico: niente _id MongoDB.
    """

    uuid: UUID
    created_by_user_uuid: UUID | None = None
    created_at: datetime


class MLModelSummary(BaseModel):
    """
    Versione compatta per liste e leaderboard.
    uuid è l'identificatore pubblico: niente _id MongoDB.
    """

    uuid: UUID
    name: str
    family: str | None = None
    paper_url: str | None = None
    hyperparams_count: int = 0
