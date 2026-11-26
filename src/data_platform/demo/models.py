"""Inputs for the local presentation API, independent of library contracts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RunRequest(BaseModel):
    """Validated task inputs and provider settings accepted by the demo API."""

    model_config = ConfigDict(extra="forbid")
    task: Literal["segmentation", "claimify"]
    source: str = Field(default="", max_length=200_000)
    source_name: str = Field(default="article.md", max_length=200)
    method: Literal["counts", "tfidf", "semantic", "llm"] = "counts"
    detect_headings: bool = False
    generate_headings: bool = False
    decision_model: str = "typesafe:jev-latest"
    generation_model: str = "openai:gpt-6-luna"
    embedding_model: str | None = None
    local_files_only: bool = True
    local_model_path: str | None = None
    max_concurrency: int = Field(default=20, ge=1, le=20)
    question: str | None = None


class SaveRequest(BaseModel):
    """Optional destination directory for explicitly saving a completed demo run."""

    model_config = ConfigDict(extra="forbid")
    directory: str | None = Field(default=None, max_length=4096)
