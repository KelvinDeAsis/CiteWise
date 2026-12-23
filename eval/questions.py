"""The answer key and file helpers shared by the runner and scorer."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.graph import normalise

PROJECT = Path(__file__).resolve().parents[1]
KEY_PATH = PROJECT / "eval/questions.json"
RESULTS = PROJECT / "eval/results"
Split = Literal["development", "held_out"]
MeaningfulText = Annotated[str, StringConstraints(pattern=r"\S")]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    printed_page: int = Field(ge=1)
    quote: MeaningfulText


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    split: Split
    language: Literal["English", "Filipino", "Taglish"]
    chapter: MeaningfulText
    question: MeaningfulText
    expect: Literal["answer", "missing", "minimum_wage", "calculation", "combined_rate"]
    key_facts: list[MeaningfulText]
    optional_facts: list[MeaningfulText]
    wrong_if: list[MeaningfulText]
    evidence: list[Annotated[list[Evidence], Field(min_length=1)]]
    why: MeaningfulText


class Key(BaseModel):
    model_config = ConfigDict(extra="forbid")

    handbook: MeaningfulText
    approved_on: date | None
    questions: list[Question]


def read_key(path: Path) -> tuple[Key, str]:
    data = path.read_bytes().replace(b"\r\n", b"\n")  # git may change the line endings
    return Key.model_validate_json(data, strict=True), hashlib.sha256(data).hexdigest()


def contains_evidence(item: Evidence, pages: list[int], text: str) -> bool:
    quote = normalise(item.quote).casefold()
    return bool(quote) and item.printed_page in pages and quote in normalise(text).casefold()


def results_path(directory: Path, name: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Use only letters, numbers, hyphens and underscores in the run name.")
    if (name.upper() in {"CON", "PRN", "AUX", "NUL"}
            or re.fullmatch(r"(?:COM|LPT)[1-9]", name.upper())):
        raise ValueError("Choose a run name that is not a Windows device name.")
    return directory / f"{name}.json"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, encoding="utf-8", newline="\n", mode="w",
                            delete=False) as temporary:
        temp_path = Path(temporary.name)
        try:
            json.dump(value, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
            temporary.close()
            temp_path.replace(path)
        finally:
            temporary.close()
            temp_path.unlink(missing_ok=True)
