"""Run one split through the app and save each result before moving on."""

import argparse
import hashlib
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import httpx2
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.graph import END
from pydantic import ValidationError
from requests import exceptions as requests_errors

from app.answers import answer_question, describe
from app.config import EMBEDDING_SIZE, load_settings
from app.graph import CHUNKS_PER_SEARCH, ServiceFailure, build_graph
from app.index import load_store
from app.models import make_chat_models, make_embeddings
from eval.questions import (
    KEY_PATH,
    PROJECT,
    RESULTS,
    Split,
    contains_evidence,
    read_json,
    read_key,
    results_path,
    write_json,
)

PACKAGES = ("langchain-core", "langchain-google-genai", "langgraph")
DEFAULT_SECONDS = 20
MIN_SECONDS = 12
RETRY_SECONDS = 60
MAX_ATTEMPTS = 3
SERVICE_CODES = {"429", "500", "502", "503", "504"}
# Google's library uses httpx or httpx2, whichever is installed.
CONNECTION_ERRORS = (TimeoutError, ConnectionError, httpx.TimeoutException, httpx.NetworkError,
                     httpx.RemoteProtocolError, httpx2.TimeoutException, httpx2.NetworkError,
                     httpx2.RemoteProtocolError, requests_errors.Timeout,
                     requests_errors.ConnectionError)


class RunStopped(RuntimeError):
    """The next question can be run after the problem is resolved."""


def now() -> datetime:
    return datetime.now(ZoneInfo("Asia/Manila"))


@contextmanager
def lock_run(path: Path):
    """Keep two processes from asking the same run's questions at once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            message = f"Could not lock {path.stem}. Check whether it is already running."
            raise RunStopped(message) from error
        yield


def clean_commit() -> str:
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", ".",
         ":(exclude,top)eval/results"], cwd=PROJECT,
    )
    if changes:
        raise RunStopped("Commit or remove changes outside eval/results/ before running.")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()


def causes(error):
    while error is not None:
        yield error
        error = error.__cause__


def status_code(error) -> str:
    response_code = getattr(getattr(error, "response", None), "status_code", None)
    return str(response_code or getattr(error, "status_code", None)
               or getattr(error, "code", None))


def unavailable(error) -> bool:
    return any(
        status_code(cause) in SERVICE_CODES
        or isinstance(cause, CONNECTION_ERRORS)
        for cause in causes(error)
    )


def unusable(error) -> bool:
    return isinstance(error, ServiceFailure) and (
        error.__cause__ is None
        or any(isinstance(cause, ValidationError) for cause in causes(error))
    )


class ChatCalls(BaseCallbackHandler):
    """Keep the name of the model this handler is attached to, and its original errors."""

    def __init__(self, model, calls):
        self.model = model
        self.calls = calls

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.calls[run_id] = (self.model, None)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.calls[run_id] = (self.model, error)


class WatchGraph:
    """Give answer_question the graph's result and keep chunks in memory if it raises."""

    def __init__(self, graph, calls):
        self.graph = graph
        self.calls = calls
        self.state = {}
        self.answer_model = None

    def invoke(self, inputs):
        for state in self.graph.stream(inputs, stream_mode="values"):
            self.state = state
            # A check can accept a reply, or retain the first refusal after the second round.
            if (self.calls and state.get("models_tried") and "answered" in state
                    and state.get("next_step") in ("retrieve", END)
                    and not state.get("second_round_error")):
                self.answer_model = next(reversed(self.calls.values()))[0]
        return self.state


def attempt(graph, calls, question, embedding_model):
    calls.clear()
    watch = WatchGraph(graph, calls)
    answer, error = None, None
    try:
        answer = answer_question(watch, question.question)
    except Exception as failure:
        error = failure
    else:
        hidden_error = watch.state.get("second_round_error")
        if hidden_error is not None and (unavailable(hidden_error) or not unusable(hidden_error)):
            answer, error = None, hidden_error

    errors = [(model, failure) for model, failure in calls.values() if failure is not None]
    if error is not None:
        errors.append((embedding_model, error))
    chunks = watch.state.get("chunks", [])
    retrieved = [{"chunk_id": chunk.id, "heading": chunk.metadata["heading"],
                  "printed_pages": [page["printed_page"] for page in chunk.metadata["pages"]]}
                 for chunk in chunks]
    evidence_found = [
        [any(contains_evidence(item, hit["printed_pages"], chunk.page_content)
             for hit, chunk in zip(retrieved, chunks, strict=True)) for item in group]
        for group in question.evidence
    ]
    row = {
        "id": question.id,
        "question": question.question,
        "answer": answer.model_dump(mode="json") if answer is not None else None,
        "failure": describe(error) if error else None,
        "searched_again": watch.state.get("searched_again", False),
        "retrieved": retrieved,
        "evidence_found": evidence_found,
        "answer_model": watch.answer_model if answer is not None else None,
        "calls": [{"model": model, "ok": failure is None,
                   "error": describe(failure) if failure else None}
                  for model, failure in calls.values()],
    }
    return row, error, errors


def quota_errors(errors, at: str) -> list[dict]:
    entries = []
    seen = set()
    for model, error in errors:
        chain = list(causes(error))
        if not any(status_code(cause) == "429" for cause in chain):
            continue
        for cause in chain:
            if id(cause) in seen:
                continue
            seen.add(id(cause))
            details = getattr(cause, "details", None)
            if not isinstance(details, dict) or not isinstance(details.get("error"), dict):
                continue
            for detail in details["error"].get("details") or []:
                for violation in detail.get("violations") or []:
                    quota_id = violation.get("quotaId")
                    quota_value = violation.get("quotaValue")
                    if quota_id is not None or quota_value is not None:
                        entries.append({"model": model, "time": at, "quotaId": quota_id,
                                        "quotaValue": quota_value})
    return entries


def metadata(split, name, seconds, key_sha256, settings) -> dict:
    return {
        "split": split,
        "name": name,
        "held_out_still": split == "held_out" and name == "held_out",
        "commit": clean_commit(),
        "questions_sha256": key_sha256,
        "handbook_sha256": settings.handbook_sha256,
        "index_sha256": hashlib.sha256(Path(settings.index_path).read_bytes()).hexdigest(),
        "chat_model": settings.chat_model,
        "backup_model": settings.backup_chat_model,
        "embedding_model": settings.embedding_model,
        "embedding_size": EMBEDDING_SIZE,
        "chunks_per_search": CHUNKS_PER_SEARCH,
        "seconds_between_questions": seconds,
        "versions": {package: version(package) for package in PACKAGES},
    }


def run(split: Split, name=None, seconds=DEFAULT_SECONDS, *, key_path=KEY_PATH, results=RESULTS,
        retry_seconds=RETRY_SECONDS) -> Path:
    key, key_sha256 = read_key(key_path)
    if key.approved_on is None:
        raise RunStopped("Kelvin has not checked the key.")
    if seconds < MIN_SECONDS:
        raise ValueError(f"Set --seconds to at least {MIN_SECONDS}.")
    name = split if name is None else name
    path = results_path(results, name)
    with lock_run(path):
        run_locked(split, name, seconds, path, key, key_sha256, retry_seconds)
    return path


def run_locked(split, name, seconds, path, key, key_sha256, retry_seconds):
    saved = read_json(path) if path.exists() else None
    if saved is not None and saved["finished"] is not None:
        raise RunStopped(f"{name} is complete. Pass another --name for a rerun after fixes.")

    settings = load_settings()
    expected = metadata(split, name, seconds, key_sha256, settings)
    if saved is None:
        saved = {**expected, "started": now().isoformat(), "finished": None,
                 "last_started": None, "quota_errors": [], "pending_attempts": {},
                 "questions": []}
    for field, value in expected.items():
        if saved.get(field) != value:
            raise RunStopped(f"Cannot resume {name}: {field} changed.")

    finished_ids = {row["id"] for row in saved["questions"]}
    remaining = [q for q in key.questions if q.split == split and q.id not in finished_ids]
    if remaining:
        calls = {}
        store = load_store(settings, make_embeddings(settings))
        models = make_chat_models(settings)
        for model, label in zip(models, (settings.chat_model, settings.backup_chat_model),
                                strict=True):
            model.callbacks = [*(model.callbacks or []), ChatCalls(label, calls)]
        graph = build_graph(store, models)
        if split == "held_out" and not expected["held_out_still"]:
            print("after fixes, no longer held out")
        for question in remaining:
            run_question(question, graph, calls, saved, path, retry_seconds)
    saved["finished"] = now().isoformat()
    write_json(path, saved)


def wait_to_start(saved, attempts, retry_seconds):
    if saved["last_started"] is None:
        return
    last_started = datetime.fromisoformat(saved["last_started"])
    start = last_started + timedelta(seconds=saved["seconds_between_questions"])
    if attempts:
        last_failure = datetime.fromisoformat(attempts[-1]["time"])
        start = max(start, last_failure + timedelta(seconds=retry_seconds))
    delay = (start - now()).total_seconds()
    if delay > 0:
        time.sleep(delay)


def run_question(question, graph, calls, saved, path, retry_seconds):
    attempts = saved["pending_attempts"].setdefault(question.id, [])
    for _ in range(MAX_ATTEMPTS):
        wait_to_start(saved, attempts, retry_seconds)
        saved["last_started"] = now().isoformat()
        row, error, errors = attempt(graph, calls, question, saved["embedding_model"])
        at = now().isoformat()
        quota = quota_errors(errors, at)
        saved["quota_errors"].extend(quota)
        daily = row["answer"] is None and any(
            "perday" in (entry["quotaId"] or "").casefold() for entry in quota
        )
        if daily:
            error = next(failure for _, failure in errors
                         if any(status_code(cause) == "429" for cause in causes(failure)))
        service_failure = unavailable(error)
        if error is None or (unusable(error) and not service_failure):
            row["attempts"] = saved["pending_attempts"].pop(question.id)
            saved["questions"].append(row)
            write_json(path, saved)
            result = row["failure"] or ("answered" if row["answer"]["answered"] else "refused")
            print(f"{question.id} {question.question} — {result}", flush=True)
            return
        if not service_failure:
            write_json(path, saved)
            raise RunStopped(f"{question.id}: unexpected error: {describe(error)}") from None
        attempts.append({"time": at, "error": describe(error), "calls": row["calls"]})
        write_json(path, saved)
        if daily:
            raise RunStopped(f"{question.id}: daily quota used up, resume after midnight Pacific")
    raise RunStopped(f"{question.id}: service failed {MAX_ATTEMPTS} times. Resume later.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("development", "held_out"))
    parser.add_argument("--name")
    parser.add_argument("--seconds", type=int, default=DEFAULT_SECONDS)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        run(args.split, args.name, args.seconds)
    except (RunStopped, ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
