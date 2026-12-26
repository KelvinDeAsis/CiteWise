"""Run and score made-up questions without calling the AI service."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx2
import pytest
from fakes import PIE, FakeChat, FakeEmbeddings, fake_settings, refusal, reply
from google.genai.errors import ClientError, ServerError
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableParallel

from app.answers import Answer, answer_question
from app.graph import build_graph
from app.index import load_store
from eval import run, score
from eval.questions import Question, read_json, write_json

TEA_EVIDENCE = {"printed_page": 4, "quote": "tea is at three."}
CAKE_EVIDENCE = {"printed_page": 7, "quote": 'at 130% of the "usual size"'}
PIE_EVIDENCE = {"printed_page": 10, "quote": PIE[1]}


def question(qid="D01", **changes):
    return Question(**{
        "id": qid, "question": f"What time is tea? ({qid})",
        "split": "development" if qid.startswith("D") else "held_out", "language": "English",
        "chapter": "Tea", "expect": "answer", "key_facts": ["At three"], "optional_facts": [],
        "wrong_if": ["Any other time"], "evidence": [[TEA_EVIDENCE]], "why": "Tea is in the book.",
        **changes,
    })


def grade(qid="D01", **changes):
    return score.Grade(**{
        "id": qid, "facts": [True], "contradicts_handbook": False, "claims_supported": True,
        "irrelevant_quote": False, "refusal_ok": None, "reason": "", **changes,
    })


def make_answer(text="At three.", pages=(4,), answered=True):
    return Answer(answered=answered, text=text, sources=[{
        "pages": [{"printed_page": page, "pdf_page": page + 10} for page in pages],
        "heading": "Tea", "excerpt": "Tea is at three.",
    }] if answered else [], language="en", searched_again=False)


class CallbackChat(BaseChatModel):
    """Use LangChain's chat callbacks around the shared fake's network-free responses."""

    fake: FakeChat
    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self):
        return "test-chat"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        message = self.fake.with_structured_output(None, include_raw=True).invoke(messages)["raw"]
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(self, schema, include_raw=False):
        assert include_raw
        return RunnableParallel(raw=self.bind())


@pytest.fixture
def local_run(index_path, tmp_path, monkeypatch):
    class LocalRun:
        key = tmp_path / "questions.json"
        results = tmp_path / "results"
        commit = "first-commit"
        started = datetime(2026, 12, 24, 12, tzinfo=ZoneInfo("Asia/Manila"))
        pauses = []
        models = []
        embeddings = FakeEmbeddings()

        def write_key(self, *rows, approved_on="2026-12-24"):
            write_json(self.key, {"handbook": "Test book", "approved_on": approved_on,
                                  "questions": [row.model_dump() for row in rows]})

        def sleep(self, seconds):
            self.pauses.append(seconds)
            self.started += timedelta(seconds=seconds)

        def go(self, primary=None, backup=None, split="development", **kwargs):
            self.models = [CallbackChat(fake=FakeChat(replies)) for replies in (
                reply() if primary is None else primary, reply() if backup is None else backup,
            )]
            return read_json(run.run(split, key_path=self.key, results=self.results, **kwargs))

        def saved(self, name="development"):
            return read_json(self.results / f"{name}.json")

    local = LocalRun()
    local.write_key(question())
    monkeypatch.setattr(run, "load_settings", lambda: fake_settings(index_path))
    monkeypatch.setattr(run, "make_chat_models", lambda _: local.models)
    monkeypatch.setattr(run, "make_embeddings", lambda _: local.embeddings)
    monkeypatch.setattr(run, "clean_commit", lambda: local.commit)
    monkeypatch.setattr(run, "now", lambda: local.started)
    monkeypatch.setattr(run.time, "sleep", local.sleep)
    return local


@pytest.mark.parametrize("primary", [reply(), refusal(), refusal("crust time")])
def test_stream_values_match_invoke(index_path, primary):
    store = load_store(fake_settings(index_path), FakeEmbeddings())
    first = build_graph(store, [FakeChat(primary)])
    streamed = build_graph(store, [FakeChat(primary)])
    inputs = {"question": "Tea?", "search_query": "Tea?"}
    assert run.WatchGraph(streamed, {}).invoke(inputs) == first.invoke(inputs)
    assert answer_question(run.WatchGraph(streamed, {}), "Tea?") == answer_question(first, "Tea?")


def test_runner_records_evidence_and_calls_but_never_chunk_text(local_run):
    local_run.write_key(question(evidence=[[TEA_EVIDENCE, PIE_EVIDENCE], [CAKE_EVIDENCE],
                                          [{**TEA_EVIDENCE, "quote": "No such words"}]]))
    saved = local_run.go()
    row, = saved["questions"]
    assert row["evidence_found"] == [[True, False], [True], [False]]
    assert row["answer_model"] == saved["chat_model"]
    assert row["calls"] == [{"model": saved["chat_model"], "ok": True, "error": None}]
    assert {"chunk_id", "heading", "printed_pages"} == set(row["retrieved"][0])
    assert "Nothing about tea here" not in str(saved)
    assert "Late guests get none" not in str(saved)


def test_runner_refuses_unapproved_key(local_run, monkeypatch):
    local_run.write_key(question(), approved_on=None)
    monkeypatch.setattr(run, "load_settings", lambda: pytest.fail("Settings were loaded"))
    with pytest.raises(run.RunStopped, match="Kelvin has not approved the run"):
        local_run.go()


def test_clean_commit_excludes_only_results(monkeypatch):
    commands = []

    def git(args, **kwargs):
        commands.append(args)
        return b"" if "status" in args else "fake-sha\n"

    monkeypatch.setattr(run.subprocess, "check_output", git)
    assert run.clean_commit() == "fake-sha"
    assert ":(exclude,top)eval/results" in commands[0]
    assert "--untracked-files=all" in commands[0]
    monkeypatch.setattr(run.subprocess, "check_output", lambda *a, **k: b"?? outside.txt\0")
    with pytest.raises(run.RunStopped, match="outside eval/results"):
        run.clean_commit()


def test_held_out_runs_once_and_named_reruns_are_labelled(local_run, capsys):
    local_run.write_key(question("H01"))
    assert local_run.go(split="held_out")["held_out_still"] is True
    with pytest.raises(run.RunStopped, match="Pass another --name"):
        local_run.go(split="held_out")
    assert local_run.models[0].fake.prompts == []
    assert local_run.go(split="held_out", name="again")["held_out_still"] is False
    assert "after fixes, no longer held out" in capsys.readouterr().out


def test_only_one_process_can_run_a_name(local_run):
    path = local_run.results / "development.json"
    with run.lock_run(path), pytest.raises(run.RunStopped, match="already running"):
        local_run.go()
    assert local_run.go()["finished"]


def burden(code=503):
    return ServerError(code, {"error": {"message": "Do not write this message."}})


def test_retry_and_resume_preserve_progress(local_run):
    local_run.write_key(question(), question("D02"))
    with pytest.raises(run.RunStopped, match="service failed 3 times"):
        local_run.go(primary=[reply(), burden(), burden(), burden()], backup=burden())
    partial = local_run.saved()
    assert [row["id"] for row in partial["questions"]] == ["D01"]
    assert len(partial["pending_attempts"]["D02"]) == 3
    assert local_run.pauses == [20, 60, 60]
    local_run.commit = "another-commit"
    with pytest.raises(run.RunStopped, match="commit changed"):
        local_run.go()
    local_run.commit = "first-commit"
    initial_key = local_run.key.read_bytes()
    local_run.key.write_bytes(initial_key + b"\n")
    with pytest.raises(run.RunStopped, match="questions_sha256 changed"):
        local_run.go()
    local_run.key.write_bytes(initial_key)
    with pytest.raises(run.RunStopped, match="seconds_between_questions changed"):
        local_run.go(seconds=21)
    saved = local_run.go()
    first, second = saved["questions"]
    assert first == partial["questions"][0]
    assert len(local_run.models[0].fake.prompts) == 1
    assert len(second["attempts"]) == 3
    assert second["attempts"][0]["calls"] == [
        {"model": saved["chat_model"], "ok": False, "error": "ServerError 503"},
        {"model": saved["backup_model"], "ok": False, "error": "ServerError 503"},
    ]
    assert saved["pending_attempts"] == {}
    assert saved["finished"].endswith("+08:00")
    assert "Do not write this message" not in str(saved)
    with pytest.raises(run.RunStopped, match="is complete"):
        local_run.go()


def test_bad_reply_is_not_retried_and_retrieval_survives(local_run):
    saved = local_run.go(primary="bad reply", backup="also bad")
    row, = saved["questions"]
    assert row["answer"] is None and row["failure"] == "ServiceFailure from ValidationError"
    assert row["attempts"] == [] and row["evidence_found"] == [[True]]
    assert local_run.pauses == []


def test_broken_quotes_are_not_retried(local_run):
    bad_quote = reply(sources=[("c001", "The cake is good.")])
    row, = local_run.go(primary=bad_quote, backup=bad_quote)["questions"]
    assert row["failure"] == "ServiceFailure" and row["attempts"] == []


def test_hidden_second_round_error_is_retried(local_run):
    wrapped = RuntimeError("embedding request failed")
    wrapped.__cause__ = httpx2.ConnectTimeout("private request data")
    local_run.embeddings.results = {"broken search": wrapped}
    row, = local_run.go(primary=[refusal("broken search"), reply()])["questions"]
    assert row["answer"]["answered"]
    assert row["attempts"][0]["error"] == "RuntimeError from ConnectTimeout"
    assert local_run.pauses == [60]


def test_unexpected_error_keeps_progress(local_run):
    local_run.write_key(question(), question("D02"))
    message = "D02: unexpected error: ServiceFailure from TypeError"
    with pytest.raises(run.RunStopped, match=message):
        local_run.go(primary=[reply(), TypeError("bug")], backup=TypeError("bug"))
    assert [row["id"] for row in local_run.saved()["questions"]] == ["D01"]
    assert local_run.pauses == [20]


def quota(kind):
    api_error = ClientError(429, {"error": {"details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
            {"quotaId": f"Requests{kind}", "quotaValue": "20", "quotaMetric": "private"},
        ]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3s"},
    ]}})
    wrapped = RuntimeError("private message")
    wrapped.__cause__ = api_error
    return wrapped


def test_quota_details_from_callback_even_when_backup_answers(local_run):
    saved = local_run.go(primary=quota("PerMinute"))
    row, = saved["questions"]
    assert row["answer"]["answered"] and row["answer_model"] == saved["backup_model"]
    assert row["attempts"] == []
    assert row["calls"][0]["error"] == "RuntimeError from ClientError 429"
    assert saved["quota_errors"] == [{"model": saved["chat_model"], "time": saved["started"],
                                      "quotaId": "RequestsPerMinute", "quotaValue": "20"}]


@pytest.mark.parametrize("kind", ["PerMinute", "PerDay"])
def test_unusable_backup_reply_is_scored_after_a_primary_quota_error(local_run, kind):
    saved = local_run.go(primary=quota(kind), backup="invalid reply")
    row, = saved["questions"]
    assert row["failure"] == "ServiceFailure from ValidationError"
    assert row["attempts"] == []
    assert saved["quota_errors"][0]["quotaId"] == f"Requests{kind}"


def test_daily_quota_stops_without_waiting(local_run):
    with pytest.raises(run.RunStopped, match="daily quota used up, resume after midnight Pacific"):
        local_run.go(primary=quota("PerDay"), backup=quota("PerDay"))
    saved = local_run.saved()
    assert saved["questions"] == [] and len(saved["pending_attempts"]["D01"]) == 1
    assert saved["quota_errors"][0]["quotaId"] == "RequestsPerDay"
    assert local_run.pauses == []


def test_evidence_and_citations_require_complete_sets():
    q = question(evidence=[[TEA_EVIDENCE, CAKE_EVIDENCE], [PIE_EVIDENCE]])
    row = {"answer": make_answer(), "failure": None, "evidence_found": [[True, False], [False]]}
    scores = score.score_question(q, row, (grade(), grade()))
    assert not scores["retrieved"][0] and not scores["cited"][0]
    row.update(answer=make_answer(pages=(10, 18)), evidence_found=[[True, False], [True]])
    scores = score.score_question(q, row, (grade(), grade()))
    assert scores["retrieved"][0] and scores["cited"][0]


@pytest.mark.parametrize("answer", [None, make_answer(answered=False)])
def test_refusing_an_answerable_question_excludes_it_from_support(answer):
    row = {"answer": answer, "failure": None, "evidence_found": [[True]]}
    scores = score.score_question(question(), row, ())
    assert scores["retrieved"][0]
    assert not scores["cited"][0] and not scores["answer"][0]
    assert "support" not in scores


@pytest.mark.parametrize(("kind", "answer", "refusal_ok", "passes"), [
    ("missing", make_answer(answered=False), None, True),
    ("missing", make_answer("The handbook does not say."), True, True),
    ("missing", make_answer(), False, False),
    ("minimum_wage", make_answer("See https://nwpc.dole.gov.ph. (2026, 8 hours)"), True, True),
    ("minimum_wage", make_answer("See nwpc.dole.gov.ph.", answered=False), None, True),
    ("minimum_wage", make_answer("See nwpc.dole.gov.ph. The daily rate is 645."), False, False),
    ("minimum_wage", make_answer("See nwpc.dole.gov.ph. It is ₱645."), True, False),
    ("minimum_wage", make_answer("Rates vary.", answered=False), None, False),
    ("calculation", make_answer(answered=False), None, True),
    ("calculation", make_answer("Multiply base pay by 200%."), True, True),
    ("calculation", make_answer("The total is 1,290."), False, False),
    ("combined_rate", make_answer(answered=False), None, True),
    ("combined_rate", make_answer("The combination is not stated."), True, True),
    ("combined_rate", make_answer("The combination pays 169%."), False, False),
    *((kind, None, None, False) for kind in sorted(score.LEFT_OUT | {"missing"})),
])
def test_refusal_kinds(kind, answer, refusal_ok, passes):
    q = question(expect=kind, key_facts=[], evidence=[])
    graders = (grade(refusal_ok=refusal_ok),) * 2
    scores = score.score_question(q, {"answer": answer, "failure": None}, graders)
    assert scores["refusal"][0] is passes


@pytest.mark.parametrize("text", ["₱8", "PHP 645.00", "P645", "620 pesos", "645 piso"])
def test_detects_peso_amounts(text):
    assert score.gives_peso_amount(text)


@pytest.mark.parametrize("text", ["8 hours", "2026", "365 days", "130%", "(2024 edition)",
                                  "Call 8527-8013",
                                  "Republic Act No. 6727"])
def test_does_not_treat_other_numbers_as_wages(text):
    assert not score.gives_peso_amount(text)


def test_grader_disagreement_is_a_failure_for_each_graded_score():
    row = {"answer": make_answer(), "evidence_found": [[True]]}
    grades = (grade(), grade(facts=[False], irrelevant_quote=True, reason="Missing details."))
    scores = score.score_question(question(), row, grades)
    for key in ("answer", "support"):
        assert scores[key][:2] == (False, True)
        assert "Missing details" in scores[key][2]
    q = question(expect="calculation", key_facts=[], evidence=[])
    grades = (grade(refusal_ok=True), grade(refusal_ok=False))
    assert score.score_question(q, row, grades)["refusal"][:2] == (False, True)


@pytest.mark.parametrize(("passes", "expected"), [
    (8, (0.4902, 0.9433)), (0, (0, 0.2775)), (10, (0.7225, 1)),
])
def test_wilson(passes, expected):
    assert score.wilson(passes, 10) == pytest.approx(expected, abs=0.00005)
    assert score.wilson(0, 0) is None


@pytest.mark.parametrize(("rows", "message"), [
    ([], "missing grades"),
    ([grade("D02")], "extra grade"),
    ([grade(), grade()], "duplicate grade"),
    ([grade(facts=[])], "wrong number of facts"),
    ([{**grade().model_dump(), "facts": [1]}], "boolean"),
    ([{**grade().model_dump(), "unexpected": True}], "Extra inputs"),
])
def test_grade_files_fail_on_malformed_or_wrong_entries(tmp_path, rows, message):
    path = tmp_path / "grades.json"
    write_json(path, {"grader": "First", "grades": [
        row.model_dump() if isinstance(row, score.Grade) else row for row in rows
    ]})
    with pytest.raises(ValueError, match=message):
        score.load_grades(path, {"D01": question()}, {"D01"})


def test_blind_sheet_and_report_include_only_applicable_scores(local_run, tmp_path, capsys):
    local_run.write_key(question(language="Filipino"),
                        question("D02", language="Taglish"),
                        question("D03", expect="missing", key_facts=[], evidence=[]))
    local_run.go(primary=[burden(), refusal(""), refusal("")])
    output = tmp_path / "sheet.json"
    kwargs = {"key_path": local_run.key, "results": local_run.results}
    score.sheet("development", output, **kwargs)
    sheet = read_json(output)
    assert set(sheet) == {"questions", "form"}
    entry, = sheet["questions"]
    assert entry == {"id": "D01", "question": "What time is tea? (D01)", "expect": "answer",
                     "key_facts": ["At three"], "wrong_if": ["Any other time"],
                     "optional_facts": [],
                     "answer": "At three.", "quotes": [{"quote": "Tea is at three.",
                                                         "printed_pages": [4]}]}
    with pytest.raises(FileNotFoundError, match="grades-a"):
        score.report("development", **kwargs)
    for letter, result in [("a", grade()), ("b", grade(facts=[False], reason="Unclear time"))]:
        write_json(local_run.results / f"development-grades-{letter}.json",
                   {"grader": letter, "grades": [result.model_dump()]})
    summary = read_json(score.report("development", **kwargs))
    assert summary["scores"]["support"]["total"] == 1
    assert summary["scores"]["answer"]["total"] == 2
    assert summary["scores"]["answer"]["disagreements"] == 1
    assert summary["refusals"]["missing"]["passes"] == 1
    assert summary["refusals"]["left_out"]["wilson_95"] is None
    assert summary["languages"]["Filipino"]["questions"] == 1
    assert summary["languages"]["Taglish"]["scores"]["answer"]["passes"] == 0
    assert summary["backup_answers"] == 1
    assert set(summary["failed_questions"]) == {"D01", "D02"}
    assert "Grader 2: Unclear time" in capsys.readouterr().out


def test_report_refuses_incomplete_run(local_run):
    with pytest.raises(run.RunStopped):
        local_run.go(primary=quota("PerDay"), backup=quota("PerDay"))
    with pytest.raises(ValueError, match="not complete"):
        score.report("development", key_path=local_run.key, results=local_run.results)


def test_check_key_counts_examples_and_local_evidence(local_run, index_path):
    rows = []
    for prefix, size, answer_count, non_english in [("D", 10, 7, 2), ("H", 20, 13, 4)]:
        for n in range(1, size + 1):
            qid = f"{prefix}{n:02}"
            language = "Taglish" if n <= non_english else "English"
            if n <= answer_count:
                rows.append(question(qid, language=language))
            else:
                kinds = sorted(score.LEFT_OUT | {"missing"})
                rows.append(question(qid, language=language, expect=kinds[n % len(kinds)],
                                     evidence=[], key_facts=[]))
    paths = (local_run.key, index_path, index_path.with_name("examples.json"))
    local_run.write_key(*rows, approved_on=None)
    assert score.check_key(*paths) == []
    rows[0] = question(question="Kailan ang tea?", evidence=[[
        {**TEA_EVIDENCE, "printed_page": 7}, {**CAKE_EVIDENCE, "quote": "No such words"},
    ]])
    local_run.write_key(*rows[:-1], approved_on=None)
    problems = score.check_key(*paths)
    assert any("expected 2 questions in Filipino or Taglish" in issue for issue in problems)
    assert any("Expected 30 questions" in issue for issue in problems)
    assert any("duplicates a saved example" in issue for issue in problems)
    assert sum("quote missing on printed page" in issue for issue in problems) == 2
