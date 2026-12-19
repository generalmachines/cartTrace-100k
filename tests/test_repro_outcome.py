"""Which run of an episode a replay or rerun reports, when the collector ran it more than once.

A v1 row whose bundle ends in a system problem (a harness error, a model error) is moved from `episodes/` to
`quarantine/<date>/<run>/<episode>` and run again, the attempts after the first going to `<episode>~2`, `<episode>~3`
(`carttrace.collect.quarantine`); what every reader counts is under `episodes/`. These tests write bundles in that
layout and check the outcome the kit reports: the counted one when there is one, else the last attempt."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import carttrace.collect.runner
import carttrace.repro.published
import carttrace.repro.replay
import carttrace.repro.worlds
from carttrace.repro import cli
from carttrace.repro.replay import replay

EPISODE = "ep-0123456789ab"
RUN = "run-0123456789ab"


def _header(episode_id: str, run_id: str) -> dict[str, Any]:
    return {
        "schema": "mc.trace.v1",
        "episode_id": episode_id,
        "run_id": run_id,
        "manifest_id": "mf-0123456789ab",
        "mode": "sandbox",
        "started_at": "2026-10-21T10:00:00.000Z",
        "store": {"store_id": "ct-test-001", "domain": "ct-001.example", "category": "footwear"},
        "task": {"task_id": "tk-1", "intent": "specify", "category": "footwear", "opening": "Find me boots"},
        "condition": {"name": "baseline"},
        "profile": {},
        "seed": 1,
        "code_version": "test",
    }


def _bundle(
    root: Path,
    where: str,
    end_reason: str | None,
    *,
    ended_at: str = "2026-10-21T10:05:00.000Z",
    episode_id: str = EPISODE,
    run_id: str = RUN,
    attempt: int = 1,
) -> Path:
    """A bundle under `root/<where>/2026-10-21/<run>/<episode>[~attempt]/`, as the collector leaves it; no outcome.json
    when `end_reason` is None (an episode that never ended)."""
    folder = root / where / "2026-10-21" / run_id / (episode_id + (f"~{attempt}" if attempt > 1 else ""))
    folder.mkdir(parents=True)
    (folder / "episode.json").write_text(json.dumps(_header(episode_id, run_id)))
    (folder / "bundle.json").write_text("{}")
    if end_reason is not None:
        digest = {
            "state": end_reason,
            "events": end_reason,
            "count": 1,
        }  # what a replay of a trace that ended so reaches
        outcome = {"end_reason": end_reason, "boundary": "none", "ended_at": ended_at, "state_digest": digest}
        (folder / "outcome.json").write_text(json.dumps(outcome))
    if where == "quarantine":
        reason = {"episode_id": episode_id, "problem": "harness_error", "at": ended_at}
        (folder / "quarantine.json").write_text(json.dumps(reason))
    return folder


def _chosen(root: Path, episode_id: str = EPISODE) -> Path | None:
    found = carttrace.repro.replay.outcome_of(root, episode_id)
    return None if found is None else found.parent


def test_a_run_that_ended_at_once_is_its_own_outcome(tmp_path: Path) -> None:
    done = _bundle(tmp_path, "episodes", "cart_ready")
    assert _chosen(tmp_path) == done


def test_a_retry_that_ended_is_the_outcome_not_the_attempt_quarantined_before_it(tmp_path: Path) -> None:
    _bundle(tmp_path, "quarantine", "harness_error", ended_at="2026-10-21T10:01:00.000Z")
    done = _bundle(tmp_path, "episodes", "step_cap", ended_at="2026-10-21T10:02:00.000Z")
    assert _chosen(tmp_path) == done


def test_a_retry_that_ended_after_several_quarantined_attempts_is_the_outcome(tmp_path: Path) -> None:
    for attempt in (1, 2, 3):
        _bundle(tmp_path, "quarantine", "harness_error", attempt=attempt)
    done = _bundle(tmp_path, "episodes", "gave_up", ended_at="2026-10-21T10:00:30.000Z")  # times need not rise
    assert _chosen(tmp_path) == done


def test_when_every_attempt_failed_the_last_attempt_is_the_outcome(tmp_path: Path) -> None:
    # A replay dates its bundles on the trace's clock, so a later attempt can carry an earlier time: the order is the
    # collector's numbering of the attempts.
    for attempt, ended in ((1, "10:03"), (2, "10:09"), (3, "10:01")):
        last = _bundle(tmp_path, "quarantine", "harness_error", attempt=attempt, ended_at=f"2026-10-21T{ended}:00.000Z")
    assert _chosen(tmp_path) == last


def test_attempts_are_ordered_by_number_not_by_name(tmp_path: Path) -> None:
    for attempt in range(1, 12):  # collect.quarantine_retries allows up to 10 retries: <episode>~11 sorts before ~2
        last = _bundle(tmp_path, "quarantine", "harness_error", attempt=attempt)
    assert last.name == f"{EPISODE}~11"
    assert _chosen(tmp_path) == last


def test_two_counted_runs_of_an_episode_resolve_as_every_reader_resolves_them(tmp_path: Path) -> None:
    later = _bundle(tmp_path, "episodes", "cart_ready", run_id="run-aaaaaaaaaaaa", ended_at="2026-10-21T10:09:00.000Z")
    _bundle(tmp_path, "episodes", "cart_ready", run_id="run-bbbbbbbbbbbb", ended_at="2026-10-21T10:01:00.000Z")
    _bundle(tmp_path, "episodes", "harness_error", run_id="run-cccccccccccc", ended_at="2026-10-21T10:30:00.000Z")
    assert _chosen(tmp_path) == later


def test_no_outcome_when_the_episode_never_ended(tmp_path: Path) -> None:
    assert _chosen(tmp_path) is None
    _bundle(tmp_path, "episodes", None)
    _bundle(tmp_path, "quarantine", None)
    assert _chosen(tmp_path) is None


def test_another_episodes_bundles_are_never_the_outcome(tmp_path: Path) -> None:
    mine = _bundle(tmp_path, "quarantine", "harness_error")
    _bundle(tmp_path, "episodes", "cart_ready", episode_id=EPISODE + "0")
    _bundle(tmp_path, "episodes", "cart_ready", episode_id="ep-ffffffffffff")
    _bundle(tmp_path, "quarantine", "harness_error", episode_id="ep-ffffffffffff", attempt=5)
    assert _chosen(tmp_path) == mine
    assert _chosen(tmp_path, "ep-000000000000") is None


def test_a_bundle_that_cannot_be_read_is_passed_over(tmp_path: Path) -> None:
    broken = tmp_path / "episodes" / "2026-10-21" / RUN / EPISODE
    broken.mkdir(parents=True)
    (broken / "episode.json").write_text("{not json")
    (broken / "outcome.json").write_text(json.dumps({"end_reason": "cart_ready"}))
    torn = _bundle(tmp_path, "episodes", "cart_ready", run_id="run-bbbbbbbbbbbb")
    (torn / "outcome.json").write_text('{"end_reason": "cart_')  # a header that reads, an outcome that does not
    assert _chosen(tmp_path) is None  # nothing readable ended: no outcome, never a success read from a broken bundle
    mine = _bundle(tmp_path, "quarantine", "harness_error")
    assert _chosen(tmp_path) == mine


class Runner:
    """`run_manifest` that leaves its store as a run whose first attempt was quarantined and whose retry ended."""

    def __init__(self, retried: str | None) -> None:
        self.retried = retried
        """The retry's end, or None when every attempt was quarantined."""

    async def __call__(self, manifest: Any, *, store: Any, **_: Any) -> Any:
        for attempt in (1, 2, 3) if self.retried is None else (1,):
            _bundle(store.root, "quarantine", "harness_error", attempt=attempt, ended_at="2026-10-21T10:09:00.000Z")
        if self.retried is not None:
            _bundle(store.root, "episodes", self.retried, ended_at="2026-10-21T10:01:00.000Z")
        return SimpleNamespace(episodes_resumed=0)


def _trace(tmp_path: Path) -> Path:
    folder = tmp_path / "trace"
    folder.mkdir()
    header = {"episode_id": EPISODE, "started_at": "2026-10-21T10:00:00Z", "envpack": "env-000000000000"}
    outcome = {"end_reason": "cart_ready", "state_digest": {"state": "cart_ready", "events": "cart_ready"}}
    (folder / "episode.json").write_text(json.dumps(header))
    (folder / "outcome.json").write_text(json.dumps(outcome))
    (folder / "turns.jsonl").write_text("")
    return folder


def _manifest() -> Any:
    row = SimpleNamespace(episode_id=EPISODE, envpack="env-000000000000")
    return SimpleNamespace(rows=[row], task=lambda _row: SimpleNamespace(hidden_spec={}))


@pytest.fixture
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(carttrace.repro.replay, "one_row", lambda manifest, _episode: manifest)
    monkeypatch.setattr(cli, "_manifest", lambda _worlds, _bundle: _manifest())
    monkeypatch.setattr(cli, "_scratch_var", lambda worlds: worlds.parent / "var")
    monkeypatch.setattr(carttrace.repro.worlds, "world_files", lambda worlds, _id: (worlds, worlds))
    monkeypatch.setattr(carttrace.repro.published, "load_published", lambda _path: None)


@pytest.mark.usefixtures("stand_ins")
async def test_a_replay_reports_the_retry_that_ended_not_the_quarantined_attempt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(carttrace.collect.runner, "run_manifest", Runner("cart_ready"))
    result = await replay(_manifest(), _trace(tmp_path), settings=cli._settings(tmp_path / "var"), out=tmp_path / "out")
    assert result.end_reason == "cart_ready" and result.state == ("cart_ready", "cart_ready")
    assert result.bundle is not None and Path(result.bundle).parent.parent.parent.name == "episodes"


@pytest.mark.usefixtures("stand_ins")
async def test_a_replay_whose_every_attempt_failed_reports_the_last(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(carttrace.collect.runner, "run_manifest", Runner(None))
    result = await replay(_manifest(), _trace(tmp_path), settings=cli._settings(tmp_path / "var"), out=tmp_path / "out")
    assert result.end_reason == "harness_error" and not result.same
    assert result.bundle is not None and Path(result.bundle).name == f"{EPISODE}~3"


def _rerun(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, str]]:
    (tmp_path / "worlds").mkdir(exist_ok=True)
    (tmp_path / "var").mkdir(exist_ok=True)
    trace = _trace(tmp_path)
    argv = ["rerun", str(trace), "--worlds", str(tmp_path / "worlds"), "--out", str(tmp_path / "out")]
    code = cli.main([*argv, "--base-url", "http://127.0.0.1:9/v1", "--model", "m"])
    printed = dict(p for line in capsys.readouterr().out.splitlines() if len(p := line.split(None, 1)) == 2)
    return code, printed


@pytest.mark.usefixtures("stand_ins")
def test_a_rerun_reports_the_retry_that_ended_not_the_quarantined_attempt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(carttrace.collect.runner, "run_manifest", Runner("step_cap"))
    code, printed = _rerun(tmp_path, capsys)
    assert code == 0 and printed["ended"] == "step_cap"
    assert Path(printed["bundle"]).parent.parent.parent.name == "episodes"


@pytest.mark.usefixtures("stand_ins")
def test_a_rerun_whose_every_attempt_failed_reports_the_last(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(carttrace.collect.runner, "run_manifest", Runner(None))
    code, printed = _rerun(tmp_path, capsys)
    assert printed["ended"] == "harness_error"
    assert Path(printed["bundle"]).name == f"{EPISODE}~3"
