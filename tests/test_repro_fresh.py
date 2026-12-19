"""Every `carttrace replay` and `carttrace rerun` runs its episode again, whatever its output folder already holds.

The collector's runner resumes: an episode whose bundle is already in its store counts as done and is not run
(`carttrace.collect.runner._Run.resume`). These tests stand a small runner in for the sandbox that keeps the same rule
(`carttrace.trace.reader.completed_episodes`, the bundles a resumed runner skips) and answers from the model calls it
is given, so a replay or rerun that hands the runner an earlier invocation's store shows up offline."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import carttrace.collect.runner
import carttrace.repro.published
import carttrace.repro.replay
import carttrace.repro.worlds
from carttrace.core.errors import ValidationError
from carttrace.repro import cli
from carttrace.repro.recorded import RecordedChat
from carttrace.repro.replay import replay
from carttrace.storage.local import LocalBlobStore
from carttrace.trace.reader import completed_episodes

EPISODE = "ep-0123456789ab"
PHONE = "+1 202-555-0126"
SENT = "+12025550126"
"""The spelling of the persona's phone the recorded agent sent: the replay's second try (`phone_spellings`)."""


def _digest(arguments: list[Any]) -> str:
    return hashlib.sha256(json.dumps(arguments, sort_keys=True).encode()).hexdigest()


def _turns() -> list[dict[str, Any]]:
    return [
        {"seq": 0, "actor": "shopper", "kind": "message", "text": "Find me boots"},
        {
            "seq": 1,
            "actor": "agent",
            "kind": "tool_call",
            "tool": "search",
            "arguments": {"q": "boots"},
            "call_id": "call-1",
            "seed": 1,
            "model": "m",
        },
        {
            "seq": 2,
            "actor": "agent",
            "kind": "tool_call",
            "tool": "create_checkout",
            "arguments": {"buyer": {"phone_number": "phone-3c2023163159"}},
            "call_id": "call-2",
            "seed": 2,
            "model": "m",
        },
    ]


def _bundle(folder: Path) -> Path:
    """A trace whose store state is what its agent sent, phone spelled `SENT`."""
    folder.mkdir(parents=True)
    state = _digest([{"q": "boots"}, {"buyer": {"phone_number": SENT}}])
    header = {"episode_id": EPISODE, "started_at": "2026-10-21T10:00:00Z", "envpack": "env-000000000000"}
    outcome = {"end_reason": "cart_ready", "state_digest": {"state": state, "events": state, "env": None}}
    (folder / "episode.json").write_text(json.dumps(header))
    (folder / "outcome.json").write_text(json.dumps(outcome))
    (folder / "turns.jsonl").write_text("".join(json.dumps(t) + "\n" for t in _turns()))
    return folder


def _manifest() -> Any:
    task = SimpleNamespace(hidden_spec={"buyer": {"phone": {"value": PHONE}}})
    row = SimpleNamespace(episode_id=EPISODE, envpack="env-000000000000")
    return SimpleNamespace(rows=[row], task=lambda _row: task)


def _write(store: LocalBlobStore, outcome: dict[str, Any]) -> None:
    """A finished bundle of EPISODE in `store`, its header and outcome as the trace reader reads them
    (`carttrace.trace.reader.scan`)."""
    folder = store.root / "episodes" / "2026-10-21" / "run-000000000000" / EPISODE
    folder.mkdir(parents=True)
    header = {
        "schema": "mc.trace.v1",
        "episode_id": EPISODE,
        "run_id": "run-000000000000",
        "manifest_id": "mf-000000000000",
        "mode": "sandbox",
        "started_at": "2026-10-21T10:00:00.000Z",
        "store": {"store_id": "ct-test-001", "domain": "ct-001.example", "category": "footwear"},
        "task": {"task_id": "tk-1", "intent": "specify", "category": "footwear", "opening": "Find me boots"},
        "condition": {"name": "baseline"},
        "profile": {},
        "seed": 1,
        "code_version": "test",
    }
    (folder / "episode.json").write_text(json.dumps(header))
    (folder / "bundle.json").write_text("{}")
    ended = {"boundary": "none", "ended_at": "2026-10-21T10:05:00.000Z", **outcome}
    if "state_digest" in outcome:
        ended["state_digest"] = {"count": 0, **outcome["state_digest"]}
    (folder / "outcome.json").write_text(json.dumps(ended))


class Runner:
    """`run_manifest` for one row: skips an episode its store already holds, as a resumed runner does; otherwise asks
    the agent's model once per recorded call and writes a bundle whose state is what the agent sent."""

    def __init__(self) -> None:
        self.chats: list[RecordedChat] = []
        self.ran: list[dict[str, Any]] = []
        """What each run that was not skipped saw: its store and the model the agent was configured with."""
        self.staged: dict[str, Any] | None = None
        """An outcome to find staged, as a runner uploads what a crashed run left in trace.staging_dir first."""

    async def __call__(self, manifest: Any, *, settings: Any, store: LocalBlobStore, **_: Any) -> Any:
        if self.staged is not None:
            _write(store, self.staged)
        resumed = EPISODE in completed_episodes(store)
        if resumed:
            return SimpleNamespace(episodes_resumed=1)
        model = settings.endpoints["agent"].model
        self.ran.append({"store": store.root, "model": model})
        sent: list[Any] = []
        if self.chats:  # a replay: the recorded calls
            chat = self.chats[-1]
            while chat.unused:
                sent += [c.arguments for c in (await chat.chat("agent", [])).tool_calls]
        state = _digest(sent)
        outcome = {"end_reason": "cart_ready", "final_cart": {"cart_id": model}}
        _write(store, {**outcome, "state_digest": {"state": state, "events": state}})
        return SimpleNamespace(episodes_resumed=0)


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> Runner:
    found = Runner()

    class Chat(RecordedChat):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            found.chats.append(self)

    monkeypatch.setattr(carttrace.collect.runner, "run_manifest", found)
    monkeypatch.setattr(carttrace.repro.replay, "RecordedChat", Chat)
    monkeypatch.setattr(carttrace.repro.replay, "one_row", lambda manifest, _episode: manifest)
    return found


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


async def test_a_trace_replayed_twice_into_one_folder_runs_and_reproduces_both_times(
    runner: Runner, tmp_path: Path
) -> None:
    bundle, out = _bundle(tmp_path / "trace"), tmp_path / "out"
    settings = cli._settings(tmp_path / "var")
    first = await replay(_manifest(), bundle, settings=settings, out=out)
    kept = _tree(out)
    second = await replay(_manifest(), bundle, settings=settings, out=out)
    for result in (first, second):
        assert result.same, result
        assert result.calls == (2, 2)
    assert first.bundle != second.bundle
    assert len(runner.ran) == 4  # each replay: the task's own phone spelling, then the one the agent sent
    assert len({r["store"] for r in runner.ran}) == 4
    assert {k: v for k, v in _tree(out).items() if k in kept} == kept


async def test_a_replay_runs_whatever_bundles_its_folder_already_holds(runner: Runner, tmp_path: Path) -> None:
    bundle, out = _bundle(tmp_path / "trace"), tmp_path / "out"
    stale = {"end_reason": "gave_up", "state_digest": {"state": "stale", "events": "stale"}}
    for i in range(4):  # what an earlier version of the kit wrote: out/try-<i>/episodes/...
        _write(LocalBlobStore(out / f"try-{i}"), stale)
    other = LocalBlobStore(out / "elsewhere")
    _write(other, stale)
    kept = _tree(out)
    result = await replay(_manifest(), bundle, settings=cli._settings(tmp_path / "var"), out=out)
    assert result.same and result.calls == (2, 2)
    assert {k: v for k, v in _tree(out).items() if k in kept} == kept


def _rerun(tmp_path: Path, model: str, capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, str]]:
    bundle = tmp_path / "trace" if (tmp_path / "trace").is_dir() else _bundle(tmp_path / "trace")
    (tmp_path / "worlds" / "envpacks").mkdir(parents=True, exist_ok=True)
    argv = ["rerun", str(bundle), "--worlds", str(tmp_path / "worlds"), "--out", str(tmp_path / "out")]
    code = cli.main([*argv, "--base-url", "http://127.0.0.1:9/v1", "--model", model])
    printed = dict(p for line in capsys.readouterr().out.splitlines() if len(p := line.split(None, 1)) == 2)
    return code, printed


@pytest.fixture
def rerun_world(monkeypatch: pytest.MonkeyPatch, runner: Runner) -> Runner:
    monkeypatch.setattr(cli, "_manifest", lambda _worlds, _bundle: _manifest())
    monkeypatch.setattr(cli, "_scratch_var", lambda _worlds: Path(tempfile.mkdtemp(dir=_worlds.parent)))
    monkeypatch.setattr(carttrace.repro.worlds, "world_files", lambda worlds, _id: (worlds, worlds))
    monkeypatch.setattr(carttrace.repro.published, "load_published", lambda _path: None)
    return runner


def test_a_second_rerun_with_another_model_runs_that_model(
    rerun_world: Runner, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, first = _rerun(tmp_path, "model-A", capsys)
    assert code == 0 and "model-A" in first["cart"]
    kept = _tree(tmp_path / "out")
    code, second = _rerun(tmp_path, "model-B", capsys)
    assert code == 0 and "model-B" in second["cart"]
    assert [r["model"] for r in rerun_world.ran] == ["model-A", "model-B"]
    assert first["bundle"] != second["bundle"]
    assert Path(second["bundle"]).is_relative_to(tmp_path / "out" / "reruns")
    assert {k: v for k, v in _tree(tmp_path / "out").items() if k in kept} == kept
    assert "model-A" in (Path(first["bundle"]) / "outcome.json").read_text()


def test_a_rerun_into_a_folder_holding_an_earlier_layouts_bundle_still_runs(
    rerun_world: Runner, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(LocalBlobStore(tmp_path / "out" / "reruns"), {"end_reason": "gave_up", "final_cart": {"cart_id": "old"}})
    code, printed = _rerun(tmp_path, "model-B", capsys)
    assert code == 0 and "model-B" in printed["cart"]
    assert [r["model"] for r in rerun_world.ran] == ["model-B"]


async def test_a_replay_that_the_runner_resumed_from_a_bundle_it_found_is_refused(
    runner: Runner, tmp_path: Path
) -> None:
    runner.staged = {"end_reason": "cart_ready", "state_digest": {"state": "stale", "events": "stale"}}
    with pytest.raises(ValidationError, match="instead of running it"):
        await replay(_manifest(), _bundle(tmp_path / "trace"), settings=cli._settings(tmp_path / "var"), out=tmp_path)
    assert runner.ran == []


def test_a_rerun_that_the_runner_resumed_from_a_bundle_it_found_fails(
    rerun_world: Runner, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rerun_world.staged = {"end_reason": "cart_ready", "final_cart": {"cart_id": "old"}}
    code, printed = _rerun(tmp_path, "model-B", capsys)
    assert code == 2 and "cart" not in printed


def test_each_invocation_stages_its_bundle_in_its_own_folder(tmp_path: Path) -> None:
    one, two = cli._settings(tmp_path / "one"), cli._settings(tmp_path / "two")
    assert one.trace.staging_dir.is_relative_to(tmp_path / "one")
    assert two.trace.staging_dir.is_relative_to(tmp_path / "two")


@pytest.mark.parametrize("episode_id", ["", ".", "..", "../ep-1", "ep-1/..", "a/b", "{tmp}/ep-1"])
def test_an_episode_id_that_is_not_one_plain_path_component_names_no_folder(tmp_path: Path, episode_id: str) -> None:
    with pytest.raises(ValidationError, match="cannot name a folder"):
        carttrace.repro.replay.run_folder(tmp_path / "out", episode_id.format(tmp=tmp_path))  # an absolute path too
    assert not any(tmp_path.rglob("*"))


def test_each_run_folder_is_new_inside_its_root_and_named_for_its_episode(tmp_path: Path) -> None:
    folders = [carttrace.repro.replay.run_folder(tmp_path / "out", EPISODE) for _ in range(3)]
    assert len(set(folders)) == 3
    for folder in folders:
        assert folder.parent == tmp_path / "out" and folder.name.startswith(f"{EPISODE}-")
        assert not any(folder.iterdir())
