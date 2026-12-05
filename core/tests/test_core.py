import asyncio
import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from eos_api.models import (
    ActionRequestRecord,
    ActionStatus,
    AuditLog,
    Base,
    SemanticMemory,
)
from eos_core.llm import ModelUnavailableError, _json_completion, _model_name
from eos_core.main import create_app
from eos_core.schemas import PlannedCommand
from eos_core.settings import CoreSettings
from eos_core.state import transition
from eos_core.worker import process_action


class FakeQueue:
    def __init__(self) -> None:
        self.enqueued: list[tuple[str, str, str]] = []
        self.queue_names: list[str | None] = []

    async def enqueue_job(
        self,
        function: str,
        action_id: str,
        *,
        _job_id: str,
        _queue_name: str | None = None,
    ) -> None:
        self.enqueued.append((function, action_id, _job_id))
        self.queue_names.append(_queue_name)

    async def ping(self) -> None:
        return None


def _settings(**values: object) -> CoreSettings:
    return CoreSettings(
        database_url="sqlite+aiosqlite://",
        approval_token="test-approval-secret",
        **values,
    )


@pytest.fixture
def core_client() -> Iterator[TestClient]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    async def create_tables() -> None:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

    asyncio.run(create_tables())
    queue = FakeQueue()

    async def planner(_settings: CoreSettings, intent: str) -> PlannedCommand:
        if intent == "read":
            return PlannedCommand(command="read_file", args=["notes.txt"])
        if intent == "dangerous":
            return PlannedCommand(command="delete_file", args=["notes.txt"])
        return PlannedCommand(command="create_file", args=["notes.txt"])

    application = create_app(
        settings=_settings(),
        session_factory=session_factory,
        queue=queue,  # type: ignore[arg-type]
        planner=planner,
    )
    with TestClient(application) as test_client:
        test_client.app.state.queue_for_test = queue
        yield test_client
    asyncio.run(engine.dispose())


def test_read_is_queued_but_write_waits_for_human_approval(
    core_client: TestClient,
) -> None:
    read = core_client.post("/api/actions", json={"intent": "read"})
    assert read.status_code == 202
    read_action = read.json()
    assert read_action["risk_class"] == "READ"
    assert read_action["status"] == "APPROVED"
    assert read_action["approval_required"] is False
    assert len(core_client.app.state.queue_for_test.enqueued) == 1

    write = core_client.post("/api/actions", json={"intent": "write"})
    assert write.status_code == 202
    write_action = write.json()
    assert write_action["risk_class"] == "WRITE"
    assert write_action["status"] == "PENDING_APPROVAL"
    assert write_action["approval_required"] is True
    assert len(core_client.app.state.queue_for_test.enqueued) == 1

    unauthenticated = core_client.post(f"/api/actions/{write_action['id']}/approve")
    assert unauthenticated.status_code == 401

    approved = core_client.post(
        f"/api/actions/{write_action['id']}/approve",
        headers={"X-EOS-Approval-Token": "test-approval-secret"},
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "APPROVED"
    assert len(core_client.app.state.queue_for_test.enqueued) == 2


def test_actions_are_enqueued_on_the_queue_the_worker_consumes(
    core_client: TestClient,
) -> None:
    from eos_core.queue import ACTION_QUEUE_NAME

    response = core_client.post("/api/actions", json={"intent": "read"})

    assert response.status_code == 202
    assert core_client.app.state.queue_for_test.queue_names == [ACTION_QUEUE_NAME]


def test_destructive_command_is_rejected_even_without_approval(
    core_client: TestClient,
) -> None:
    response = core_client.post("/api/actions", json={"intent": "dangerous"})

    assert response.status_code == 202
    assert response.json()["risk_class"] == "DESTRUCTIVE"
    assert response.json()["status"] == "REJECTED"
    assert core_client.app.state.queue_for_test.enqueued == []


def test_rejection_transition_is_audited(core_client: TestClient) -> None:
    requested = core_client.post("/api/actions", json={"intent": "write"}).json()
    response = core_client.post(
        f"/api/actions/{requested['id']}/reject",
        headers={"X-EOS-Approval-Token": "test-approval-secret"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "REJECTED"
    assert core_client.app.state.queue_for_test.enqueued == []


def test_model_provider_selection_and_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "this-is-a-test-only-provider-secret"
    settings = _settings(
        llm_provider="openai",
        llm_model="test-model",
        llm_api_key=secret,
    )
    assert _model_name(settings) == "openai/test-model"
    assert _model_name(_settings()) == "ollama_chat/qwen2.5:1.5b"

    observed: dict[str, Any] = {}

    class FakeResponse:
        choices = [SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]

    async def completion(**kwargs: object) -> FakeResponse:
        observed.update(kwargs)
        return FakeResponse()

    monkeypatch.setattr("eos_core.llm.litellm.acompletion", completion)
    result = asyncio.run(
        _json_completion(settings, [{"role": "user", "content": "test"}])
    )

    assert result == {"ok": True}
    assert observed["api_key"] == secret
    assert secret not in caplog.text


def test_planner_prompt_pins_the_expected_plan_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eos_core.llm import plan_command

    seen: list[list[dict[str, str]]] = []

    async def fake_completion(
        _settings: CoreSettings, messages: list[dict[str, str]]
    ) -> dict[str, object]:
        seen.append(messages)
        return {"command": "create_file", "args": ["notes.txt"]}

    monkeypatch.setattr("eos_core.llm._json_completion", fake_completion)
    plan = asyncio.run(plan_command(_settings(), "create notes.txt"))

    assert plan.args == ["notes.txt"]
    system_prompt = seen[0][0]["content"]
    assert '"args": ["' in system_prompt
    assert "leading slash" in system_prompt


def test_provider_errors_are_sanitized(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "private-provider-key"

    async def fail(**_kwargs: object) -> None:
        raise RuntimeError(f"request failed with {secret}")

    monkeypatch.setattr("eos_core.llm.litellm.acompletion", fail)
    with pytest.raises(ModelUnavailableError, match="request failed"):
        asyncio.run(_json_completion(_settings(), []))
    assert secret not in caplog.text


def test_external_provider_requires_an_environment_api_key() -> None:
    with pytest.raises(ValidationError, match="EOS_LLM_API_KEY"):
        CoreSettings(
            database_url="sqlite+aiosqlite://",
            approval_token="test-approval-secret",
            llm_provider="anthropic",
            llm_api_key="",
        )


def test_action_state_machine_rejects_skipping_approval() -> None:
    with pytest.raises(ValueError, match="Invalid action transition"):
        transition("PENDING_APPROVAL", ActionStatus.EXECUTED)


def test_arq_registry_exposes_only_approval_gated_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EOS_REDIS_PASSWORD", "test-only-password")
    from eos_worker.worker import WorkerSettings

    assert [function.__name__ for function in WorkerSettings.functions] == [
        "process_action"
    ]


@pytest.mark.asyncio
async def test_arq_job_reviews_and_persists_only_execution_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EOS_REDIS_PASSWORD", "test-only-password")
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    action_id = UUID("6dbbe6d1-ec32-40f3-b0be-8800ab5e06fb")
    async with factory() as session:
        session.add(
            ActionRequestRecord(
                id=action_id,
                command="create_file",
                arguments=["notes.txt"],
                risk_class="WRITE",
                status="APPROVED",
                approved_by="human",
            )
        )
        await session.commit()

    secret_result = "sensitive file contents"
    reviewer_inputs: list[dict[str, object]] = []

    async def execute(
        _context: dict[str, object], _payload: dict[str, object]
    ) -> dict[str, object]:
        return {"exit_code": 0, "output": secret_result}

    async def reviewer(settings: CoreSettings, **metadata: object) -> bool:
        del settings
        reviewer_inputs.append(metadata)
        return True

    monkeypatch.setattr("eos_worker.worker.execute_command", execute)
    monkeypatch.setattr("eos_core.worker.review_execution", reviewer)
    await process_action(
        {"session_factory": factory, "settings": _settings()},
        str(action_id),
    )

    async with factory() as session:
        action = await session.get(ActionRequestRecord, action_id)
        events = list((await session.scalars(select(AuditLog))).all())
        memory_table = await session.execute(
            select(SemanticMemory.__table__.c.project_key)
        )

    assert action is not None
    assert action.status == ActionStatus.EXECUTED
    assert [event.event_type for event in events] == [
        "execution.started",
        "execution.reviewed",
    ]
    assert secret_result not in json.dumps([event.details for event in events])
    assert reviewer_inputs and "output" not in reviewer_inputs[0]
    assert memory_table.all() == []
    await engine.dispose()
