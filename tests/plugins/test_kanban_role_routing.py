"""kanban.role_routing config: skill -> (model, provider, reasoning_effort).

Covers kanban_db.resolve_role_routing() and its wiring into create_task():
a task whose ``skills`` match a configured role picks up that role's
model/provider/effort automatically, but an explicit override on the call
always wins outright.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    c = kb.connect()
    yield c
    c.close()


ROLE_ROUTING = {
    "pro-reviewer": {
        "model": "claude-sonnet-5",
        "provider": "anthropic",
        "reasoning_effort": "medium",
    },
    "pro-implementer": {
        "model": "claude-opus-5",
        "provider": "anthropic",
        "reasoning_effort": "medium",
    },
    "pro-researcher": {
        "model": "gemini-3.7-flash",
        "provider": "gemini",
        "reasoning_effort": "medium",
    },
}


def _configure_role_routing(monkeypatch, table=ROLE_ROUTING):
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"kanban": {"role_routing": table}},
    )


def test_resolve_role_routing_matches_first_skill(monkeypatch):
    _configure_role_routing(monkeypatch)
    model, provider, effort = kb.resolve_role_routing(
        ["pro-implementer", "test-driven-development"]
    )
    assert (model, provider, effort) == ("claude-opus-5", "anthropic", "medium")


def test_resolve_role_routing_no_match_returns_none(monkeypatch):
    _configure_role_routing(monkeypatch)
    assert kb.resolve_role_routing(["some-unrelated-skill"]) == (None, None, None)


def test_resolve_role_routing_no_skills_returns_none(monkeypatch):
    _configure_role_routing(monkeypatch)
    assert kb.resolve_role_routing(None) == (None, None, None)
    assert kb.resolve_role_routing([]) == (None, None, None)


def test_resolve_role_routing_no_config_returns_none(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: {}
    )
    assert kb.resolve_role_routing(["pro-implementer"]) == (None, None, None)


def test_create_task_applies_role_routing_when_unset(monkeypatch, conn):
    _configure_role_routing(monkeypatch)
    tid = kb.create_task(
        conn, title="t", assignee="pro",
        skills=["pro-reviewer", "pro-tester"],
    )
    t = kb.get_task(conn, tid)
    assert t.model_override == "claude-sonnet-5"
    assert t.provider_override == "anthropic"
    assert t.reasoning_effort == "medium"


def test_create_task_explicit_model_wins_over_role_routing(monkeypatch, conn):
    _configure_role_routing(monkeypatch)
    tid = kb.create_task(
        conn, title="t", assignee="pro",
        skills=["pro-implementer"],
        model_override="glm-5", provider_override="openrouter",
    )
    t = kb.get_task(conn, tid)
    assert t.model_override == "glm-5"
    assert t.provider_override == "openrouter"
    # Effort still fills in from the role since the caller didn't set one.
    assert t.reasoning_effort == "medium"


def test_create_task_explicit_reasoning_effort_wins_over_role_routing(
    monkeypatch, conn
):
    _configure_role_routing(monkeypatch)
    tid = kb.create_task(
        conn, title="t", assignee="pro",
        skills=["pro-implementer"],
        reasoning_effort="low",
    )
    t = kb.get_task(conn, tid)
    assert t.model_override == "claude-opus-5"
    assert t.reasoning_effort == "low"


def test_create_task_no_matching_skill_leaves_defaults_unset(monkeypatch, conn):
    _configure_role_routing(monkeypatch)
    tid = kb.create_task(
        conn, title="t", assignee="pro", skills=["some-other-skill"],
    )
    t = kb.get_task(conn, tid)
    assert t.model_override is None
    assert t.provider_override is None
    assert t.reasoning_effort is None


def test_create_task_first_matching_skill_order_wins(monkeypatch, conn):
    _configure_role_routing(monkeypatch)
    tid = kb.create_task(
        conn, title="t", assignee="pro",
        skills=["pro-reviewer", "pro-implementer"],
    )
    t = kb.get_task(conn, tid)
    assert t.model_override == "claude-sonnet-5"  # pro-reviewer, listed first
