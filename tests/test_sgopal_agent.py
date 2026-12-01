"""Test the coding agent's Responses API loop without live requests."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents590 import sgopal_agent
from agents590.contracts import RunContext
from agents590.sgopal_agent import StarterAgent


def _function_call(name: str, arguments: dict[str, str], call_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        type="function_call",
        name=name,
        arguments=json.dumps(arguments),
        call_id=call_id,
    )


class MockResponses:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = iter(responses)
        self.requests: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> SimpleNamespace:
        self.requests.append(kwargs)
        return next(self._responses)


class MockClient:
    def __init__(self, responses: MockResponses) -> None:
        self.responses = responses

    async def __aenter__(self) -> "MockClient":
        return self

    async def __aexit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        return None


class MockSettings:
    model = "test-deployment"

    def __init__(self, client: MockClient) -> None:
        self._client = client

    def create_async_client(self) -> MockClient:
        return self._client


def test_run_uses_mocked_responses_and_executes_file_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill = tmp_path / "skills" / "fix-python"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: fix-python\ndescription: Fix Python bugs.\n---\nFULL_BODY_SENTINEL\n"
    )
    source = tmp_path / "age.py"
    source.write_text("def describe_age(age):\n    return 'Age: ' + age\n", encoding="utf-8")
    responses = MockResponses(
        [
            SimpleNamespace(
                output=[_function_call("read_file", {"path": "age.py"}, "call_read")],
                output_text="",
            ),
            SimpleNamespace(
                output=[
                    _function_call(
                        "write_file",
                        {
                            "path": "age.py",
                            "content": 'def describe_age(age):\n    return f"Age: {age}"\n',
                        },
                        "call_write",
                    )
                ],
                output_text="",
            ),
            SimpleNamespace(output=[], output_text="Updated age.py."),
        ]
    )
    agent = StarterAgent()
    settings = MockSettings(MockClient(responses))
    monkeypatch.setattr(agent, "provider_settings", lambda context: settings)

    answer = asyncio.run(
        agent.run("Fix describe_age so it accepts an integer.", RunContext(cwd=tmp_path))
    )

    assert answer == "Updated age.py."
    assert source.read_text(encoding="utf-8") == (
        'def describe_age(age):\n    return f"Age: {age}"\n'
    )
    assert len(responses.requests) == 3
    first_request = responses.requests[0]
    assert first_request["model"] == "test-deployment"
    instructions = first_request["instructions"]
    assert isinstance(instructions, str)
    assert "Fix Python bugs." in instructions
    assert "skills/fix-python/SKILL.md" in instructions
    assert "FULL_BODY_SENTINEL" not in instructions
    assert all(request["instructions"] == instructions for request in responses.requests)
    assert first_request["store"] is False
    assert first_request["background"] is False
    tools = first_request["tools"]
    assert isinstance(tools, list)
    assert len(tools) == 4

    second_input = responses.requests[1]["input"]
    assert isinstance(second_input, list)
    function_call_item = second_input[1]
    function_output_item = second_input[2]
    assert isinstance(function_call_item, dict)
    assert isinstance(function_output_item, dict)
    assert function_call_item["type"] == "function_call"
    assert "def describe_age(age)" in function_output_item["output"]


def test_run_reports_attempt_to_escape_task_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside_file = tmp_path.parent / "outside.txt"
    outside_file.write_text("private", encoding="utf-8")
    responses = MockResponses(
        [
            SimpleNamespace(
                output=[_function_call("read_file", {"path": "../outside.txt"}, "call_escape")],
                output_text="",
            ),
            SimpleNamespace(output=[], output_text="I cannot read outside the task directory."),
        ]
    )
    agent = StarterAgent()
    monkeypatch.setattr(
        agent, "provider_settings", lambda context: MockSettings(MockClient(responses))
    )

    answer = asyncio.run(agent.run("Inspect the parent directory.", RunContext(cwd=tmp_path)))

    follow_up_input = responses.requests[1]["input"]
    assert isinstance(follow_up_input, list)
    tool_output_item = follow_up_input[2]
    assert isinstance(tool_output_item, dict)
    tool_output = tool_output_item["output"]
    assert answer == "I cannot read outside the task directory."
    assert isinstance(tool_output, str)
    assert "must stay inside" in tool_output
    assert "private" not in tool_output


def test_run_shell_does_not_forward_api_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_environment: dict[str, str] = {}

    def fake_run(
        command: str,
        *,
        cwd: Path,
        shell: bool,
        capture_output: bool,
        check: bool,
        env: dict[str, str],
        text: bool,
        timeout: int,
    ) -> SimpleNamespace:
        assert command == "pytest -q"
        assert cwd == tmp_path
        assert shell is True
        captured_environment.update(env)
        return SimpleNamespace(stdout="1 passed", stderr="", returncode=0)

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-openai-key")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "synthetic-azure-key")
    monkeypatch.setattr(sgopal_agent.subprocess, "run", fake_run)

    result = sgopal_agent.run_tool(tmp_path, "run_shell", json.dumps({"command": "pytest -q"}))

    assert result == "Shell exit code: 0\n1 passed"
    assert "OPENAI_API_KEY" not in captured_environment
    assert "AZURE_OPENAI_API_KEY" not in captured_environment


def test_run_shell_supports_shell_syntax_and_working_directory(tmp_path: Path) -> None:
    result = sgopal_agent.run_tool(
        tmp_path,
        "run_shell",
        json.dumps({"command": "printf hello | tr a-z A-Z > result.txt && cat result.txt"}),
    )
    assert result == "Shell exit code: 0\nHELLO"
    assert (tmp_path / "result.txt").read_text() == "HELLO"


def test_run_shell_returns_stderr_and_nonzero_exit(tmp_path: Path) -> None:
    result = sgopal_agent.run_tool(
        tmp_path, "run_shell", json.dumps({"command": "printf failure >&2; exit 7"})
    )
    assert result == "Shell exit code: 7\nfailure"


@pytest.mark.parametrize("arguments", [{}, {"command": 42}])
def test_run_shell_requires_a_string_command(tmp_path: Path, arguments: dict[str, object]) -> None:
    result = sgopal_agent.run_tool(tmp_path, "run_shell", json.dumps(arguments))
    assert result == "Tool error: Tool argument 'command' must be a string."


def test_run_shell_reports_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def timeout(*args: object, **kwargs: object) -> None:
        raise sgopal_agent.subprocess.TimeoutExpired("command", 120)

    monkeypatch.setattr(sgopal_agent.subprocess, "run", timeout)
    result = sgopal_agent.run_tool(tmp_path, "run_shell", '{"command": "sleep 300"}')
    assert result == "Command exceeded the 120-second timeout."


@pytest.fixture(autouse=True)
def disable_inherited_atif(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTS590_ATIF_PATH", raising=False)


def _mock_agent(monkeypatch: pytest.MonkeyPatch, responses: list[SimpleNamespace]) -> StarterAgent:
    agent = StarterAgent()
    monkeypatch.setattr(
        agent,
        "provider_settings",
        lambda context: MockSettings(MockClient(MockResponses(responses))),
    )
    return agent


@pytest.mark.parametrize("destination", [None, ""])
def test_atif_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destination: str | None
) -> None:
    if destination is not None:
        monkeypatch.setenv("AGENTS590_ATIF_PATH", destination)
    agent = _mock_agent(monkeypatch, [SimpleNamespace(output=[], output_text="Done.")])
    assert asyncio.run(agent.run("Finish", RunContext(cwd=tmp_path))) == "Done."
    assert list(tmp_path.iterdir()) == []


def test_atif_records_calls_results_and_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Deliberately place the log outside the working directory.
    task = tmp_path / "task"
    task.mkdir()
    log = tmp_path / "logs" / "trajectory.json"
    monkeypatch.setenv("AGENTS590_ATIF_PATH", str(log))
    calls = [
        _function_call("write_file", {"path": "hello.txt", "content": "hello"}, "write"),
        _function_call("read_file", {"path": "hello.txt"}, "read"),
    ]
    responses = [
        SimpleNamespace(
            output=calls,
            output_text="Working.",
            usage=SimpleNamespace(
                input_tokens=100,
                output_tokens=20,
                input_tokens_details=SimpleNamespace(cached_tokens=40),
            ),
        ),
        SimpleNamespace(
            output=[],
            output_text="Done.",
            usage=SimpleNamespace(
                input_tokens=150,
                output_tokens=10,
                input_tokens_details=SimpleNamespace(cached_tokens=60),
            ),
        ),
    ]
    executions: list[str] = []
    original = sgopal_agent.run_tool

    def track_tool(task_root: Path, name: str, arguments: str) -> str:
        executions.append(name)
        return original(task_root, name, arguments)

    monkeypatch.setattr(sgopal_agent, "run_tool", track_tool)
    agent = _mock_agent(monkeypatch, responses)
    assert asyncio.run(agent.run("Write hello", RunContext(cwd=task))) == "Done."
    document = json.loads(log.read_text())
    steps = document["steps"]
    assert [step["step_id"] for step in steps] == [1, 2, 3]
    assert [step["source"] for step in steps] == ["user", "agent", "agent"]
    assert [step["message"] for step in steps] == ["Write hello", "Working.", "Done."]
    assert document["agent"]["name"] == "sgopal_agent"
    assert document["agent"]["model_name"] == "test-deployment"
    assert document["session_id"]
    assert steps[1]["tool_calls"] == [
        {
            "tool_call_id": "write",
            "function_name": "write_file",
            "arguments": {"path": "hello.txt", "content": "hello"},
        },
        {"tool_call_id": "read", "function_name": "read_file", "arguments": {"path": "hello.txt"}},
    ]
    assert steps[1]["observation"]["results"] == [
        {"source_call_id": "write", "content": "Wrote hello.txt."},
        {"source_call_id": "read", "content": "hello"},
    ]
    assert executions == ["write_file", "read_file"]
    assert steps[1]["metrics"] == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "cached_tokens": 40,
    }
    assert document["final_metrics"] == {
        "total_prompt_tokens": 250,
        "total_completion_tokens": 30,
        "total_cached_tokens": 100,
    }


@pytest.mark.parametrize("usage", [None, SimpleNamespace(input_tokens=5, output_tokens=2)])
def test_atif_missing_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, usage: SimpleNamespace | None
) -> None:
    log = tmp_path / "trajectory.json"
    monkeypatch.setenv("AGENTS590_ATIF_PATH", str(log))
    agent = _mock_agent(monkeypatch, [SimpleNamespace(output=[], output_text="Done", usage=usage)])
    asyncio.run(agent.run("Finish", RunContext(cwd=tmp_path)))
    document = json.loads(log.read_text())
    if usage is None:
        assert "metrics" not in document["steps"][1]
        assert document["final_metrics"] == {}
    else:
        assert document["final_metrics"] == {
            "total_prompt_tokens": 5,
            "total_completion_tokens": 2,
        }


@pytest.mark.parametrize("failure", ["api", "limit"])
def test_atif_saves_partial_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    log = tmp_path / "trajectory.json"
    monkeypatch.setenv("AGENTS590_ATIF_PATH", str(log))
    call = _function_call("read_file", {"path": "missing"}, "read")
    first = SimpleNamespace(output=[call], output_text="Checking")
    agent = _mock_agent(monkeypatch, [])
    api_error = RuntimeError("API unavailable")

    class FailingResponses(MockResponses):
        async def create(self, **kwargs: object) -> SimpleNamespace:
            if not self.requests:
                self.requests.append(kwargs)
                return first
            raise api_error

    monkeypatch.setattr(
        agent, "provider_settings", lambda context: MockSettings(MockClient(FailingResponses([])))
    )
    if failure == "limit":
        monkeypatch.setattr(sgopal_agent, "MAX_TOOL_CALLS", 0)
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(agent.run("Inspect", RunContext(cwd=tmp_path)))
    if failure == "api":
        assert caught.value is api_error
    else:
        assert "exceeded its limit" in str(caught.value)
    steps = json.loads(log.read_text())["steps"]
    assert len(steps) == 2
    assert steps[1]["tool_calls"][0]["tool_call_id"] == "read"
    results = steps[1]["observation"]["results"]
    if failure == "api":
        assert "Tool error" in results[0]["content"]
    else:
        assert results == []


@pytest.mark.parametrize("api_failure", [False, True])
def test_atif_write_failure_preserves_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    api_failure: bool,
) -> None:
    # A directory cannot be overwritten with a JSON file, even when running as root.
    monkeypatch.setenv("AGENTS590_ATIF_PATH", str(tmp_path))
    agent = _mock_agent(monkeypatch, [SimpleNamespace(output=[], output_text="Done")])
    error = RuntimeError("Original API error")
    if api_failure:

        class BrokenResponses(MockResponses):
            async def create(self, **kwargs: object) -> SimpleNamespace:
                raise error

        monkeypatch.setattr(
            agent,
            "provider_settings",
            lambda context: MockSettings(MockClient(BrokenResponses([]))),
        )
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(agent.run("Finish", RunContext(cwd=tmp_path)))
        assert caught.value is error
    else:
        assert asyncio.run(agent.run("Finish", RunContext(cwd=tmp_path))) == "Done"
    assert "could not write ATIF" in capsys.readouterr().err


def _team_response(message: str = "", calls: tuple[SimpleNamespace, ...] = ()) -> SimpleNamespace:
    return SimpleNamespace(
        output=list(calls),
        output_text=message,
        usage=SimpleNamespace(input_tokens=10, output_tokens=2),
    )


def test_fixed_hands_plan_and_review_to_lead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agents590.collaboration import UNCOpenAISettings
    from agents590.sanjana_katie_agent_fixed import FixedAgent

    responses = MockResponses(
        [
            _team_response("Plan the change."),
            _team_response("Draft is ready."),
            _team_response("Check the edge case."),
            _team_response("Revision complete."),
        ]
    )
    monkeypatch.setattr(
        UNCOpenAISettings, "from_env", lambda **kwargs: MockSettings(MockClient(responses))
    )
    path = tmp_path / "trajectory.json"
    monkeypatch.setenv("AGENTS590_ATIF_PATH", str(path))

    assert asyncio.run(FixedAgent().run("Implement a change.", RunContext(tmp_path))) == (
        "Revision complete."
    )

    trace = json.loads(path.read_text())
    assert [step["extra"]["role"] for step in trace["steps"][1:]] == [
        "planner",
        "lead",
        "reviewer",
        "lead",
    ]
    assert "Plan the change." in str(responses.requests[1]["input"])
    assert "Check the edge case." in str(responses.requests[3]["input"])
    assert trace["extra"]["team_size"] == 3
    assert trace["final_metrics"]["total_prompt_tokens"] == 40


@pytest.mark.parametrize(("cap", "requested", "recruited"), [(None, 0, 0), (None, 3, 2), (5, 5, 4)])
def test_adaptive_delegation_cap_and_nested_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cap: int | None,
    requested: int,
    recruited: int,
) -> None:
    from agents590.collaboration import UNCOpenAISettings
    from agents590.sanjana_katie_agent_adaptive import AdaptiveAgent

    monkeypatch.delenv("AGENTS590_MAX_AGENTS", raising=False)
    if cap is not None:
        monkeypatch.setenv("AGENTS590_MAX_AGENTS", str(cap))
    calls = tuple(
        _function_call(
            "delegate",
            {"role": "compatibility specialist", "assignment": f"Check {i}"},
            f"call-{i}",
        )
        for i in range(requested)
    )
    script = [_team_response(calls=calls)] if calls else []
    for index in range(recruited):
        script.extend(
            [
                _team_response(calls=(_function_call("list_files", {}, f"read-{index}"),)),
                _team_response(f"Finding {index}"),
            ]
        )
    script.append(_team_response("Done."))
    responses = MockResponses(script)
    monkeypatch.setattr(
        UNCOpenAISettings, "from_env", lambda **kwargs: MockSettings(MockClient(responses))
    )
    path = tmp_path / "trajectory.json"
    monkeypatch.setenv("AGENTS590_ATIF_PATH", str(path))

    assert asyncio.run(AdaptiveAgent().run("Implement a change.", RunContext(tmp_path))) == "Done."

    trace = json.loads(path.read_text())
    assert trace["extra"]["team_size"] == recruited + 1
    assert trace["final_metrics"]["total_prompt_tokens"] == 10 * len(script)
    if calls:
        results = trace["steps"][1]["observation"]["results"]
        assert [result["source_call_id"] for result in results] == [
            f"call-{i}" for i in range(requested)
        ]
        assert results[0]["content"] == "Finding 0"
        assert "Delegation denied" in results[-1]["content"]
