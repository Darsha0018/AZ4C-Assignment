import os

import assistant.__main__ as cli
import pytest

from assistant.config import load_local_env


def test_cli_prints_answer_and_refusal(monkeypatch, capsys):
    questions = iter(["covered question", "uncovered question", "quit"])
    responses = {
        "covered question": {"answer": "Policy answer.", "section": "4.1 Casual leave"},
        "uncovered question": {
            "answer": "The handbook does not cover this. Please ask HR.",
            "section": None,
        },
    }
    monkeypatch.setattr("builtins.input", lambda _: next(questions))
    monkeypatch.setattr(cli, "answer", lambda question: responses[question])

    cli.main()

    output = capsys.readouterr().out
    assert "Policy answer." in output
    assert "Section: 4.1 Casual leave" in output
    assert "please ask HR" in output


def test_cli_reports_model_error_and_continues(monkeypatch, capsys):
    questions = iter(["question that fails", "question that works", "quit"])

    def fake_answer(question):
        if question == "question that fails":
            raise RuntimeError("LLM call failed: HTTP Error 401: Unauthorized")
        return {"answer": "It worked.", "section": "4.1 Casual leave"}

    monkeypatch.setattr("builtins.input", lambda _: next(questions))
    monkeypatch.setattr(cli, "answer", fake_answer)

    cli.main()

    output = capsys.readouterr().out
    assert "HTTP Error 401: Unauthorized" in output
    assert "Check LLM_API_KEY" in output
    assert "It worked." in output


def test_load_local_env_sets_missing_values_without_overriding_process_env(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# local settings\nRAG_MODE=llm\nLLM_MODEL='chat-model'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RAG_MODE", "rules")
    monkeypatch.delenv("LLM_MODEL", raising=False)

    load_local_env(env_file)

    assert os.environ["RAG_MODE"] == "rules"
    assert os.environ["LLM_MODEL"] == "chat-model"
    monkeypatch.delenv("LLM_MODEL")


def test_load_local_env_reports_malformed_entries(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("not-a-setting\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid .env entry"):
        load_local_env(env_file)
