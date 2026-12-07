import http.client
import io
import urllib.error

import pytest

from assistant.llm import _post, chat


def test_post_includes_provider_error_details(monkeypatch):
    error_body = b'{"error":{"message":"The model does not support this request."}}'

    def reject_request(*args, **kwargs):
        raise urllib.error.HTTPError(
            "https://example.test/v1/chat/completions",
            400,
            "Bad Request",
            {},
            io.BytesIO(error_body),
        )

    monkeypatch.setattr("urllib.request.urlopen", reject_request)

    with pytest.raises(RuntimeError, match="The model does not support this request"):
        _post(
            "https://example.test/v1/chat/completions",
            {"model": "example", "messages": []},
            {},
            1,
        )


def test_post_notes_empty_provider_error_body(monkeypatch):
    def reject_request(*args, **kwargs):
        raise urllib.error.HTTPError(
            "https://example.test/v1/chat/completions",
            400,
            "Bad Request",
            {},
            io.BytesIO(b""),
        )

    monkeypatch.setattr("urllib.request.urlopen", reject_request)

    with pytest.raises(RuntimeError, match="HTTP 400 Bad Request.*no response body"):
        _post(
            "https://example.test/v1/chat/completions",
            {"model": "example", "messages": []},
            {},
            1,
        )


@pytest.mark.parametrize("bad_key", ["sk-secret\x16value", "sk-secret\nvalue", "sk-secret\x7fvalue"])
def test_chat_rejects_control_characters_in_api_key_without_leaking_key(monkeypatch, bad_key):
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", bad_key)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("network call should not be attempted for invalid key")

    monkeypatch.setattr("urllib.request.urlopen", fail_if_called)

    with pytest.raises(RuntimeError, match="invalid control") as exc_info:
        chat([{"role": "user", "content": "Hello"}])

    assert "sk-secret" not in str(exc_info.value)


def test_chat_wraps_invalid_url_as_runtime_error(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1 with-space")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    def raise_invalid_url(*args, **kwargs):
        raise http.client.InvalidURL("URL can't contain control characters.")

    monkeypatch.setattr("urllib.request.urlopen", raise_invalid_url)

    with pytest.raises(RuntimeError, match="LLM call to .* failed"):
        chat([{"role": "user", "content": "Hello"}])


@pytest.mark.parametrize(
    ("base_url", "expected_header", "unexpected_header"),
    [
        ("https://api.groq.com/openai/v1", "Authorization", "api-key"),
        ("https://example.openai.azure.com/openai/v1", "api-key", "Authorization"),
    ],
)
def test_chat_uses_provider_specific_api_key_header(
    monkeypatch, base_url, expected_header, unexpected_header
):
    monkeypatch.setenv("LLM_BASE_URL", base_url)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    captured = {}

    def fake_post(url, body, headers, timeout):
        captured.update(headers)
        return {"choices": [{"message": {"content": "OK"}}]}

    monkeypatch.setattr("assistant.llm._post", fake_post)

    assert chat([{"role": "user", "content": "Hello"}]) == "OK"
    assert expected_header in captured
    assert unexpected_header not in captured
    assert captured["User-Agent"] == "TaranginiHRPolicyAssistant/1.0"
