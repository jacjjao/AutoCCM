from types import SimpleNamespace

import pytest

from autoccm.config import AutoCCMConfig, ConfigError
from autoccm.llm_client import LLMUnavailableError, OpenAIClient, create_llm_client

ANSWER = {
    "status": "completed",
    "output": [
        {"type": "web_search_call", "action": {"type": "search", "queries": ["DHT22"]}},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]},
    ],
}


class Responses:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def client(answer=ANSWER):
    responses = Responses(answer)
    return OpenAIClient(AutoCCMConfig(), client=SimpleNamespace(responses=responses)), responses


def test_search_is_off_and_nothing_is_stored_by_default():
    llm, responses = client()
    result = llm.generate([{"role": "user", "content": "x"}], json_schema={"name": "s"})
    assert result.output == "hi" and result.actions[0].queries == ("DHT22",)
    call = responses.calls[0]
    assert call["store"] is False and "tools" not in call
    assert call["text"] == {"format": {"name": "s"}}


def test_search_is_enabled_only_on_request():
    llm, responses = client()
    llm.generate([{"role": "user", "content": "x"}], allow_web_search=True)
    assert responses.calls[0]["tools"] == [{"type": "web_search"}]


@pytest.mark.parametrize("answer", [RuntimeError("sk-secret prompt text"), {"status": "failed"}, "text"])
def test_provider_errors_are_generic(answer, caplog):
    with pytest.raises(LLMUnavailableError) as caught:
        client(answer)[0].generate([{"role": "user", "content": "x"}])
    assert "secret" not in str(caught.value) and "secret" not in caplog.text


def test_missing_key_is_reported_without_a_request():
    with pytest.raises(LLMUnavailableError, match="OPENAI_API_KEY"):
        create_llm_client(AutoCCMConfig())


def test_configuration_reads_a_secret_file(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    path = tmp_path / "key"
    path.write_text("sk-file\n")
    monkeypatch.setenv("OPENAI_API_KEY_FILE", str(path))
    config = AutoCCMConfig.from_env()
    assert config.openai_api_key == "sk-file" and "sk-file" not in repr(config)
    assert config.allow_web_search is False
    monkeypatch.setenv("OPENAI_API_KEY", "sk-direct")
    with pytest.raises(ConfigError):
        AutoCCMConfig.from_env()


@pytest.mark.parametrize(("name", "value"), [("AUTOCCM_LLM_TIMEOUT_SECONDS", "x"), ("AUTOCCM_ALLOW_WEB_SEARCH", "maybe")])
def test_malformed_configuration_names_only_the_variable(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError, match=name):
        AutoCCMConfig.from_env()
