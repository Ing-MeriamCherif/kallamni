from services import llm as module


def test_examples_are_only_sent_for_darija(monkeypatch):
    sent = []

    class Response:
        status_code = 200

        def json(self):
            return {"message": {"content": "ok"}}

    monkeypatch.setattr(module, "KEEP_ALIVE", "5m")
    monkeypatch.setattr(module.requests, "post", lambda url, json, timeout: sent.append(json) or Response())
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    module.llm("Bonjour", "fr", history)
    module.llm("عسلامة", "ar-darija", history)
    french, darija = (s["messages"] for s in sent)
    assert len(french) == 4
    assert darija[1:7] == module.DARIJA_EXAMPLES and darija[7:9] == history
