import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rsi.core.llm import CachedLLM, OpenAICompatLLM, get_llm, price_per_mtok


class _Server:
    def __init__(self, script):
        """``script``: list of (status, body dict) consumed per request; the last repeats."""
        self.script, self.requests, self.paths = list(script), [], []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                outer.requests.append(json.loads(self.rfile.read(n)))
                outer.paths.append(self.path)
                i = min(len(outer.requests) - 1, len(outer.script) - 1)
                status, body = outer.script[i]
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _ok(text="hello", p=11, c=5, finish="stop"):
    return 200, {
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": p, "completion_tokens": c},
    }


@pytest.fixture
def serve():
    servers = []

    def make(script):
        s = _Server(script)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()


def test_completion_request_and_usage(serve):
    s = serve([_ok("hi there", 11, 5)])
    llm = OpenAICompatLLM(
        "m1", base_url=s.url, temperature=0.3, extra_body={"chat_template_kwargs": {"enable_thinking": False}}
    )
    r = llm.complete("question", system="be brief", max_tokens=77, role="r")
    assert r.ok and r.text == "hi there" and r.model == "m1"
    assert (r.usage.calls, r.usage.input_tokens, r.usage.output_tokens, r.usage.cost_usd) == (1, 11, 5, 0.0)
    assert r.raw["stop_reason"] == "stop"
    assert s.paths == ["/v1/chat/completions"]
    req = s.requests[0]
    assert req["model"] == "m1" and req["max_tokens"] == 77 and req["temperature"] == 0.3
    assert req["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "question"}]
    assert req["chat_template_kwargs"] == {"enable_thinking": False}
    assert llm.meter.by_role["r"].input_tokens == 11
    assert llm.meter.total().cost_usd == 0.0


def test_default_system_and_max_tokens(serve):
    s = serve([_ok()])
    OpenAICompatLLM("m", base_url=s.url, max_tokens=123).complete("p")
    assert s.requests[0]["messages"][0]["role"] == "system"
    assert s.requests[0]["max_tokens"] == 123


def test_retry_on_5xx_then_success(serve):
    s = serve([(503, {"error": "busy"}), (500, {"error": "x"}), _ok("done")])
    llm = OpenAICompatLLM("m", base_url=s.url, retries=3, backoff_s=0)
    r = llm.complete("p")
    assert r.ok and r.text == "done" and len(s.requests) == 3


def test_5xx_exhausted_returns_error(serve):
    s = serve([(500, {"error": "boom"})])
    r = OpenAICompatLLM("m", base_url=s.url, retries=2, backoff_s=0).complete("p")
    assert not r.ok and "500" in r.error and r.text == "" and len(s.requests) == 2


def test_4xx_not_retried(serve):
    s = serve([(400, {"error": "bad"})])
    r = OpenAICompatLLM("m", base_url=s.url, retries=3, backoff_s=0).complete("p")
    assert not r.ok and "400" in r.error and len(s.requests) == 1


def test_connection_refused_is_error():
    srv = _Server([_ok()])
    url = srv.url
    srv.close()
    r = OpenAICompatLLM("m", base_url=url, retries=2, backoff_s=0, timeout_s=2).complete("p")
    assert not r.ok and r.error


def test_malformed_body_is_error(serve):
    s = serve([(200, {"nope": 1})])
    r = OpenAICompatLLM("m", base_url=s.url, retries=1, backoff_s=0).complete("p")
    assert not r.ok


def test_missing_usage_is_estimated(serve):
    s = serve([(200, {"choices": [{"message": {"content": "abcdefgh"}}]})])
    r = OpenAICompatLLM("m", base_url=s.url).complete("promptpr")
    assert r.ok and r.usage.output_tokens == 2 and r.usage.input_tokens > 0


def test_name_distinguishes_model_host_and_extra():
    a = OpenAICompatLLM("m1", base_url="http://127.0.0.1:8080")
    b = OpenAICompatLLM("m2", base_url="http://127.0.0.1:8080")
    c = OpenAICompatLLM("m1", base_url="http://127.0.0.1:9090")
    d = OpenAICompatLLM(
        "m1", base_url="http://127.0.0.1:8080", extra_body={"chat_template_kwargs": {"enable_thinking": False}}
    )
    assert len({a.name, b.name, c.name, d.name}) == 4
    assert "m1" in a.name and "127.0.0.1:8080" in a.name


def test_cache_keys_differ_per_model(serve, tmp_path):
    s = serve([_ok("A"), _ok("B")])
    c1 = CachedLLM(OpenAICompatLLM("m1", base_url=s.url), tmp_path)
    c2 = CachedLLM(OpenAICompatLLM("m2", base_url=s.url), tmp_path)
    assert c1._key("p", None, None, None) != c2._key("p", None, None, None)
    assert c1.complete("p").text == "A"
    assert c1.complete("p").text == "A" and c1.hits == 1
    assert c2.complete("p").text == "B"
    assert len(s.requests) == 2


def test_get_llm_spec_parsing():
    llm = get_llm("local:mlx-community/Qwen3-4B-4bit@http://127.0.0.1:8081")
    assert isinstance(llm, OpenAICompatLLM)
    assert llm.model == "mlx-community/Qwen3-4B-4bit" and llm.base_url == "http://127.0.0.1:8081"
    d = get_llm("local:foo/bar")
    assert d.model == "foo/bar" and d.base_url == "http://127.0.0.1:8080"
    assert (
        get_llm(
            "local:m@http://h:1/",
        ).base_url
        == "http://h:1"
    )
    with pytest.raises(ValueError):
        get_llm("local:")


def test_get_llm_cache_wrap(tmp_path):
    llm = get_llm("local:m@http://127.0.0.1:8080", cache_dir=str(tmp_path / "c"), timeout_s=5)
    assert isinstance(llm, CachedLLM) and isinstance(llm.inner, OpenAICompatLLM) and llm.inner.timeout_s == 5


def test_zero_cost_and_price_lookup_safe(serve):
    assert price_per_mtok("mlx-community/Qwen3-4B-4bit") is None
    s = serve([_ok(p=1000000, c=1000000)])
    llm = OpenAICompatLLM("mlx-community/Qwen3-4B-4bit", base_url=s.url)
    r = llm.complete("p")
    assert r.usage.cost_usd == 0.0 and llm.meter.total().cost_usd == 0.0
