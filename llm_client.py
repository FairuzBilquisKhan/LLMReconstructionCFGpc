import os
import time
import requests
from typing import Any, List, Dict, Tuple


class MLXClient:
    """Simple OpenAI-compatible server client (vLLM, MLX, etc.)"""

    def __init__(
        self,
        base_url: str = None,
        model: str = None,
        max_tokens: int = None,
        temperature: float = None,
        timeout: float = None,
        api_key: str = None,
    ):
        self.base_url = base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.max_tokens = int(max_tokens or os.environ.get("LLM_MAX_TOKENS", 12000))
        self.temperature = float(temperature or os.environ.get("LLM_TEMPERATURE", 0.2))
        self.timeout = float(timeout or os.environ.get("LLM_TIMEOUT", 720.0))
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
        self.frequency_penalty = float(os.environ.get("LLM_FREQUENCY_PENALTY", 0.3))
        # Per-call metadata from the most recent call(): finish_reason, wall-clock
        # timestamps, response id. Exposed here rather than in call()'s return so
        # the (text, usage) contract every existing caller relies on is unchanged.
        self.last_meta: Dict[str, Any] = {}

    def sampling_params(self) -> Dict[str, Any]:
        """What this client will actually send — recorded per run so a trajectory
        says which settings produced it (the old logs never captured these)."""
        return {
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "frequency_penalty": self.frequency_penalty,
            "timeout": self.timeout,
        }

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def test_connection(self) -> bool:
        """Test if the LLM server is reachable.
        Any HTTP response (even 401/403) means the server is up.
        Only a connection error means it is truly unreachable."""
        try:
            resp = requests.get(
                f"{self.base_url}/models",
                headers=self._headers(),
                timeout=10,
            )
            return resp.status_code < 500
        except Exception:
            return False

    def call(self, messages: List[Dict[str, str]]) -> Tuple[str, Dict[str, int]]:
        """Call the chat/completions endpoint.

        Returns (text, usage). `usage` mirrors the API's `usage` object — typically
        {'prompt_tokens', 'completion_tokens', 'total_tokens'} — or {} if the server
        doesn't surface it (some local servers omit the field). On error, returns
        an error string as the text and {} for usage.

        Tries max_tokens first (compatible with vLLM, MLX, and older OpenAI models).
        If the server rejects it with an 'unsupported parameter' error, retries
        with max_completion_tokens (required by newer OpenAI models such as o-series
        and gpt-5).
        """
        url = f"{self.base_url}/chat/completions"
        started = time.time()
        self.last_meta = {"finish_reason": None, "request_ts": started,
                          "response_ts": None, "latency_s": None,
                          "response_id": None, "created": None, "error": None}
        base_payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "frequency_penalty": self.frequency_penalty,
            "stream": False,
        }

        for tokens_key in ("max_tokens", "max_completion_tokens"):
            payload = {**base_payload, tokens_key: self.max_tokens}
            try:
                resp = requests.post(
                    url,
                    json=payload,
                    headers=self._headers(),
                    timeout=self.timeout,
                )
            except requests.exceptions.Timeout:
                self._finish(started, error="timeout")
                return "Error: Request timeout", {}
            except Exception as e:
                self._finish(started, error=str(e))
                return f"Error: {str(e)}", {}

            if resp.status_code == 200:
                data = resp.json()
                choice = (data.get("choices") or [{}])[0] or {}
                msg = choice.get("message") or {}
                # `content` can be present-but-null on reasoning models (the
                # answer/CoT lands in `reasoning_content`); coerce None -> "".
                text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
                usage = data.get("usage") or {}
                # finish_reason == 'length' means the server cut the generation off
                # at max_tokens. Without it a truncated answer is indistinguishable
                # from a wrong one, which silently corrupts any reasoning metric.
                self._finish(started, finish_reason=choice.get("finish_reason"),
                             response_id=data.get("id"), created=data.get("created"))
                return text, usage

            # Retry with max_completion_tokens if this model doesn't support max_tokens
            if resp.status_code == 400 and "max_tokens" in resp.text:
                continue

            self._finish(started, error=f"http_{resp.status_code}")
            return f"Error: {resp.status_code} - {resp.text[:120]}", {}

        self._finish(started, error=f"http_{resp.status_code}")
        return f"Error: {resp.status_code} - {resp.text[:120]}", {}

    def _finish(self, started: float, finish_reason: str = None,
                response_id: str = None, created: int = None,
                error: str = None) -> None:
        now = time.time()
        self.last_meta.update({
            "finish_reason": finish_reason, "response_ts": now,
            "latency_s": round(now - started, 3), "response_id": response_id,
            "created": created, "error": error,
        })
