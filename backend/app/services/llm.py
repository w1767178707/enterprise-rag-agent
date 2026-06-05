import json
import re
import httpx
from ..config import Settings


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.real_requests = 0
        self.failed_requests = 0
        self.last_error = ""
        self.recent_calls: list[dict] = []

    async def chat(self, messages: list[dict], json_mode: bool = False, purpose: str = "rag") -> dict:
        if not self.settings.llm_api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is required")
        url = self.settings.llm_base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": self.settings.llm_temperature,
            "max_tokens": self.settings.llm_max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            self.real_requests += 1
            content = data["choices"][0]["message"].get("content", "")
            usage = data.get("usage", {})
            self._record(purpose, "ok", usage, "")
            return {"content": content, "used_llm": True, "model": self.settings.llm_model, "error": "", "usage": usage}
        except Exception as exc:
            self.failed_requests += 1
            self.last_error = str(exc)
            self._record(purpose, "error", {}, self.last_error)
            raise

    def parse_json(self, text: str) -> dict:
        try:
            return json.loads(text)
        except Exception:
            match = re.search(r"\{[\s\S]*\}", text)
            if match:
                try:
                    return json.loads(match.group(0))
                except Exception:
                    return {}
        return {}

    def _record(self, purpose: str, status: str, usage: dict, error: str) -> None:
        self.recent_calls.append({"purpose": purpose, "status": status, "usage": usage, "error": error})
        self.recent_calls = self.recent_calls[-20:]
