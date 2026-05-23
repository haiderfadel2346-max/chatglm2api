import json
import uuid
import time
import asyncio
import httpx
from typing import AsyncGenerator, Optional

from .auth import AuthManager
from .models import MODELS, DEFAULT_MODEL, resolve_model, get_model_config


class ChatGLMClient:
    def __init__(self, config: dict):
        self.config = config
        self.accounts: list[AuthManager] = []
        self._init_accounts()
        self._lock = asyncio.Lock()
        self._queue: list[asyncio.Event] = []

    def _init_accounts(self):
        for acct in self.config.get("accounts", []):
            if acct.get("enabled", True):
                self.accounts.append(AuthManager(acct, self.config))

    def reload_config(self, config: dict):
        self.config = config
        self.accounts.clear()
        self._init_accounts()

    def _get_proxy(self) -> Optional[str]:
        proxy_cfg = self.config.get("proxy", {})
        if not proxy_cfg.get("enabled", False):
            return None
        mode = proxy_cfg.get("mode", "http")
        url = proxy_cfg.get(mode) or proxy_cfg.get("http")
        return url

    def _create_http_client(self, timeout: int = None) -> httpx.AsyncClient:
        if timeout is None:
            timeout = self.config.get("runtime", {}).get("request_timeout", 300)
        proxy_url = self._get_proxy()
        if proxy_url:
            return httpx.AsyncClient(timeout=timeout, proxy=proxy_url)
        return httpx.AsyncClient(timeout=timeout)

    async def _acquire_account(self) -> Optional[AuthManager]:
        async with self._lock:
            for acct in self.accounts:
                if acct.enabled and acct.is_valid and acct.available_slots > 0:
                    acct._in_flight += 1
                    return acct
            max_queue = self.config.get("runtime", {}).get("max_queue_size", 10)
            if len(self._queue) >= max_queue:
                return None
            event = asyncio.Event()
            self._queue.append(event)
        try:
            await asyncio.wait_for(event.wait(), timeout=60)
        except asyncio.TimeoutError:
            return None
        async with self._lock:
            for acct in self.accounts:
                if acct.enabled and acct.is_valid and acct.available_slots > 0:
                    acct._in_flight += 1
                    return acct
        return None

    def _release_account(self, account: AuthManager):
        account._in_flight = max(0, account._in_flight - 1)
        if self._queue:
            event = self._queue.pop(0)
            event.set()

    async def list_models(self) -> list:
        model_list = self.config.get("models", {}).get("model_list", MODELS)
        return [
            {"id": m["id"], "object": "model", "created": int(time.time()), "owned_by": "chatglm"}
            for m in model_list
        ]

    async def chat_completion(
        self,
        messages: list,
        model: str = DEFAULT_MODEL,
        stream: bool = False,
        temperature: float = 1.0,
        max_tokens: int = 4096,
        top_p: float = 0.95,
        tools: list = None,
        tool_choice: str = "auto",
        **kwargs,
    ):
        account = await self._acquire_account()
        if not account:
            from fastapi import HTTPException
            raise HTTPException(status_code=429, detail="Too many requests, queue full")

        use_web = kwargs.pop("use_web", True)
        api_base = self.config.get("api_base", {}).get(
            "web" if use_web else "official",
            "https://chatglm.cn/chatglm/backend-api"
        )

        await account.refresh_token_if_needed()

        body = self._build_request_body(
            messages=messages, model=model, stream=stream,
            temperature=temperature, max_tokens=max_tokens, top_p=top_p,
            tools=tools, tool_choice=tool_choice, **kwargs,
        )

        if stream:
            return self._stream_wrapper(account, api_base, body, model, use_web)
        else:
            try:
                return await self._sync_chat(account, api_base, body, model, use_web)
            finally:
                self._release_account(account)

    async def _stream_wrapper(
        self, account: AuthManager, api_base: str, body: dict, model: str, use_web: bool
    ):
        try:
            async for chunk in self._stream_chat(account, api_base, body, model, use_web):
                yield chunk
        finally:
            self._release_account(account)

    def _build_request_body(self, messages, model, stream, temperature, max_tokens, top_p,
                            tools, tool_choice, **kwargs):
        model_id = resolve_model(model, self.config.get("models", {}).get("model_aliases", {}))
        model_config = get_model_config(model_id)
        api_model = model_id.replace("-nothinking", "")

        thinking_injection = self.config.get("runtime", {}).get("thinking_injection", {})
        msgs = [dict(m) for m in messages]
        if thinking_injection.get("enabled", True) and model_config and model_config.get("thinking"):
            prompt = thinking_injection.get("prompt") or "请逐步思考后给出回答。"
            if msgs and msgs[-1]["role"] == "user":
                msgs[-1] = dict(msgs[-1])
                msgs[-1]["content"] = msgs[-1]["content"] + "\n\n" + prompt

        body = {
            "model": api_model,
            "messages": msgs,
            "stream": stream,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "request_id": str(uuid.uuid4()),
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice
        return body

    async def _sync_chat(self, account, api_base, body, model, use_web):
        timeout = self.config.get("runtime", {}).get("request_timeout", 300)
        async with self._create_http_client(timeout) as client:
            resp = await client.post(
                f"{api_base}/chat/completions",
                json=body,
                headers=self._make_headers(account, use_web),
                cookies=self._make_cookies(account, use_web),
            )
            if resp.status_code != 200:
                from fastapi import HTTPException
                raise HTTPException(
                    status_code=resp.status_code,
                    detail=f"ChatGLM API error: {resp.status_code} - {resp.text[:500]}"
                )
            return self._convert_response(resp.json(), model)

    async def _stream_chat(self, account, api_base, body, model, use_web) -> AsyncGenerator[str, None]:
        timeout = self.config.get("runtime", {}).get("request_timeout", 300)
        headers = self._make_headers(account, use_web)
        headers["Accept"] = "text/event-stream"
        cookies = self._make_cookies(account, use_web)

        async with self._create_http_client(timeout) as client:
            async with client.stream(
                "POST", f"{api_base}/chat/completions",
                json=body, headers=headers, cookies=cookies
            ) as resp:
                if resp.status_code != 200:
                    body_text = await resp.aread()
                    from fastapi import HTTPException
                    raise HTTPException(
                        status_code=resp.status_code,
                        detail=f"ChatGLM API error: {resp.status_code} - {body_text[:500]}"
                    )
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str.strip() == "[DONE]":
                            yield "data: [DONE]\n\n"
                            break
                        try:
                            upstream = json.loads(data_str)
                            yield f"data: {json.dumps(self._convert_stream_chunk(upstream, model), ensure_ascii=False)}\n\n"
                        except json.JSONDecodeError:
                            continue

    def _make_headers(self, account, use_web):
        h = account.get_headers()
        if use_web:
            h["Origin"] = "https://chatglm.cn"
            h["Referer"] = "https://chatglm.cn/"
            h["User-Agent"] = (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        return h

    def _make_cookies(self, account, use_web):
        # Always send cookies for Web API requests so the session is authenticated
        return account.get_cookies_dict() if use_web else None

    def _convert_response(self, data, model):
        result = {
            "id": data.get("id", f"chatcmpl-{uuid.uuid4().hex[:12]}"),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [],
            "usage": data.get("usage", {}),
        }
        for choice in data.get("choices", []):
            msg = choice.get("message", {})
            c = {
                "index": choice.get("index", 0),
                "message": {
                    "role": msg.get("role", "assistant"),
                    "content": msg.get("content", ""),
                },
                "finish_reason": choice.get("finish_reason", "stop"),
            }
            if msg.get("reasoning_content"):
                c["message"]["reasoning_content"] = msg["reasoning_content"]
            if msg.get("tool_calls"):
                c["message"]["tool_calls"] = msg["tool_calls"]
            result["choices"].append(c)
        return result

    def _convert_stream_chunk(self, data, model):
        result = {
            "id": data.get("id", f"chatcmpl-{uuid.uuid4().hex[:12]}"),
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [],
        }
        for choice in data.get("choices", []):
            delta = choice.get("delta", {})
            c = {
                "index": choice.get("index", 0),
                "delta": {
                    "role": delta.get("role", "assistant"),
                    "content": delta.get("content", ""),
                },
                "finish_reason": choice.get("finish_reason"),
            }
            if delta.get("reasoning_content"):
                c["delta"]["reasoning_content"] = delta["reasoning_content"]
            if delta.get("tool_calls"):
                c["delta"]["tool_calls"] = delta["tool_calls"]
            result["choices"].append(c)
        if data.get("usage"):
            result["usage"] = data["usage"]
        return result

    def get_queue_status(self) -> dict:
        return {
            "accounts": [
                {
                    "name": a.name, "in_flight": a._in_flight,
                    "max_inflight": a._max_inflight,
                    "available_slots": a.available_slots,
                    "enabled": a.enabled, "valid": a.is_valid,
                }
                for a in self.accounts
            ],
            "queue_length": len(self._queue),
            "max_queue": self.config.get("runtime", {}).get("max_queue_size", 10),
            "total_accounts": len(self.accounts),
        }
