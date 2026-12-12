from __future__ import annotations

import base64
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)


@dataclass
class ModelUsage:
    provider: str
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class UsageTracker:
    """Tracks token and call counts across models for evaluation/usage_report.md."""

    by_model: dict[str, ModelUsage] = field(default_factory=dict)

    def record(self, provider: str, model: str, input_tokens: int, output_tokens: int) -> None:
        key = f"{provider}:{model}"
        if key not in self.by_model:
            self.by_model[key] = ModelUsage(provider=provider, model=model)
        u = self.by_model[key]
        u.calls += 1
        u.input_tokens += max(0, int(input_tokens or 0))
        u.output_tokens += max(0, int(output_tokens or 0))

    def totals(self) -> dict[str, int]:
        return {
            "calls": sum(u.calls for u in self.by_model.values()),
            "input_tokens": sum(u.input_tokens for u in self.by_model.values()),
            "output_tokens": sum(u.output_tokens for u in self.by_model.values()),
            "total_tokens": sum(u.total_tokens for u in self.by_model.values()),
        }


def parse_model_spec(model_spec: str) -> tuple[str, str]:
    """Parse 'provider:model_name' (defaults to gemini if no prefix)."""
    if ":" in model_spec:
        provider, model = model_spec.split(":", 1)
        provider = provider.strip().lower()
        if provider in ("gemini", "groq", "openrouter"):
            return provider, model.strip()
    return "gemini", model_spec.strip()


def _is_transient_error(exc: Exception) -> bool:
    """Return True for rate limits (429) and transient server errors (503/502/504)."""
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "429",
            "503",
            "502",
            "504",
            "unavailable",
            "high demand",
            "overloaded",
            "rate limit",
            "resource exhausted",
            "quota",
            "too many requests",
            "temporarily",
            "timed out",
            "10054",
            "forcibly closed",
            "connection reset",
            "readerror",
        )
    )


class LLMClient:
    """Unified free-tier LLM/VLM client for Gemini, Groq, and OpenRouter."""

    def __init__(
        self,
        model_spec: str = "gemini:gemini-2.5-flash",
        usage_tracker: Optional[UsageTracker] = None,
        max_retries: int = 5,
        base_delay: float = 2.0,
    ) -> None:
        self.provider, self.model = parse_model_spec(model_spec)
        self.usage = usage_tracker if usage_tracker is not None else UsageTracker()
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._client: Any = None

    def _get_gemini_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not api_key or api_key == "your_gemini_api_key_here":
                raise RuntimeError("GEMINI_API_KEY is missing in environment/.env")
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
        return self._client

    def _get_openai_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            if self.provider == "groq":
                api_key = os.getenv("GROQ_API_KEY", "").strip()
                if not api_key or api_key == "your_groq_api_key_here":
                    raise RuntimeError("GROQ_API_KEY is missing in environment/.env")
                self._client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
            elif self.provider == "openrouter":
                api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
                if not api_key or api_key == "your_openrouter_api_key_here":
                    raise RuntimeError("OPENROUTER_API_KEY is missing in environment/.env")
                self._client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
            else:
                raise ValueError(f"Unsupported OpenAI-compatible provider: {self.provider}")
        return self._client

    def _retry(self, fn):
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                if not _is_transient_error(exc) or attempt == self.max_retries - 1:
                    if _is_transient_error(exc):
                        print(
                            f"[Error] {self.provider}:{self.model} failed after "
                            f"{self.max_retries} attempts ({exc}). Please retry later.",
                            flush=True,
                        )
                    raise
                delay = self.base_delay * (2**attempt) + random.uniform(0.1, 1.0)
                print(
                    f"[Retry {attempt + 1}/{self.max_retries}] {self.provider}:{self.model} "
                    f"busy/rate-limited; retrying in {delay:.1f}s...",
                    flush=True,
                )
                time.sleep(delay)
        raise last_exc  # pragma: no cover

    def generate_json(
        self,
        prompt: str,
        schema_cls: Type[T],
        image_paths: Optional[list[str | Path]] = None,
        system_instruction: Optional[str] = None,
    ) -> T:
        """Tool-less structured JSON generation (used for Stage 1 untrusted extraction)."""
        if self.provider == "gemini":
            return self._gemini_generate_json(prompt, schema_cls, image_paths, system_instruction)
        return self._openai_generate_json(prompt, schema_cls, image_paths, system_instruction)

    def _gemini_generate_json(
        self,
        prompt: str,
        schema_cls: Type[T],
        image_paths: Optional[list[str | Path]],
        system_instruction: Optional[str],
    ) -> T:
        from google.genai import types
        from PIL import Image

        client = self._get_gemini_client()
        contents: list[Any] = [prompt]
        for p in image_paths or []:
            path = Path(p)
            if path.exists():
                contents.append(Image.open(path))

        # Try disabling thinking tokens on fast structured extraction / repair calls if supported
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "response_schema": schema_cls,
            "temperature": 0.0,
        }
        try:
            config = types.GenerateContentConfig(
                **cfg_kwargs,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            )
        except Exception:
            config = types.GenerateContentConfig(**cfg_kwargs)

        def _call():
            return client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )

        try:
            resp = self._retry(_call)
        except Exception as exc:
            if "thinking" in str(exc).lower():
                config = types.GenerateContentConfig(**cfg_kwargs)
                resp = self._retry(_call)
            else:
                raise
        meta = getattr(resp, "usage_metadata", None)
        if meta is not None:
            self.usage.record(
                self.provider,
                self.model,
                getattr(meta, "prompt_token_count", 0) or 0,
                getattr(meta, "candidates_token_count", 0) or 0,
            )
        else:
            self.usage.record(self.provider, self.model, 0, 0)

        return schema_cls.model_validate_json(resp.text)

    def _openai_generate_json(
        self,
        prompt: str,
        schema_cls: Type[T],
        image_paths: Optional[list[str | Path]],
        system_instruction: Optional[str],
    ) -> T:
        client = self._get_openai_client()
        user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in image_paths or []:
            path = Path(p)
            if path.exists():
                b64 = base64.b64encode(path.read_bytes()).decode("ascii")
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                )

        schema_hint = json.dumps(schema_cls.model_json_schema(), indent=2)
        sys_msg = (system_instruction or "") + (
            f"\n\nReturn ONLY valid JSON matching this schema:\n{schema_hint}"
        )

        messages = [
            {"role": "system", "content": sys_msg.strip()},
            {"role": "user", "content": user_content if len(user_content) > 1 else prompt},
        ]

        def _call():
            return client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.0,
            )

        resp = self._retry(_call)
        u = getattr(resp, "usage", None)
        self.usage.record(
            self.provider,
            self.model,
            getattr(u, "prompt_tokens", 0) if u else 0,
            getattr(u, "completion_tokens", 0) if u else 0,
        )
        raw_text = resp.choices[0].message.content or "{}"
        return schema_cls.model_validate_json(raw_text)

    def run_with_python_tool(
        self,
        prompt: str,
        system_instruction: str,
        python_tool: Any,
        max_tool_turns: int = 10,
    ) -> str:
        """Run a multi-turn tool-calling loop with `run_python(code)` and return final text."""
        if self.provider == "gemini":
            return self._gemini_tool_loop(prompt, system_instruction, python_tool, max_tool_turns)
        return self._openai_tool_loop(prompt, system_instruction, python_tool, max_tool_turns)

    def _gemini_tool_loop(
        self,
        prompt: str,
        system_instruction: str,
        python_tool: Any,
        max_tool_turns: int,
    ) -> str:
        from google.genai import types

        client = self._get_gemini_client()

        def run_python(code: str) -> str:
            """Execute Python code in a read-only sandbox with DATA preloaded. Print results to stdout."""
            res = python_tool.run(code)
            return json.dumps(res, ensure_ascii=False)

        run_python_decl = types.FunctionDeclaration(
            name="run_python",
            description="Execute Python code in a read-only sandbox with DATA preloaded. Print results to stdout.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python script to run"}
                },
                "required": ["code"],
            },
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[types.Tool(function_declarations=[run_python_decl])],
            temperature=0.0,
        )

        contents: list[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]

        for _ in range(max_tool_turns + 1):
            resp = self._retry(
                lambda: client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
            )
            meta = getattr(resp, "usage_metadata", None)
            self.usage.record(
                self.provider,
                self.model,
                getattr(meta, "prompt_token_count", 0) if meta else 0,
                getattr(meta, "candidates_token_count", 0) if meta else 0,
            )

            if not getattr(resp, "candidates", None):
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="No candidate returned. Please call run_python or return ONLY the final JSON decision.")],
                    )
                )
                continue

            candidate = resp.candidates[0]
            if candidate.content is None:
                finish_reason = getattr(candidate, "finish_reason", "unknown")
                print(
                    f"[Warn] {self.provider}:{self.model} returned empty content (finish_reason={finish_reason}); nudging...",
                    flush=True,
                )
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text="Your previous turn returned empty content or a malformed tool call. Please call run_python with valid Python code or return ONLY the final JSON decision."
                            )
                        ],
                    )
                )
                continue

            contents.append(candidate.content)

            fn_calls = [
                p.function_call
                for p in (candidate.content.parts or [])
                if getattr(p, "function_call", None) is not None
            ]
            if not fn_calls:
                return resp.text or ""

            tool_parts = []
            for fc in fn_calls:
                args = dict(fc.args or {})
                result_str = run_python(str(args.get("code", "")))
                tool_parts.append(
                    types.Part.from_function_response(
                        name=fc.name,
                        response={"result": result_str},
                    )
                )
            contents.append(types.Content(role="user", parts=tool_parts))

        # Force final JSON answer if tool budget exhausted
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text="Tool budget reached. Return ONLY the final JSON decision now.")],
            )
        )
        final_config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.0,
        )
        resp = self._retry(
            lambda: client.models.generate_content(
                model=self.model,
                contents=contents,
                config=final_config,
            )
        )
        meta = getattr(resp, "usage_metadata", None)
        self.usage.record(
            self.provider,
            self.model,
            getattr(meta, "prompt_token_count", 0) if meta else 0,
            getattr(meta, "candidates_token_count", 0) if meta else 0,
        )
        return resp.text or ""

    def _openai_tool_loop(
        self,
        prompt: str,
        system_instruction: str,
        python_tool: Any,
        max_tool_turns: int,
    ) -> str:
        client = self._get_openai_client()
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "run_python",
                    "description": "Execute Python code in a read-only sandbox with DATA preloaded. Print results to stdout.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string", "description": "Python script to run"}
                        },
                        "required": ["code"],
                    },
                },
            }
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt},
        ]

        for turn in range(max_tool_turns + 1):
            try:
                resp = self._retry(
                    lambda: client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        tools=tools,
                        temperature=0.0,
                    )
                )
            except Exception as exc:
                err_lower = str(exc).lower()
                if any(
                    tok in err_lower
                    for tok in (
                        "failed to parse tool call arguments",
                        "tool_use_failed",
                        "tool call validation failed",
                        "not in request.tools",
                    )
                ):
                    print(
                        f"[Warn] {self.provider}:{self.model} produced malformed tool-call JSON; nudging...",
                        flush=True,
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous tool call failed JSON argument parsing. "
                                "Keep `code` short (use inspect_request() or 1-3 simple lines with single quotes, no complex escaping) "
                                "or return ONLY the final JSON decision."
                            ),
                        }
                    )
                    continue
                raise
            u = getattr(resp, "usage", None)
            self.usage.record(
                self.provider,
                self.model,
                getattr(u, "prompt_tokens", 0) if u else 0,
                getattr(u, "completion_tokens", 0) if u else 0,
            )
            msg = resp.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))

            tool_calls = getattr(msg, "tool_calls", None) or []
            if not tool_calls:
                return msg.content or ""

            for tc in tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                res = python_tool.run(str(args.get("code", "")))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(res, ensure_ascii=False),
                    }
                )

        messages.append(
            {
                "role": "user",
                "content": (
                    "Tool budget reached. Do NOT call any more tools. "
                    "Return ONLY the final JSON decision now based on the results already observed."
                ),
            }
        )
        try:
            resp = self._retry(
                lambda: client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    tool_choice="none",
                    response_format={"type": "json_object"},
                    temperature=0.0,
                )
            )
        except Exception:
            # Summarize observed tool outputs and use a tool-free system prompt so the model cannot try to call tools
            tool_outputs = [
                m["content"] for m in messages if m.get("role") == "tool" and m.get("content")
            ][-3:]
            observed = "\n\n".join(tool_outputs)
            clean_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a financial decision JSON formatter. "
                        "You have NO tools available. Do NOT attempt to call any function or tool. "
                        "Return ONLY a single valid JSON object matching the requested schema."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"{prompt}\n\n"
                        f"Observed Python tool outputs:\n{observed}\n\n"
                        "Return ONLY the final JSON decision object."
                    ),
                },
            ]
            resp = self._retry(
                lambda: client.chat.completions.create(
                    model=self.model,
                    messages=clean_messages,
                    response_format={"type": "json_object"},
                    temperature=0.0,
                )
            )
        u = getattr(resp, "usage", None)
        self.usage.record(
            self.provider,
            self.model,
            getattr(u, "prompt_tokens", 0) if u else 0,
            getattr(u, "completion_tokens", 0) if u else 0,
        )
        return resp.choices[0].message.content or ""
