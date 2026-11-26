"""Thin wrapper around the OpenAI Responses API, plus an offline FakeLLM.

Every call goes through `json()` with a strict JSON schema (structured outputs),
so the app never has to parse free text. Token use and latency are recorded.
"""
from __future__ import annotations
import json
import os
import re
import time
from dataclasses import dataclass, field
from .text import tokenize


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    seconds: float = 0.0
    log: list = field(default_factory=list)

    def add(self, step: str, inp: int, out: int, cached: int, secs: float):
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.cached_tokens += cached
        self.seconds += secs
        self.log.append({"step": step, "input_tokens": inp, "output_tokens": out,
                         "cached_tokens": cached, "seconds": round(secs, 3)})

    def cost(self) -> float | None:
        """USD, only if prices are set in .env (per 1M tokens). Never guessed."""
        pin, pout = os.getenv("PRICE_INPUT_PER_M"), os.getenv("PRICE_OUTPUT_PER_M")
        if not (pin and pout):
            return None
        return (self.input_tokens * float(pin) + self.output_tokens * float(pout)) / 1e6

    def as_dict(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cached_tokens": self.cached_tokens,
                "seconds": round(self.seconds, 3), "cost_usd": self.cost(), "steps": self.log}


class OpenAILLM:
    """Responses API with structured outputs."""

    def __init__(self, model: str, client=None):
        from openai import OpenAI
        self.client = client or OpenAI()
        self.model = model
        self.effort = os.getenv("DOCQA_REASONING_EFFORT")      # e.g. low / medium, for reasoning models

    def check_model(self) -> None:
        try:
            self.client.models.retrieve(self.model)
        except Exception as e:      # noqa: BLE001
            raise SystemExit(
                f"Model '{self.model}' is not available to this API key ({e.__class__.__name__}). "
                "Set OPENAI_MODEL in .env to a model listed at https://platform.openai.com/docs/models"
            ) from e

    def json(self, step: str, instructions: str, user: str, schema: dict, usage: Usage,
             max_output_tokens: int = 1200) -> dict:
        kwargs = dict(
            model=self.model,
            instructions=instructions,                 # static part first -> prompt caching
            input=user,
            text={"format": {"type": "json_schema", "name": step, "schema": schema, "strict": True}},
            max_output_tokens=max_output_tokens,
            store=False,
            prompt_cache_key=f"docqa-{step}",
        )
        if self.effort:
            kwargs["reasoning"] = {"effort": self.effort}
        t0 = time.perf_counter()
        r = self.client.responses.create(**kwargs)
        secs = time.perf_counter() - t0
        u = r.usage
        cached = getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0
        usage.add(step, u.input_tokens, u.output_tokens, cached, secs)
        return json.loads(r.output_text)


class FakeLLM:
    """Deterministic stand-in used by the tests and the offline demo.

    It answers with the passage sentence that overlaps the question most, so the
    whole pipeline (retrieval, prompting, citation checks, API, MCP) can be run
    and tested without a key. It is not a language model and is not used for
    any quality number in the README.
    """
    model = "fake-extractive"

    def check_model(self) -> None:
        pass

    def json(self, step, instructions, user, schema, usage: Usage, max_output_tokens=1200):
        usage.add(step, len(instructions.split()) + len(user.split()), 30, 0, 0.0)
        if step == "rewrite":
            q = re.search(r"<question>(.*?)</question>", user, re.S).group(1).strip()
            return {"queries": [q]}
        if step == "rerank":
            ids = re.findall(r'<passage id="([^"]+)"', user)
            return {"ranking": [{"id": i, "relevance": 2} for i in ids]}
        if step == "judge":
            return {"verdict": "correct", "reason": "fake"}
        # answer
        q = re.search(r"<question>(.*?)</question>", user, re.S).group(1)
        qt = set(tokenize(q))
        best = (0, None, None)
        for pid, attrs, body in re.findall(r'<passage id="([^"]+)"([^>]*)>(.*?)</passage>', user, re.S):
            if 'flagged="true"' in attrs:          # follow rule 5: never use flagged passages
                continue
            for sent in re.split(r"(?<=[.!?])\s+|\n", body):
                sent = sent.strip(" -|*")
                score = len(qt & set(tokenize(sent)))
                if score > best[0]:
                    best = (score, pid, sent)
        if best[0] < 2:
            return {"status": "not_found", "answer": "", "citations": [], "conflicts": "", "confidence": "low"}
        return {"status": "answered", "answer": best[2], "conflicts": "", "confidence": "medium",
                "citations": [{"id": best[1], "quote": best[2]}]}


def make_llm(settings):
    if settings.has_key:
        return OpenAILLM(settings.model)
    return FakeLLM()
