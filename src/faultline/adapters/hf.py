"""Local transformers adapter.

torch and transformers are imported lazily: the harness itself must stay installable without a
GPU stack, and only this adapter needs one.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Sequence

from .base import Capabilities
from ..runner.client import Completion

_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for index, match in enumerate(_TOOL_CALL.findall(text)):
        try:
            payload = json.loads(match)
        except json.JSONDecodeError:
            continue
        if not payload.get("name"):
            continue
        calls.append(
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {
                    "name": payload["name"],
                    "arguments": json.dumps(payload.get("arguments", {}), ensure_ascii=False),
                },
            }
        )
    return calls


class HFAdapter:
    name = "hf"
    capabilities = Capabilities(tools=True, seed=False, max_context=8192)

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        max_new_tokens: int = 512,
        max_context: int = 6144,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = Path(model_path).name
        self.capabilities = Capabilities(tools=True, seed=False, max_context=max_context)
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map={"": device}, trust_remote_code=True
        )
        self.model.eval()
        self.calls = 0

    def render(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> str:
        return self.tokenizer.apply_chat_template(
            list(messages), tools=list(tools) or None, add_generation_prompt=True, tokenize=False
        )

    def complete(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> Completion:
        import torch

        started = time.perf_counter()
        prompt = self.render(messages, tools)
        encoded = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=self.capabilities.max_context
        ).to(self.device)
        with torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        generated = output[0][encoded["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        self.calls += 1
        calls = parse_tool_calls(text)
        message: dict[str, Any] = {"role": "assistant", "content": text if not calls else ""}
        if calls:
            message["tool_calls"] = calls
        return Completion(
            message=message,
            prompt_tokens=int(encoded["input_ids"].shape[1]),
            completion_tokens=int(generated.shape[0]),
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
