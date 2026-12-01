#!/usr/bin/env python
"""Local inference client for FaultLine: transformers, one request at a time.

The package itself has no torch dependency — it talks to an OpenAI-compatible endpoint. This
script exists so the harness can be run end to end on a machine that only has a bare GPU and a
model on disk, without standing up a server.

Chat rendering uses the model's own template with `tools=`, so the tool schema the model sees
here is byte-identical to what BFCL-style evaluation would give it.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from faultline.runner.client import Completion  # noqa: E402

_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _parse_tool_calls(text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for index, match in enumerate(_TOOL_CALL.findall(text)):
        try:
            payload = json.loads(match)
        except json.JSONDecodeError:
            continue
        name = payload.get("name")
        arguments = payload.get("arguments", {})
        if not name:
            continue
        calls.append(
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            }
        )
    return calls


class LocalClient:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        max_new_tokens: int = 512,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_name = Path(model_path).name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, device_map={"": device}, trust_remote_code=True
        )
        self.model.eval()
        self.calls = 0

    @torch.inference_mode()
    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Completion:
        started = time.perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            messages, tools=tools or None, add_generation_prompt=True, tokenize=False
        )
        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=6144).to(self.device)
        output = self.model.generate(
            **encoded,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )
        generated = output[0][encoded["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        self.calls += 1

        calls = _parse_tool_calls(text)
        message: dict[str, Any] = {"role": "assistant", "content": text if not calls else ""}
        if calls:
            message["tool_calls"] = calls
        return Completion(
            message=message,
            prompt_tokens=int(encoded["input_ids"].shape[1]),
            completion_tokens=int(generated.shape[0]),
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
