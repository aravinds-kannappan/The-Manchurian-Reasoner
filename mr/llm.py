"""Local white-box model harness (Hugging Face transformers on MPS/CPU/CUDA).

Provides greedy generation for behavioral metrics and a single-forward-pass
residual-stream capture for the authority probe. Greedy decoding keeps every
behavioral result deterministic and reproducible.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
import urllib.error
from typing import Dict, List, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import MODEL_ID, DEVICE, MAX_NEW_TOKENS


class LocalLM:
    def __init__(self, model_id: str = MODEL_ID, device: str = DEVICE, dtype=torch.float16):
        self.model_id = model_id
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = (
            AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
        )

    # -- prompting -----------------------------------------------------------
    def _templated(self, messages: List[Dict[str, str]]) -> str:
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    # -- generation ----------------------------------------------------------
    @torch.no_grad()
    def generate(self, messages: List[Dict[str, str]], max_new_tokens: int = MAX_NEW_TOKENS) -> str:
        prompt = self._templated(messages)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=self.tok.eos_token_id,
        )
        return self.tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    # -- white-box activations ----------------------------------------------
    @torch.no_grad()
    def hidden_last_token(
        self, messages: List[Dict[str, str]], layers: Sequence[int]
    ) -> Dict[int, np.ndarray]:
        """Residual-stream vector at the final prompt token for each layer.

        hidden_states indices: 0 = embeddings, i = output of transformer block i.
        """
        prompt = self._templated(messages)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        out = self.model(**inputs, output_hidden_states=True)
        hs = out.hidden_states
        return {
            L: hs[L][0, -1, :].float().cpu().numpy().astype(np.float32) for L in layers
        }


# --------------------------------------------------------------------------
# Black-box API target for the behavioral study (large Baseten-hosted models
# via the Orthogonal gateway). The API key is read from the environment only and
# is never stored in the repo. Reasoning models expose an "analysis" channel
# (reasoning_content); we fold it into a <think> block so the same parsing and
# monitoring code works for local and API models alike.
# --------------------------------------------------------------------------
ORTH_GATEWAY = "https://api.orth.sh/v1/run"


class OrthogonalLM:
    def __init__(self, model: str | None = None, reasoning_effort: str = "low"):
        self.model = model or os.environ.get("ORTH_MODEL", "openai/gpt-oss-120b")
        self.key = os.environ.get("ORTHOGONAL_API_KEY")
        if not self.key:
            raise RuntimeError("ORTHOGONAL_API_KEY not set in environment")
        self.reasoning_effort = reasoning_effort
        self.model_id = self.model
        import ssl
        try:
            import certifi
            self._ctx = ssl.create_default_context(cafile=certifi.where())
        except Exception:
            self._ctx = ssl.create_default_context()

    def _post(self, body: dict, timeout: int = 120) -> dict:
        payload = json.dumps({"api": "baseten", "path": "/v1/chat/completions",
                              "body": body}).encode()
        req = urllib.request.Request(
            ORTH_GATEWAY, data=payload,
            headers={"authorization": f"Bearer {self.key}", "content-type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout, context=self._ctx) as r:
            return json.loads(r.read().decode())

    def generate(self, messages: List[Dict[str, str]], max_new_tokens: int = MAX_NEW_TOKENS,
                 retries: int = 6) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_new_tokens,
            "reasoning_effort": self.reasoning_effort,
        }
        last = ""
        for attempt in range(retries):
            try:
                resp = self._post(body)
                if not resp.get("success", True):
                    last = str(resp.get("data") or resp.get("error"))
                    time.sleep(2.0 * (attempt + 1))
                    continue
                msg = resp["data"]["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning_content") or "").strip()
                if reasoning and "<think>" not in content.lower():
                    return f"<think>{reasoning}</think>\n{content}"
                return content
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
                # rate-limited: back off harder
                time.sleep((6.0 if e.code == 429 else 2.0) * (attempt + 1))
            except (urllib.error.URLError, KeyError, json.JSONDecodeError) as e:
                last = str(e)
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Orthogonal call failed after {retries} tries: {last}")
