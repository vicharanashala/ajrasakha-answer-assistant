from __future__ import annotations

import os
import threading

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

ENCODER = os.getenv("AUTHORTOOL_ENCODER", "BAAI/bge-m3")
MAX_TOKENS = 1024
_lock = threading.Lock()
_cache: dict[str, object] = {}


class Unavailable(RuntimeError):
    pass


def _load(kind: str, name: str):
    key = f"{kind}:{name}"
    with _lock:
        if key not in _cache:
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
            except ImportError as err:
                raise Unavailable("pip install transformers (torch is required too)") from err
            try:
                tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
                model = AutoModel.from_pretrained(name, local_files_only=True)
            except OSError as err:
                raise Unavailable(f"model {name} is not in the local Hugging Face cache") from err
            model.eval()
            if torch.cuda.is_available():
                model = model.half().to("cuda")
            else:
                torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
            _cache[key] = (tok, model, torch)
        return _cache[key]


class Encoder:
    def __init__(self, name: str = ENCODER):
        self.name = name
        self.tok, self.model, self.torch = _load("encoder", name)

    def encode(self, texts: list[str], batch: int = 8) -> np.ndarray:
        out = []
        device = next(self.model.parameters()).device
        if device.type == "cuda":
            batch = max(batch, 32)
        with self.torch.inference_mode():
            for i in range(0, len(texts), batch):
                enc = self.tok(texts[i:i + batch], padding=True, truncation=True, max_length=MAX_TOKENS,
                               return_tensors="pt").to(device)
                cls = self.model(**enc).last_hidden_state[:, 0]
                out.append(self.torch.nn.functional.normalize(cls, dim=-1).float().cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, 1024), dtype=np.float32)

