"""LLaDA-8B-Instruct wrapper. The transformers 5 compatibility shim comes from llada-span-repair."""

from __future__ import annotations

import inspect
from pathlib import Path

import torch


def _patch_for_transformers_v5(cls: type) -> None:
    """LLaDA's remote code predates transformers 5: add the tied-weights attribute and tie_weights kwargs."""
    if not hasattr(cls, "all_tied_weights_keys"):
        cls.all_tied_weights_keys = {}
    params = inspect.signature(cls.tie_weights).parameters
    if "missing_keys" not in params and not any(p.kind == p.VAR_KEYWORD for p in params.values()):
        original = cls.tie_weights
        cls.tie_weights = lambda self, *args, **kwargs: original(self)


class LLaDA:
    """The model interface the harness needs: `logits`, `encode_prompt`, `decode` and the special ids."""

    def __init__(self, model_dir: str | Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        from transformers import AutoConfig, AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        path = str(model_dir)
        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        cls = get_class_from_dynamic_module(config.auto_map["AutoModelForCausalLM"], path)
        _patch_for_transformers_v5(cls)
        # use_kernels=False: on CUDA, transformers 5 otherwise swaps layers for kernels fetched from the Hub,
        # which fails on offline compute nodes.
        model = cls.from_pretrained(path, config=config, dtype=dtype, use_kernels=False)
        self._setup(model.to(device).eval(), AutoTokenizer.from_pretrained(path, trust_remote_code=True))

    def _setup(self, model, tokenizer) -> None:
        self.model, self.tokenizer = model, tokenizer
        self.device = next(model.parameters()).device
        self.vocab_size = int(model.config.vocab_size)
        self.mask_id = int(model.config.mask_token_id)
        eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        self.eos_ids = tuple(sorted({int(model.config.eos_token_id), int(eot)}))
        self._window: slice | None = None
        self.model.model.transformer.ff_out.register_forward_pre_hook(self._slice_hidden)

    def _slice_hidden(self, _module, args):
        # Project only the block we need: full [B, L, V] logits would be several GB per call.
        return (args[0][:, self._window], *args[1:])

    @torch.no_grad()
    def logits(self, x: torch.Tensor, start: int, end: int) -> torch.Tensor:
        """[B, end - start, V] float32 logits. Rows share one length, so no padding mask is needed."""
        self._window = slice(start, end)
        return self.model(input_ids=x, use_cache=False).logits.float()

    def all_logits(self, x: torch.Tensor) -> torch.Tensor:
        """[B, L, V] float32 logits, as LLaDA's own generate expects them."""
        return self.logits(x, 0, x.shape[1])

    def encode_prompt(self, prompt: str) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
        )
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)
