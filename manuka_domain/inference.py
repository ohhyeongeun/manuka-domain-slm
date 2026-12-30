"""Pure-PyTorch KV-Cache inference & streaming engine for ManukaDomainGPT + LoRA adapters."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Protocol, Tuple

import torch
import torch.nn.functional as F

from .config import LoRAConfig, ModelConfig
from .model import ManukaDomainGPT, inject_lora, merge_lora

_SENTENCE_END_CHARS = (".", "!", "?", "…", "~", "。", "다")


class TokenizerAdapter(Protocol):
    name: str
    vocab_size: int
    pad_id: int
    bos_id: int
    sep_id: int
    eos_id: int
    unk_id: int

    def encode(self, text: str) -> List[int]: ...

    def decode(self, ids: List[int]) -> str: ...


class ByteFallbackTokenizer:
    """UTF-8 byte-level tokenizer matching train_lora.SimpleByteTokenizer."""

    def __init__(self, vocab_size: int = 300) -> None:
        self.name = "byte-fallback"
        self.vocab_size = max(vocab_size, 261)
        self.pad_id = 0
        self.bos_id = 1
        self.sep_id = 2
        self.eos_id = 3
        self.unk_id = 4

    def encode(self, text: str) -> List[int]:
        return [b + 5 for b in text.encode("utf-8")]

    def decode(self, ids: List[int]) -> str:
        raw = bytes(i - 5 for i in ids if 5 <= i <= 260)
        return raw.decode("utf-8", errors="ignore")


class SentencePieceTokenizer:
    """Wrapper around sentencepiece.SentencePieceProcessor compatible with Manuka checkpoints."""

    def __init__(self, model_path: str | Path) -> None:
        import sentencepiece as spm

        path = Path(model_path)
        self.sp = spm.SentencePieceProcessor(model_file=str(path))
        self.name = f"sentencepiece:{path.name}"
        self.vocab_size = int(self.sp.get_piece_size())
        self.pad_id = int(self.sp.pad_id()) if self.sp.pad_id() >= 0 else 0
        self.bos_id = int(self.sp.bos_id()) if self.sp.bos_id() >= 0 else 1
        sep_candidate = int(self.sp.piece_to_id("<sep>"))
        self.sep_id = sep_candidate if sep_candidate >= 0 and sep_candidate != self.sp.unk_id() else 2
        self.eos_id = int(self.sp.eos_id()) if self.sp.eos_id() >= 0 else 3
        self.unk_id = int(self.sp.unk_id()) if self.sp.unk_id() >= 0 else 4

    def encode(self, text: str) -> List[int]:
        return list(self.sp.encode(text, out_type=int))

    def decode(self, ids: List[int]) -> str:
        special = {self.pad_id, self.bos_id, self.sep_id, self.eos_id}
        filtered = [int(i) for i in ids if int(i) not in special and 0 <= int(i) < self.vocab_size]
        return str(self.sp.decode(filtered))


def load_tokenizer(spm_path: str | Path | None = None, fallback_vocab_size: int = 300) -> TokenizerAdapter:
    if spm_path and Path(spm_path).is_file():
        return SentencePieceTokenizer(spm_path)
    return ByteFallbackTokenizer(vocab_size=fallback_vocab_size)


@dataclass
class GenerationConfig:
    max_new_tokens: int = 192
    min_new_tokens: int = 1
    temperature: float = 0.72
    top_k: int = 60
    top_p: float = 0.88
    repetition_penalty: float = 1.12
    no_repeat_ngram_size: int = 4
    eos_requires_sentence_end: bool = False
    seed: Optional[int] = None


@dataclass
class GenerationResult:
    text: str
    token_count: int
    prompt_tokens: int
    elapsed_seconds: float
    device: str
    stop_reason: str
    adapter_loaded: bool
    tokenizer_name: str


def resolve_device(device: Optional[str] = None) -> torch.device:
    if device in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def _banned_ngram_tokens(sequence: List[int], ngram_size: int) -> List[int]:
    if ngram_size <= 1 or len(sequence) < ngram_size - 1:
        return []
    prefix_len = ngram_size - 1
    prefix = tuple(sequence[-prefix_len:])
    banned: List[int] = []
    for idx in range(len(sequence) - ngram_size + 1):
        if tuple(sequence[idx : idx + prefix_len]) == prefix:
            banned.append(sequence[idx + prefix_len])
    return banned


def _sample_next_token(
    logits: torch.Tensor,
    generated_ids: List[int],
    tokenizer: TokenizerAdapter,
    cfg: GenerationConfig,
    rng: Optional[torch.Generator],
    decoded_so_far: str,
) -> int:
    # logits: 1D tensor of shape (vocab_size,)
    scores = logits.float().clone()

    # Never emit structural control tokens other than EOS
    for special_id in (tokenizer.pad_id, tokenizer.bos_id, tokenizer.sep_id, tokenizer.unk_id):
        if 0 <= special_id < scores.numel():
            scores[special_id] = float("-inf")

    # Enforce min_new_tokens and optional sentence-end EOS guard
    if len(generated_ids) < cfg.min_new_tokens:
        if 0 <= tokenizer.eos_id < scores.numel():
            scores[tokenizer.eos_id] = float("-inf")
    elif cfg.eos_requires_sentence_end:
        stripped = decoded_so_far.rstrip()
        if not stripped or not stripped.endswith(_SENTENCE_END_CHARS):
            if 0 <= tokenizer.eos_id < scores.numel():
                scores[tokenizer.eos_id] = float("-inf")

    # Repetition penalty (CTRL style)
    if cfg.repetition_penalty > 1.0 and generated_ids:
        for tok_id in set(generated_ids):
            if 0 <= tok_id < scores.numel():
                if scores[tok_id] > 0:
                    scores[tok_id] /= cfg.repetition_penalty
                else:
                    scores[tok_id] *= cfg.repetition_penalty

    # No-repeat n-gram blocking
    if cfg.no_repeat_ngram_size > 1 and generated_ids:
        for banned_id in _banned_ngram_tokens(generated_ids, cfg.no_repeat_ngram_size):
            if 0 <= banned_id < scores.numel():
                scores[banned_id] = float("-inf")

    # Greedy fallback if temperature <= 0
    if cfg.temperature <= 0.0:
        return int(torch.argmax(scores).item())

    scores = scores / max(cfg.temperature, 1e-5)

    # Top-k filtering
    if 0 < cfg.top_k < scores.numel():
        top_vals, _ = torch.topk(scores, cfg.top_k)
        cutoff = top_vals[-1]
        scores = torch.where(scores < cutoff, torch.full_like(scores, float("-inf")), scores)

    # Top-p (nucleus) filtering
    if 0.0 < cfg.top_p < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True)
        probs = F.softmax(sorted_scores, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove_mask = cumulative > cfg.top_p
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        sorted_scores = sorted_scores.masked_fill(remove_mask, float("-inf"))
        scores = torch.full_like(scores, float("-inf"))
        scores.scatter_(0, sorted_indices, sorted_scores)

    probs = F.softmax(scores, dim=-1)
    if torch.isnan(probs).any() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(logits).item())
    next_id = torch.multinomial(probs, num_samples=1, generator=rng)
    return int(next_id.item())


class ManukaDomainGenerator:
    """KV-Cache autoregressive generator for ManukaDomainGPT with LoRA adapter support."""

    def __init__(
        self,
        model: ManukaDomainGPT,
        tokenizer: TokenizerAdapter,
        device: Optional[str] = "auto",
        adapter_loaded: bool = False,
        adapter_merged: bool = False,
        base_ckpt: Optional[str] = None,
        adapter_path: Optional[str] = None,
    ) -> None:
        self.device = resolve_device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.adapter_loaded = adapter_loaded
        self.adapter_merged = adapter_merged
        self.base_ckpt = base_ckpt
        self.adapter_path = adapter_path

    @classmethod
    def from_paths(
        cls,
        base_ckpt: str | Path | None = None,
        adapter_path: str | Path | None = None,
        spm_path: str | Path | None = None,
        device: str = "auto",
        merge_adapter: bool = True,
    ) -> "ManukaDomainGenerator":
        """Load ManukaDomainGPT + optional LoRA adapter + SentencePiece (or byte) tokenizer."""
        base_file = Path(base_ckpt) if base_ckpt else None
        adapter_file = Path(adapter_path) if adapter_path else None
        spm_file = Path(spm_path) if spm_path else None

        adapter_meta: Dict[str, Any] = {}
        if adapter_file and adapter_file.is_file():
            meta_file = adapter_file.with_name(f"{adapter_file.stem}_config.json")
            if meta_file.is_file():
                adapter_meta = json.loads(meta_file.read_text(encoding="utf-8"))

        # Determine ModelConfig priority: base_ckpt/config.json -> adapter_config -> 0611 compat / tiny
        cfg: Optional[ModelConfig] = None
        if base_file and base_file.is_file():
            cfg_file = base_file.parent / "config.json"
            if cfg_file.is_file():
                cfg = ModelConfig.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))
            elif "model_config" in adapter_meta:
                cfg = ModelConfig.from_dict(adapter_meta["model_config"])
            else:
                cfg = ModelConfig.manuka_0611_compat()
        elif "model_config" in adapter_meta:
            cfg = ModelConfig.from_dict(adapter_meta["model_config"])

        tokenizer = load_tokenizer(
            spm_file,
            fallback_vocab_size=cfg.vocab_size if cfg is not None else 300,
        )
        if cfg is None:
            cfg = ModelConfig(
                vocab_size=tokenizer.vocab_size,
                d_model=256,
                n_layers=4,
                n_heads=4,
                n_kv_heads=2,
                d_ff=512,
                max_seq_len=512,
            )

        model = ManukaDomainGPT(cfg)
        if base_file and base_file.is_file():
            state = torch.load(base_file, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            model.load_state_dict(state, strict=False)

        adapter_loaded = False
        adapter_merged = False
        if adapter_file and adapter_file.is_file():
            lora_dict = adapter_meta.get("lora_config", {})
            valid_lora = {k: v for k, v in lora_dict.items() if k in LoRAConfig.__dataclass_fields__}
            lora_cfg = LoRAConfig(**valid_lora) if valid_lora else LoRAConfig()
            inject_lora(model, lora_cfg)
            adapter_state = torch.load(adapter_file, map_location="cpu", weights_only=True)
            model.load_state_dict(adapter_state, strict=False)
            adapter_loaded = True
            if merge_adapter:
                merge_lora(model)
                adapter_merged = True

        return cls(
            model=model,
            tokenizer=tokenizer,
            device=device,
            adapter_loaded=adapter_loaded,
            adapter_merged=adapter_merged,
            base_ckpt=str(base_file) if base_file and base_file.is_file() else None,
            adapter_path=str(adapter_file) if adapter_file and adapter_file.is_file() else None,
        )

    def info(self) -> Dict[str, Any]:
        cfg = self.model.cfg
        return {
            "device": str(self.device),
            "parameters": self.model.count_parameters(),
            "vocab_size": cfg.vocab_size,
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads,
            "max_seq_len": cfg.max_seq_len,
            "tokenizer": self.tokenizer.name,
            "base_ckpt_loaded": self.base_ckpt is not None,
            "adapter_loaded": self.adapter_loaded,
            "adapter_merged": self.adapter_merged,
        }

    def _prepare_prompt_ids(self, prompt: str, max_new_tokens: int) -> List[int]:
        raw_ids = self.tokenizer.encode(prompt)
        max_ctx = self.model.cfg.max_seq_len
        # Reserve space for BOS, SEP, and at least 1 generated token
        budget = max(max_ctx - max(min(max_new_tokens, max_ctx - 3), 1) - 2, 1)
        if len(raw_ids) > budget:
            raw_ids = raw_ids[-budget:]
        return [self.tokenizer.bos_id] + raw_ids + [self.tokenizer.sep_id]

    @torch.no_grad()
    def _decode_steps(
        self,
        prompt: str,
        gen_cfg: Optional[GenerationConfig] = None,
    ) -> Iterator[Tuple[str, int, str]]:
        """Yields (text_delta, total_generated_tokens, stop_reason_if_done)."""
        cfg = gen_cfg or GenerationConfig()
        prompt_ids = self._prepare_prompt_ids(prompt, cfg.max_new_tokens)
        max_ctx = self.model.cfg.max_seq_len

        rng: Optional[torch.Generator] = None
        if cfg.seed is not None:
            rng = torch.Generator(device=self.device)
            rng.manual_seed(int(cfg.seed))

        # Prefill phase: compute KV caches once across the full prompt
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        logits, _, kv_caches = self.model(input_tensor)
        next_logits = logits[0, -1, :]

        generated_ids: List[int] = []
        emitted_text = ""
        stop_reason = "max_new_tokens"

        for _ in range(cfg.max_new_tokens):
            if len(prompt_ids) + len(generated_ids) >= max_ctx:
                stop_reason = "context_limit"
                break

            next_id = _sample_next_token(
                next_logits,
                generated_ids=generated_ids,
                tokenizer=self.tokenizer,
                cfg=cfg,
                rng=rng,
                decoded_so_far=emitted_text,
            )
            if next_id == self.tokenizer.eos_id:
                stop_reason = "eos"
                break

            generated_ids.append(next_id)
            full_text = self.tokenizer.decode(generated_ids)
            delta = full_text[len(emitted_text) :]
            emitted_text = full_text
            yield delta, len(generated_ids), ""

            # Single-token incremental KV-Cache decode step
            if len(prompt_ids) + len(generated_ids) >= max_ctx:
                stop_reason = "context_limit"
                break
            step_input = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
            logits, _, kv_caches = self.model(step_input, kv_caches=kv_caches)
            next_logits = logits[0, -1, :]

        yield "", len(generated_ids), stop_reason

    def stream_generate(
        self,
        prompt: str,
        gen_cfg: Optional[GenerationConfig] = None,
    ) -> Iterator[str]:
        """Stream decoded UTF-8 text chunks token-by-token using KV-Cache."""
        for delta, _, _ in self._decode_steps(prompt, gen_cfg=gen_cfg):
            if delta:
                yield delta

    def generate(
        self,
        prompt: str,
        gen_cfg: Optional[GenerationConfig] = None,
    ) -> GenerationResult:
        """Run full KV-Cache generation and return text with latency and telemetry."""
        cfg = gen_cfg or GenerationConfig()
        prompt_ids = self._prepare_prompt_ids(prompt, cfg.max_new_tokens)
        start = time.perf_counter()
        chunks: List[str] = []
        token_count = 0
        stop_reason = "max_new_tokens"

        for delta, count, reason in self._decode_steps(prompt, gen_cfg=cfg):
            if delta:
                chunks.append(delta)
            token_count = count
            if reason:
                stop_reason = reason

        elapsed = time.perf_counter() - start
        return GenerationResult(
            text="".join(chunks),
            token_count=token_count,
            prompt_tokens=len(prompt_ids),
            elapsed_seconds=elapsed,
            device=str(self.device),
            stop_reason=stop_reason,
            adapter_loaded=self.adapter_loaded,
            tokenizer_name=self.tokenizer.name,
        )
