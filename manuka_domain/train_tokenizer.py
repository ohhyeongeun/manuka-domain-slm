"""SentencePiece Unigram tokenizer trainer with Finance & OSINT domain special tokens.

Trains a Manuka-compatible SentencePiece model (PAD=0, BOS=1, SEP=2, EOS=3, UNK=4)
with atomic user-defined symbols for domain routing, RAG context blocks, and
multi-turn dialogue roles.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

DOMAIN_SPECIAL_TOKENS: Sequence[str] = (
    "<sep>",
    "<|domain:finance|>",
    "<|domain:osint|>",
    "<|context|>",
    "<|/context|>",
    "<|user|>",
    "<|assistant|>",
)


@dataclass
class TokenizerTrainReport:
    """Summary of a SentencePiece tokenizer training run."""

    model_path: str
    vocab_path: str
    vocab_size: int
    num_lines: int
    special_token_ids: Dict[str, int] = field(default_factory=dict)
    atomic_check_passed: bool = True

    def to_dict(self) -> Dict:
        return asdict(self)


def extract_corpus_lines(input_paths: Sequence[Path], max_line_chars: int = 8000) -> List[str]:
    """Extract normalized plain-text training lines from RAG JSONL, SFT JSONL, or TXT files."""
    lines: List[str] = []
    for raw_path in input_paths:
        path = Path(raw_path)
        if not path.is_file():
            continue

        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for raw in f:
                    raw = raw.strip()
                    if not raw:
                        continue
                    row = json.loads(raw)
                    # SFT JSONL record format
                    if "instruction" in row and "response" in row:
                        domain = row.get("domain", "finance")
                        ctx = (row.get("context") or "").strip()
                        inst = (row.get("instruction") or "").strip()
                        resp = (row.get("response") or "").strip()
                        segments = [f"<|domain:{domain}|>"]
                        if ctx:
                            segments.append(f"<|context|> {ctx} <|/context|>")
                        segments.append(f"<|user|> {inst}")
                        segments.append(f"<|assistant|> {resp}")
                        text = " ".join(segments)
                    # RAG corpus JSONL record format
                    elif "title" in row or "content" in row:
                        domain = row.get("domain", "finance")
                        title = (row.get("title") or "").strip()
                        content = (row.get("content") or "").strip()
                        source = (row.get("source") or "").strip()
                        prefix = f"<|domain:{domain}|> [{source}] " if source else f"<|domain:{domain}|> "
                        text = f"{prefix}{title} {content}".strip()
                    else:
                        text = " ".join(str(v) for v in row.values() if isinstance(v, str)).strip()

                    if text:
                        cleaned = " ".join(text.split())[:max_line_chars]
                        lines.append(cleaned)
        else:
            with path.open("r", encoding="utf-8") as f:
                for raw in f:
                    cleaned = " ".join(raw.strip().split())[:max_line_chars]
                    if cleaned:
                        lines.append(cleaned)
    return lines


def train_sentencepiece_tokenizer(
    input_paths: Sequence[Path],
    output_dir: Path,
    model_prefix: str = "manuka_domain_spm",
    vocab_size: int = 32000,
    character_coverage: float = 0.9995,
    model_type: str = "unigram",
    byte_fallback: bool = True,
    hard_vocab_limit: bool = False,
    special_tokens: Sequence[str] = DOMAIN_SPECIAL_TOKENS,
) -> TokenizerTrainReport:
    """Train a SentencePiece tokenizer and verify atomic encoding of all domain special tokens."""
    import sentencepiece as spm

    corpus_lines = extract_corpus_lines(input_paths)
    if not corpus_lines:
        raise ValueError("No training text lines extracted from the provided input paths.")

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix_path = output_dir / model_prefix

    # Ensure <sep> is first so it occupies ID 2 (matching Manuka PAD=0, BOS=1, SEP=2, EOS=3, UNK=4)
    ordered_symbols: List[str] = []
    for sym in special_tokens:
        if sym not in ordered_symbols:
            ordered_symbols.append(sym)

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        for line in corpus_lines:
            tmp.write(line + "\n")

    try:
        spm.SentencePieceTrainer.train(
            input=str(tmp_path),
            model_prefix=str(prefix_path),
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=character_coverage,
            byte_fallback=byte_fallback,
            hard_vocab_limit=hard_vocab_limit,
            pad_id=0,
            bos_id=1,
            eos_id=3,
            unk_id=4,
            pad_piece="<pad>",
            bos_piece="<bos>",
            eos_piece="<eos>",
            unk_piece="<unk>",
            user_defined_symbols=ordered_symbols,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    model_file = output_dir / f"{model_prefix}.model"
    vocab_file = output_dir / f"{model_prefix}.vocab"

    sp = spm.SentencePieceProcessor(model_file=str(model_file))
    special_ids: Dict[str, int] = {}
    atomic_ok = True
    for sym in ordered_symbols:
        piece_id = int(sp.piece_to_id(sym))
        special_ids[sym] = piece_id
        encoded = list(sp.encode(sym, out_type=int))
        # Verify the symbol is registered and encoded atomically without splitting
        if piece_id == int(sp.unk_id()) or piece_id not in encoded:
            atomic_ok = False

    report = TokenizerTrainReport(
        model_path=str(model_file),
        vocab_path=str(vocab_file),
        vocab_size=int(sp.get_piece_size()),
        num_lines=len(corpus_lines),
        special_token_ids=special_ids,
        atomic_check_passed=atomic_ok,
    )
    (output_dir / f"{model_prefix}_manifest.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a Finance & OSINT SentencePiece Unigram tokenizer with domain special tokens."
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        default=[
            Path("data/rag_corpus.jsonl"),
            Path("data/finance_sft_sample.jsonl"),
            Path("data/osint_sft_sample.jsonl"),
        ],
        help="Input JSONL or TXT corpus paths",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/tokenizer"))
    parser.add_argument("--model-prefix", type=str, default="manuka_domain_spm")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--character-coverage", type=float, default=0.9995)
    parser.add_argument("--model-type", choices=["unigram", "bpe"], default="unigram")
    parser.add_argument("--hard-vocab-limit", action="store_true")
    args = parser.parse_args()

    report = train_sentencepiece_tokenizer(
        input_paths=args.inputs,
        output_dir=args.output_dir,
        model_prefix=args.model_prefix,
        vocab_size=args.vocab_size,
        character_coverage=args.character_coverage,
        model_type=args.model_type,
        hard_vocab_limit=args.hard_vocab_limit,
    )
    print(f"Trained SentencePiece model: {report.model_path} (vocab_size={report.vocab_size}, lines={report.num_lines})")
    print(f"Special token IDs: {report.special_token_ids}")
    print(f"Atomic encoding check passed: {report.atomic_check_passed}")


if __name__ == "__main__":
    main()
