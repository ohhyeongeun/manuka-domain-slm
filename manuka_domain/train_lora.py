"""Pure-PyTorch LoRA SFT trainer for ManukaDomainGPT (Finance & OSINT adapters)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from .config import LoRAConfig, ModelConfig
from .model import ManukaDomainGPT, inject_lora


class SimpleByteTokenizer:
    """Fallback byte-level tokenizer when a SentencePiece .model file is not supplied."""

    def __init__(self) -> None:
        self.pad_id = 0
        self.bos_id = 1
        self.sep_id = 2
        self.eos_id = 3

    def encode(self, text: str) -> List[int]:
        return [b + 5 for b in text.encode("utf-8")]


def load_tokenizer(spm_path: str | None):
    if spm_path and Path(spm_path).exists():
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=spm_path)
        return sp
    return SimpleByteTokenizer()


class DomainSFTDataset(Dataset):
    """Loads JSONL records with {'domain', 'context', 'instruction', 'response'}."""

    def __init__(self, jsonl_path: Path, tokenizer, max_len: int = 512) -> None:
        self.samples: List[Tuple[List[int], List[int]]] = []
        self.pad_id = 0
        self.bos_id = 1
        self.sep_id = 2
        self.eos_id = 3

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                domain = rec.get("domain", "finance")
                ctx = rec.get("context", "")
                prompt = f"<|domain:{domain}|>\n<|context|>{ctx}<|/context|>\n<|user|> {rec['instruction']}"
                response = rec["response"]

                p_ids = [self.bos_id] + tokenizer.encode(prompt) + [self.sep_id]
                r_ids = tokenizer.encode(response) + [self.eos_id]
                full = (p_ids + r_ids)[:max_len]
                # Mask prompt tokens with -100 so loss applies only to domain response tokens
                labels = ([-100] * len(p_ids) + r_ids)[:max_len]
                self.samples.append((full, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.samples[idx]


def collate_batch(batch: List[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x, _ in batch)
    inputs, labels = [], []
    for x, y in batch:
        pad = max_len - len(x)
        inputs.append(x + [0] * pad)
        labels.append(y + [-100] * pad)
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def train_lora(
    data_path: Path,
    output_dir: Path,
    domain: str = "finance",
    base_ckpt: str | None = None,
    spm_path: str | None = None,
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 2e-4,
    rank: int = 16,
    max_len: int = 512,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(spm_path)
    vocab_size = tokenizer.get_piece_size() if hasattr(tokenizer, "get_piece_size") else 300

    if base_ckpt and Path(base_ckpt).exists():
        cfg_file = Path(base_ckpt).parent / "config.json"
        cfg = ModelConfig.from_dict(json.loads(cfg_file.read_text(encoding="utf-8"))) if cfg_file.exists() else ModelConfig.manuka_0611_compat()
        model = ManukaDomainGPT(cfg)
        state = torch.load(base_ckpt, map_location="cpu")
        model.load_state_dict(state, strict=False)
    else:
        cfg = ModelConfig(vocab_size=vocab_size, d_model=256, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=512, max_seq_len=max_len)
        model = ManukaDomainGPT(cfg)

    lora_cfg = LoRAConfig(rank=rank, alpha=rank * 2.0, domain=domain)
    inject_lora(model, lora_cfg)
    model.to(device)

    dataset = DomainSFTDataset(data_path, tokenizer, max_len=max_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_batch)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = max(len(loader) * epochs, 1)

    model.train()
    step = 0
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            # Next-token shift
            logits, loss, _ = model(x[:, :-1], targets=y[:, 1:])
            assert loss is not None
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            # Cosine LR decay
            step += 1
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
            for pg in optimizer.param_groups:
                pg["lr"] = max(cur_lr, lr * 0.1)
            optimizer.step()
            running_loss += loss.item()
        print(f"[Epoch {epoch}/{epochs}] domain={domain} avg_loss={running_loss / max(len(loader), 1):.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_path = output_dir / f"lora_{domain}.pt"
    torch.save(model.adapter_state_dict(), adapter_path)
    (output_dir / f"lora_{domain}_config.json").write_text(
        json.dumps({"model_config": cfg.to_dict(), "lora_config": lora_cfg.__dict__}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved LoRA adapter to {adapter_path}")
    return adapter_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a pure-PyTorch LoRA adapter for ManukaDomainGPT")
    parser.add_argument("--data", type=Path, required=True, help="Path to SFT JSONL file")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/adapters"))
    parser.add_argument("--domain", choices=["finance", "osint"], default="finance")
    parser.add_argument("--base-ckpt", type=str, default=None, help="Optional path to Manuka model.pt")
    parser.add_argument("--spm", type=str, default=None, help="Optional path to SentencePiece .model")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    args = parser.parse_args()

    train_lora(
        data_path=args.data,
        output_dir=args.output,
        domain=args.domain,
        base_ckpt=args.base_ckpt,
        spm_path=args.spm,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        rank=args.rank,
    )


if __name__ == "__main__":
    main()
