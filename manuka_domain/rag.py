"""Zero-dependency Hybrid BM25 + TF-IDF RAG engine for Finance & OSINT grounding."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple

from .config import DomainType

_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")


def _tokenize(text: str) -> List[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


@dataclass
class Document:
    doc_id: str
    title: str
    content: str
    source: str
    domain: str = DomainType.FINANCE.value
    admiralty_code: str = ""
    metadata: Dict[str, str] = field(default_factory=dict)


class HybridRAG:
    """Combines BM25 lexical scoring with TF-IDF cosine similarity."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents: List[Document] = []
        self._seen_ids: Set[str] = set()
        self._doc_tokens: List[List[str]] = []
        self._doc_tf: List[Counter] = []
        self._df: Counter = Counter()
        self._avg_dl: float = 0.0

    def add_documents(self, docs: List[Document]) -> int:
        added = 0
        for doc in docs:
            if doc.doc_id in self._seen_ids:
                continue
            self._seen_ids.add(doc.doc_id)
            tokens = _tokenize(f"{doc.title} {doc.content}")
            self.documents.append(doc)
            self._doc_tokens.append(tokens)
            tf = Counter(tokens)
            self._doc_tf.append(tf)
            for term in tf:
                self._df[term] += 1
            added += 1
        total_len = sum(len(t) for t in self._doc_tokens)
        self._avg_dl = total_len / max(len(self.documents), 1)
        return added

    def save_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for doc in self.documents:
                f.write(
                    json.dumps(
                        {
                            "doc_id": doc.doc_id,
                            "title": doc.title,
                            "content": doc.content,
                            "source": doc.source,
                            "domain": doc.domain,
                            "admiralty_code": doc.admiralty_code,
                            "metadata": doc.metadata,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def load_jsonl(self, path: Path) -> int:
        if not path.exists():
            return 0
        loaded: List[Document] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                loaded.append(
                    Document(
                        doc_id=row["doc_id"],
                        title=row["title"],
                        content=row["content"],
                        source=row["source"],
                        domain=row.get("domain", DomainType.FINANCE.value),
                        admiralty_code=row.get("admiralty_code", ""),
                        metadata=row.get("metadata", {}),
                    )
                )
        return self.add_documents(loaded)

    def _idf(self, term: str) -> float:
        n_docs = len(self.documents)
        df = self._df.get(term, 0)
        return math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def search(
        self,
        query: str,
        top_k: int = 3,
        domain: str | None = None,
    ) -> List[Tuple[Document, float]]:
        if not self.documents:
            return []
        q_tokens = _tokenize(query)
        q_tf = Counter(q_tokens)
        scored: List[Tuple[Document, float]] = []

        for idx, doc in enumerate(self.documents):
            if domain is not None and doc.domain != domain:
                continue
            dl = len(self._doc_tokens[idx])
            if dl == 0:
                continue
            tf_map = self._doc_tf[idx]

            bm25 = 0.0
            for term in q_tokens:
                freq = tf_map.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf(term)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / max(self._avg_dl, 1e-9))
                bm25 += idf * (freq * (self.k1 + 1.0)) / denom

            dot = 0.0
            q_norm = 0.0
            d_norm = 0.0
            for term, qf in q_tf.items():
                w_q = qf * self._idf(term)
                q_norm += w_q * w_q
                if term in tf_map:
                    w_d = tf_map[term] * self._idf(term)
                    dot += w_q * w_d
            for term, dfreq in tf_map.items():
                w_d = dfreq * self._idf(term)
                d_norm += w_d * w_d
            cosine = dot / (math.sqrt(q_norm) * math.sqrt(d_norm) + 1e-9)

            score = 0.7 * bm25 + 0.3 * cosine * 5.0
            if score > 0:
                scored.append((doc, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def build_grounded_prompt(
        self,
        query: str,
        domain: DomainType,
        history: List[Tuple[str, str]] | None = None,
        top_k: int = 3,
    ) -> str:
        """Format multi-turn history + retrieved domain context into ManukaDomain prompt."""
        hits = self.search(query, top_k=top_k, domain=domain.value)
        lines = [f"<|domain:{domain.value}|>"]
        if hits:
            lines.append("<|context|>")
            for doc, _ in hits:
                rating = f" [NATO:{doc.admiralty_code}]" if doc.admiralty_code else ""
                lines.append(f"- [{doc.source}{rating}] {doc.title}: {doc.content}")
            lines.append("<|/context|>")
        if history:
            for user_turn, assistant_turn in history[-4:]:
                lines.append(f"<|user|> {user_turn}")
                lines.append(f"<|assistant|> {assistant_turn}")
        lines.append(f"<|user|> {query}")
        lines.append("<|assistant|>")
        return "\n".join(lines)
