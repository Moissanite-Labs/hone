"""Benchmark datasets for Hone Scale-0 (CPU) and Scale-1 (Cloud GPU) controlled ablations.

Includes:
1. AlgorithmicMultiTaskDataset (Suite B, 100% deterministic, exact answer-token accuracy):
   - B1: Variable-Depth Modular Arithmetic Chains (1-hop easy vs 3/4-hop hard, mod 23)
         directly testing H3 continuous latent refinement & H4 adaptive halting depth.
   - B2: Multi-Hop In-Context Associative Pointer Chasing (1-hop vs 3-hop)
         testing H2 RoPE/KeyBiasGauge + H3 iterative latent state + H8 Woodbury context.
   - B3: Parametric Encyclopedic Fact Recall (512 static (entity, rel) -> val facts)
         testing H1 decoupled O(sqrt(M)) associative memory facts-per-FLOP vs dense FFN.
   - Skill-B (for H7 Wishart Micro-Plasticity): disjoint new relation-fact & cipher task
         used to measure new-skill acquisition vs anchor retention.
2. WikiTextLMDataset (Suite A, real natural language modeling):
   - Loads Salesforce/wikitext (wikitext-103-raw-v1) via HuggingFace datasets,
     fits a deterministic BPE tokenizer (vocab_size=4096) strictly on train split only,
     and exposes fast contiguous token windows with SHA-256 val-split receipts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


# Token layout for Suite B (vocab_size = 256)
TOK_PAD = 0
TOK_TASK_MOD = 1
TOK_TASK_MEM = 2
TOK_TASK_FACT = 3
TOK_TASK_SKILLB = 4
TOK_EQ = 5
TOK_QUERY = 6
TOK_OP_ADD = 7
TOK_OP_SUB = 8
TOK_OP_MUL = 9
TOK_DEPTH_BASE = 10   # 10 + d for d in 1..8
TOK_REL_BASE = 20     # 20 + r for r in 0..31 (0..15 anchor, 16..23 Skill-B)
TOK_ENT_BASE = 64     # 64 + e for e in 0..31
TOK_VAL_BASE = 128    # 128 + v for v in 0..22 (mod 23 values)

MOD_P = 23
N_ENTITIES = 32
N_ANCHOR_RELS = 16    # 32 * 16 = 512 static encyclopedic facts
N_SKILLB_RELS = 8     # 32 * 8 = 256 disjoint Skill-B facts


@dataclass
class AlgoBatch:
    input_ids: torch.Tensor      # [B, T]
    targets: torch.Tensor        # [B, T] (-100 except supervised answer token(s))
    answer_pos: torch.Tensor     # [B] index of final answer prediction position
    task_ids: torch.Tensor       # [B] 1=mod_easy, 2=mod_hard, 3=mem_1hop, 4=mem_3hop, 5=fact, 6=skill_b


class AlgorithmicMultiTaskGenerator:
    """Deterministic on-the-fly generator for Suite B (B1 + B2 + B3) and H7 Skill-B."""

    def __init__(self, seq_len: int = 64, kb_seed: int = 1337) -> None:
        if seq_len < 44:
            raise ValueError(f"seq_len must be >= 44 for Suite B, got {seq_len}")
        self.seq_len = seq_len
        self.vocab_size = 256

        # Fixed static encyclopedic fact tables (deterministic from kb_seed)
        rng = np.random.default_rng(kb_seed)
        self.anchor_kb = rng.integers(0, MOD_P, size=(N_ENTITIES, N_ANCHOR_RELS), dtype=np.int64)
        self.skillb_kb = rng.integers(0, MOD_P, size=(N_ENTITIES, N_SKILLB_RELS), dtype=np.int64)

    def _make_mod_chain(self, rng: np.random.Generator, depth: int) -> Tuple[List[int], int]:
        x = int(rng.integers(0, MOD_P))
        seq = [TOK_TASK_MOD, TOK_DEPTH_BASE + depth, TOK_VAL_BASE + x]
        acc = x
        for _ in range(depth):
            op = int(rng.integers(0, 3))
            a = int(rng.integers(1, MOD_P))
            if op == 0:
                seq.append(TOK_OP_ADD)
                acc = (acc + a) % MOD_P
            elif op == 1:
                seq.append(TOK_OP_SUB)
                acc = (acc - a) % MOD_P
            else:
                seq.append(TOK_OP_MUL)
                acc = (acc * a) % MOD_P
            seq.append(TOK_VAL_BASE + a)
        seq.append(TOK_EQ)
        ans_tok = TOK_VAL_BASE + acc
        return seq, ans_tok

    def _make_multihop_mem(self, rng: np.random.Generator, hops: int, n_pairs: int = 10) -> Tuple[List[int], int]:
        # Random bijection over n_pairs distinct entities so multi-hop chains never degenerate
        ents = rng.choice(N_ENTITIES, size=n_pairs, replace=False)
        perm = rng.permutation(n_pairs)
        mapping = {int(ents[i]): int(ents[perm[i]]) for i in range(n_pairs)}

        seq = [TOK_TASK_MEM]
        order = rng.permutation(n_pairs)
        for idx in order:
            k = int(ents[idx])
            v = mapping[k]
            seq.append(TOK_ENT_BASE + k)
            seq.append(TOK_ENT_BASE + v)
        q = int(ents[int(rng.integers(0, n_pairs))])
        cur = q
        for _ in range(hops):
            cur = mapping[cur]
        seq.extend([TOK_QUERY, TOK_ENT_BASE + q, TOK_DEPTH_BASE + hops, TOK_EQ])
        ans_tok = TOK_ENT_BASE + cur
        return seq, ans_tok

    def _make_fact_recall(self, rng: np.random.Generator, skill_b: bool = False) -> Tuple[List[int], int]:
        ent = int(rng.integers(0, N_ENTITIES))
        if not skill_b:
            rel = int(rng.integers(0, N_ANCHOR_RELS))
            val = int(self.anchor_kb[ent, rel])
            seq = [TOK_TASK_FACT, TOK_ENT_BASE + ent, TOK_REL_BASE + rel, TOK_EQ]
        else:
            rel = int(rng.integers(0, N_SKILLB_RELS))
            val = int(self.skillb_kb[ent, rel])
            seq = [TOK_TASK_SKILLB, TOK_ENT_BASE + ent, TOK_REL_BASE + N_ANCHOR_RELS + rel, TOK_EQ]
        return seq, TOK_VAL_BASE + val

    def _pack_examples(
        self,
        examples: List[Tuple[List[int], int, int]],
        device: torch.device,
    ) -> AlgoBatch:
        B = len(examples)
        T = self.seq_len
        inp = np.full((B, T), TOK_PAD, dtype=np.int64)
        tgt = np.full((B, T), -100, dtype=np.int64)
        ans_pos = np.zeros(B, dtype=np.int64)
        task_ids = np.zeros(B, dtype=np.int64)

        for i, (prefix, ans_tok, tid) in enumerate(examples):
            L = len(prefix)
            if L > T:
                raise ValueError(f"Example prefix length {L} exceeds seq_len {T}")
            inp[i, :L] = prefix
            # Causal LM: token at index L-1 ([EQ]) predicts ans_tok
            tgt[i, L - 1] = ans_tok
            # Also teach causal copy of context structure gently? No: pure answer-token supervision
            # keeps perplexity/accuracy 100% focused on reasoning & factual retrieval!
            ans_pos[i] = L - 1
            task_ids[i] = tid

        return AlgoBatch(
            input_ids=torch.from_numpy(inp).to(device),
            targets=torch.from_numpy(tgt).to(device),
            answer_pos=torch.from_numpy(ans_pos).to(device),
            task_ids=torch.from_numpy(task_ids).to(device),
        )

    def sample_anchor_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> AlgoBatch:
        """Balanced batch across B1 (easy 1-hop + hard 4/6-hop), B2 (1-hop + 3-hop), B3 (facts)."""
        examples: List[Tuple[List[int], int, int]] = []
        for i in range(batch_size):
            slot = i % 6
            if slot == 0:
                seq, ans = self._make_mod_chain(rng, depth=1)
                examples.append((seq, ans, 1))
            elif slot == 1:
                depth = 3 if (i // 6) % 2 == 0 else 4
                seq, ans = self._make_mod_chain(rng, depth=depth)
                examples.append((seq, ans, 2))
            elif slot == 2:
                seq, ans = self._make_multihop_mem(rng, hops=1)
                examples.append((seq, ans, 3))
            elif slot == 3:
                seq, ans = self._make_multihop_mem(rng, hops=3)
                examples.append((seq, ans, 4))
            else:
                # 2/6 = 33.3% parametric encyclopedic facts (1,024-entry KB)
                seq, ans = self._make_fact_recall(rng, skill_b=False)
                examples.append((seq, ans, 5))
        return self._pack_examples(examples, device=device)

    def sample_skillb_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> AlgoBatch:
        """Disjoint Skill-B batch (new relations + shifted affine cipher) for H7 micro-plasticity."""
        examples: List[Tuple[List[int], int, int]] = []
        for i in range(batch_size):
            if i % 2 == 0:
                seq, ans = self._make_fact_recall(rng, skill_b=True)
                examples.append((seq, ans, 6))
            else:
                # Shifted 2-step affine cipher: (3 * x + 5 * y + 11) mod 97
                x = int(rng.integers(0, MOD_P))
                y = int(rng.integers(0, MOD_P))
                ans_val = (3 * x + 5 * y + 11) % MOD_P
                seq = [TOK_TASK_SKILLB, TOK_OP_MUL, TOK_VAL_BASE + x, TOK_OP_ADD, TOK_VAL_BASE + y, TOK_EQ]
                examples.append((seq, TOK_VAL_BASE + ans_val, 6))
        return self._pack_examples(examples, device=device)


# --------------------------------------------------------------------------- #
# Suite A: Real Natural Language Modeling (WikiText-103 / BPE-4096)           #
# --------------------------------------------------------------------------- #

class TokenStreamDataset:
    """Contiguous uint16 token array with deterministic batch slicing and SHA-256 receipt."""

    def __init__(self, tokens: np.ndarray, seq_len: int, name: str) -> None:
        self.tokens = np.ascontiguousarray(tokens, dtype=np.int64)
        self.seq_len = seq_len
        self.name = name
        self.n_tokens = int(self.tokens.shape[0])
        self.sha256 = hashlib.sha256(self.tokens.astype(np.uint16).tobytes()).hexdigest()

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_start = self.n_tokens - self.seq_len - 1
        if max_start <= 0:
            raise ValueError(f"Token stream too short ({self.n_tokens}) for seq_len={self.seq_len}")
        starts = rng.integers(0, max_start, size=batch_size)
        offsets = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
        chunks = self.tokens[starts[:, None] + offsets]
        x = torch.from_numpy(chunks[:, :-1]).to(device)
        y = torch.from_numpy(chunks[:, 1:]).to(device)
        return x, y

    def iter_eval_batches(
        self,
        batch_size: int,
        max_batches: int,
        device: torch.device,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        stride = self.seq_len
        n_windows = (self.n_tokens - 1) // stride
        n_use = min(n_windows, batch_size * max_batches)
        batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for b0 in range(0, n_use - batch_size + 1, batch_size):
            xs = []
            ys = []
            for idx in range(b0, b0 + batch_size):
                s = idx * stride
                xs.append(self.tokens[s : s + self.seq_len])
                ys.append(self.tokens[s + 1 : s + 1 + self.seq_len])
            batches.append((
                torch.from_numpy(np.stack(xs, axis=0)).to(device),
                torch.from_numpy(np.stack(ys, axis=0)).to(device),
            ))
        return batches


def load_wikitext_bpe(
    vocab_size: int = 4096,
    seq_len: int = 256,
    max_train_tokens: int = 24_000_000,
    dataset_config: str = "wikitext-103-raw-v1",
) -> Tuple[TokenStreamDataset, TokenStreamDataset, Dict[str, object]]:
    """Load real WikiText-103 from HF, train BPE strictly on train split, return train/val streams."""
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    ds = load_dataset("Salesforce/wikitext", dataset_config)
    train_texts = [t for t in ds["train"]["text"] if t and t.strip()]
    val_texts = [t for t in ds["validation"]["text"] if t and t.strip()]

    # Fit deterministic BPE strictly on train split (zero validation leakage)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<unk>", "<eos>"],
    )
    # Train tokenizer on first 100K lines (~2 seconds)
    tok.train_from_iterator(train_texts[:100_000], trainer=trainer)
    eos_id = tok.token_to_id("<eos>")

    def _encode_split(lines: List[str], cap: Optional[int]) -> np.ndarray:
        ids: List[int] = []
        chunk_size = 4096
        for i in range(0, len(lines), chunk_size):
            encs = tok.encode_batch(lines[i : i + chunk_size])
            for e in encs:
                ids.extend(e.ids)
                ids.append(eos_id)
                if cap is not None and len(ids) >= cap:
                    return np.array(ids[:cap], dtype=np.int64)
        return np.array(ids, dtype=np.int64)

    train_ids = _encode_split(train_texts, cap=max_train_tokens)
    val_ids = _encode_split(val_texts, cap=None)

    train_ds = TokenStreamDataset(train_ids, seq_len=seq_len, name=f"{dataset_config}:train")
    val_ds = TokenStreamDataset(val_ids, seq_len=seq_len, name=f"{dataset_config}:validation")
    info = {
        "dataset": f"Salesforce/wikitext/{dataset_config}",
        "vocab_size": tok.get_vocab_size(),
        "train_tokens": train_ds.n_tokens,
        "val_tokens": val_ds.n_tokens,
        "train_sha256": train_ds.sha256,
        "val_sha256": val_ds.sha256,
    }
    return train_ds, val_ds, info


def make_synthetic_lm_streams(
    vocab_size: int = 256,
    seq_len: int = 64,
    train_tokens: int = 32_768,
    val_tokens: int = 4_096,
    seed: int = 42,
) -> Tuple[TokenStreamDataset, TokenStreamDataset]:
    """Tiny offline Markov+copy synthetic LM stream strictly for CPU Scale-0 unit tests."""
    rng = np.random.default_rng(seed)

    def _gen(n: int) -> np.ndarray:
        arr = np.empty(n, dtype=np.int64)
        cur = int(rng.integers(0, vocab_size))
        for i in range(n):
            if i >= 16 and rng.random() < 0.35:
                cur = int(arr[i - 16])
            elif rng.random() < 0.5:
                cur = (cur * 5 + 13) % vocab_size
            else:
                cur = int(rng.integers(0, vocab_size))
            arr[i] = cur
        return arr

    return (
        TokenStreamDataset(_gen(train_tokens), seq_len=seq_len, name="synthetic_scale0:train"),
        TokenStreamDataset(_gen(val_tokens), seq_len=seq_len, name="synthetic_scale0:val"),
    )
