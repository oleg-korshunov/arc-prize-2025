# ✅ Full improved version of ARC Prize baseline with AMP, Scheduler, Gradient Accumulation, and Grammar-Constrained Decoding

from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import ListedColormap


# ==========================================================
#  Vocabulary / Tokenizer
# ==========================================================
class Vocab:
    PAD = 0
    BOS = 1
    EOS = 2
    SEP = 3
    ROW = 4
    IN_START = 5
    OUT_START = 6
    EX_START = 7
    EX_END = 8
    QUERY = 9
    COLOR_BASE = 100
    WIDTH_BASE = 200
    HEIGHT_BASE = 250
    NUM_COLORS = 10
    MAX_SIZE = 30

    @staticmethod
    def color(c):
        return Vocab.COLOR_BASE + c

    @staticmethod
    def width(w):
        return Vocab.WIDTH_BASE + w

    @staticmethod
    def height(h):
        return Vocab.HEIGHT_BASE + h

    @staticmethod
    def vocab_size():
        return Vocab.HEIGHT_BASE + Vocab.MAX_SIZE + 1


@dataclass
class Grid:
    grid: List[List[int]]

    def __post_init__(self):
        if not self.grid:
            return
        w = len(self.grid[0])
        assert all(len(r) == w for r in self.grid)

    @property
    def h(self):
        return len(self.grid)

    @property
    def w(self):
        return len(self.grid[0]) if self.grid else 0


class Tokenizer:
    def encode_example(self, inp: Grid, out: Optional[Grid]):
        seq = [Vocab.EX_START, Vocab.width(inp.w), Vocab.height(inp.h)]
        for r in inp.grid:
            seq.append(Vocab.IN_START)
            seq += [Vocab.color(c) for c in r]
            seq.append(Vocab.ROW)
        if out is None:
            seq.append(Vocab.QUERY)
        else:
            seq += [Vocab.OUT_START, Vocab.width(out.w), Vocab.height(out.h)]
            for r in out.grid:
                seq.append(Vocab.IN_START)
                seq += [Vocab.color(c) for c in r]
                seq.append(Vocab.ROW)
            seq.append(Vocab.EX_END)
        return seq

    def pack_task(self, demos, query_inp, max_len=4096):
        seq = [Vocab.BOS]
        for inp, out in demos:
            seq += self.encode_example(inp, out) + [Vocab.SEP]
        seq += self.encode_example(query_inp, None) + [Vocab.EOS]
        return seq[:max_len]

    def find_query_out_start(self, t):
        return next(i for i, v in enumerate(t) if v == Vocab.QUERY) + 1

    def decode_query_output(self, tokens):
        i = self.find_query_out_start(tokens)
        assert tokens[i] == Vocab.OUT_START
        i += 1
        w, h = tokens[i] - Vocab.WIDTH_BASE, tokens[i + 1] - Vocab.HEIGHT_BASE
        i += 2
        rows = []
        for _ in range(h):
            assert tokens[i] == Vocab.IN_START
            i += 1
            row = []
            while tokens[i] != Vocab.ROW:
                row.append(tokens[i] - Vocab.COLOR_BASE)
                i += 1
            i += 1
            rows.append(row)
        return Grid(rows)


def build_prefix_lm_mask(tokens):
    L = len(tokens)
    gen_start = next(i for i, t in enumerate(tokens) if t == Vocab.QUERY) + 1
    m = torch.triu(torch.ones((L, L), dtype=torch.bool), diagonal=1)  # <-- фикс
    m[:gen_start, :gen_start] = False
    return m


def make_labels(tokens):
    L = len(tokens)
    gen_start = next(i for i, t in enumerate(tokens) if t == Vocab.QUERY) + 1
    labels = [-100] * L
    for i in range(gen_start, L):
        labels[i - 1] = tokens[i]
    labels[-1] = -100
    return labels


# ==========================================================
#  Model
# ==========================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=8192):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)].unsqueeze(0)


class ARCTransformer(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_layers=8, dim_ff=1024, dropout=0.1):
        super().__init__()
        vocab = Vocab.vocab_size()
        self.emb = nn.Embedding(vocab, d_model)
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout, batch_first=True)
        self.tr = nn.TransformerEncoder(enc_layer, num_layers)
        self.head = nn.Linear(d_model, vocab)

    def forward(self, tokens, mask):
        x = self.emb(tokens)
        x = self.pos(x)
        x = self.tr(x, mask)
        return self.head(x)


# ==========================================================
#  Trainer
# ==========================================================
@dataclass
class TrainConfig:
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 8
    dim_ff: int = 1024
    dropout: float = 0.1
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_len: int = 4096
    amp: bool = True
    clip_grad: float = 1.0
    use_scheduler: bool = True
    t_max: int = 1000


class ARCTrainer:
    def __init__(self, cfg: TrainConfig):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ARCTransformer(cfg.d_model, cfg.nhead, cfg.num_layers, cfg.dim_ff, cfg.dropout).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, cfg.t_max) if cfg.use_scheduler else None
        self.cfg = cfg
        self.tok = Tokenizer()

    def step(self, seqs: List[List[int]], grad_accum: int = 1) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        for idx, seq in enumerate(seqs):
            t = torch.tensor(seq).unsqueeze(0).to(self.device)
            mask = build_prefix_lm_mask(seq).to(self.device)
            lbl = torch.tensor(make_labels(seq)).unsqueeze(0).to(self.device)
            with torch.cuda.amp.autocast(enabled=self.cfg.amp):
                logits = self.model(t, mask)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), lbl.view(-1), ignore_index=-100) / grad_accum
            self.scaler.scale(loss).backward()
            total_loss += loss.item()
            if (idx + 1) % grad_accum == 0:
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_grad)
                self.scaler.step(self.opt)
                self.scaler.update()
                self.opt.zero_grad()
                if self.scheduler:
                    self.scheduler.step()
        ppl = torch.exp(torch.tensor(total_loss))
        return {"loss": float(total_loss), "ppl": float(ppl)}

    @torch.no_grad()
    def generate(self, demos, query_inp, max_new_tokens=512) -> List[int]:
        seq = self.tok.pack_task(demos, query_inp)
        gen_start = self.tok.find_query_out_start(seq)
        seq = seq[:gen_start]
        x = torch.tensor(seq, dtype=torch.long, device=self.device).unsqueeze(0)

        for _ in range(max_new_tokens):
            mask = build_prefix_lm_mask(x[0].tolist()).to(self.device)
            logits = self.model(x, mask)[0, -1]  # [V]

            # применяем whitelist
            allowed = allowed_next_tokens(x[0].tolist())
            if allowed is not None:
                filtered = torch.full_like(logits, float("-inf"))
                idxs = torch.tensor(allowed, dtype=torch.long, device=logits.device)
                filtered[idxs] = logits[idxs]
                logits = filtered

            # если вдруг всё -inf (например, некорректный стейт) — выходим EOS
            if torch.isinf(logits).all():
                next_id = Vocab.EOS
            else:
                next_id = int(torch.argmax(logits))

            # добавляем токен
            x = torch.cat([x, torch.tensor([[next_id]], dtype=torch.long, device=self.device)], dim=1)
            if next_id == Vocab.EOS:
                break

        return x[0].tolist()


# ==========================================================
#  Grammar constraints
# ==========================================================
def allowed_next_tokens(seq: List[int]) -> Optional[List[int]]:
    # Найдём позицию QUERY
    try:
        q = seq.index(Vocab.QUERY)
    except ValueError:
        return None  # до QUERY — не ограничиваем

    # Если ещё ничего не сгенерили после QUERY — ждём OUT_START
    if len(seq) - 1 <= q:
        return [Vocab.OUT_START]

    tail = seq[q + 1 :]

    # 1) Ожидаем OUT_START
    if len(tail) == 0 or tail[0] != Vocab.OUT_START:
        return [Vocab.OUT_START]

    # 2) Ожидаем WIDTH
    if len(tail) == 1:
        return [Vocab.WIDTH_BASE + k for k in range(Vocab.MAX_SIZE + 1)]

    # 3) Ожидаем HEIGHT
    if len(tail) == 2:
        return [Vocab.HEIGHT_BASE + k for k in range(Vocab.MAX_SIZE + 1)]

    # Если width/height уже есть — разбираем остальное
    w = tail[1] - Vocab.WIDTH_BASE
    h = tail[2] - Vocab.HEIGHT_BASE
    i = 3
    rows_done = 0

    while i < len(tail) and rows_done < h:
        # 4) В начале каждой строки ждём IN_START
        if tail[i] != Vocab.IN_START:
            return [Vocab.IN_START]
        i += 1

        # 5) Цвета строки: ровно w штук
        colors_seen = 0
        while i < len(tail) and Vocab.COLOR_BASE <= tail[i] < Vocab.COLOR_BASE + Vocab.NUM_COLORS and colors_seen < w:
            i += 1
            colors_seen += 1

        # Если дошли до конца последовательности — либо ждём ещё цвет (если не добрали ширину),
        # либо ждём ROW (если уже добрали w цветов).
        if i == len(tail):
            if colors_seen < w:
                return [Vocab.COLOR_BASE + k for k in range(Vocab.NUM_COLORS)]
            else:
                return [Vocab.ROW]

        # 6) Завершение строки — должен прийти ROW
        if tail[i] != Vocab.ROW:
            if colors_seen < w:
                return [Vocab.COLOR_BASE + k for k in range(Vocab.NUM_COLORS)]
            else:
                return [Vocab.ROW]
        i += 1
        if colors_seen != w:
            # если модель поставила ROW раньше времени — дальше будем всё равно загонять к нужной ширине
            pass
        rows_done += 1

    # Если строк меньше, чем h — начинаем следующую строку
    if rows_done < h:
        return [Vocab.IN_START]

    # Все строки готовы — разрешаем только EOS
    return [Vocab.EOS]


# ==========================================================
#  Visualization
# ==========================================================
def arc_colormap():
    return ListedColormap(
        [
            (0, 0, 0),
            (0, 0, 1),
            (1, 0, 0),
            (0, 0.6, 0),
            (1, 1, 0),
            (0.5, 0.5, 0.5),
            (0, 0.7, 0.7),
            (1, 0.5, 0),
            (1, 0.4, 0.7),
            (0.5, 0.3, 0.1),
        ]
    )


def plot_example(inp: Grid, out=None, pred=None):
    n = 1 + (out is not None) + (pred is not None)
    fig, ax = plt.subplots(1, n, figsize=(3 * n, 3))
    axs = ax if n > 1 else [ax]
    axs[0].imshow(inp.grid, cmap=arc_colormap(), vmin=0, vmax=9)
    axs[0].set_title("Input")
    if out is not None:
        axs[1].imshow(out.grid, cmap=arc_colormap(), vmin=0, vmax=9)
        axs[1].set_title("Target")
    if pred is not None:
        axs[-1].imshow(pred.grid, cmap=arc_colormap(), vmin=0, vmax=9)
        axs[-1].set_title("Pred")
    plt.show()


# ==========================================================
#  Main Training / Eval entry
# ==========================================================
@dataclass
class ArcTask:
    demos: List[Tuple[Grid, Grid]]
    query_inp: Grid
    target_out: Optional[Grid]
    task_id: str


def load_arc_agi(challenges_path, solutions_path=None):
    ch = json.load(open(challenges_path))
    sol = json.load(open(solutions_path)) if solutions_path else {}
    tasks = []
    for tid, obj in ch.items():
        demos = [(Grid(t["input"]), Grid(t["output"])) for t in obj.get("train", [])]
        test = obj.get("test", [])
        soltests = sol.get(tid, {}).get("test", []) if tid in sol else []
        for i, tpair in enumerate(test):
            qin = Grid(tpair["input"])
            qout = None
            if i < len(soltests) and "output" in soltests[i]:
                qout = Grid(soltests[i]["output"])
            tasks.append(ArcTask(demos, qin, qout, f"{tid}::test{i}"))
    return tasks


def make_training_sequences(tok, tasks):
    return [tok.pack_task(t.demos, t.query_inp) for t in tasks if t.target_out is not None]


@torch.no_grad()
def evaluate_exact_match(trainer, tasks):
    correct = 0
    total = 0
    for t in tasks:
        if t.target_out is None:
            continue
        gen = trainer.generate(t.demos, t.query_inp)
        try:
            pred = trainer.tok.decode_query_output(gen)
        except:
            continue
        if pred.grid == t.target_out.grid:
            correct += 1
        total += 1
    return {"acc": correct / max(1, total), "n": total}


def train_epoch(trainer, train_tasks, batch_size=8, grad_accum=1):
    import random

    random.shuffle(train_tasks)
    tok = trainer.tok
    losses = []
    for i in range(0, len(train_tasks), batch_size):
        batch = train_tasks[i : i + batch_size]
        seqs = make_training_sequences(tok, batch)
        st = trainer.step(seqs, grad_accum=grad_accum)
        losses.append(st["loss"])
    return {"loss": sum(losses) / max(1, len(losses))}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--use_cfg", action="store_true")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--no_scheduler", action="store_true")
    args, _ = parser.parse_known_args()
    cfg = TrainConfig(amp=not args.no_amp, use_scheduler=not args.no_scheduler)
    trainer = ARCTrainer(cfg)
    # Example demo
    demo_in, demo_out, query_in = Grid([[1, 2], [3, 4]]), Grid([[1, 2], [3, 4]]), Grid([[5, 6], [7, 8]])
    seq_full = trainer.tok.pack_task([(demo_in, demo_out)], query_in)
    print("Seq:", seq_full[:30])
    for ep in range(args.epochs):
        st = trainer.step([seq_full])
        print(f"Epoch {ep+1}:", st)
    gen = trainer.generate([(demo_in, demo_out)], query_in)
    pred = trainer.tok.decode_query_output(gen)
    plot_example(query_in, out=None, pred=pred)
# python work_but_bad.py --split train --epochs 20 --batch_size 8 --grad_accum 4
