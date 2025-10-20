# arc_nlp_pipeline.py
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


@dataclass
class TrainConfig:
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 8
    dim_ff: int = 512
    dropout: float = 0.1
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_len: int = 12288
    pos_max_len = 12288
    amp: bool = True
    clip_grad: float = 1.0
    use_scheduler: bool = True
    t_max: int = 1000

    batch_size = 16


if TrainConfig.max_len > TrainConfig.pos_max_len:
    print("Must have TrainConfig.max_len <= TrainConfig.pos_max_len")
    raise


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

    def pack_task(self, demos, query_inp):
        seq = [Vocab.BOS]
        for inp, out in demos:
            seq += self.encode_example(inp, out) + [Vocab.SEP]
        seq += self.encode_example(query_inp, None) + [Vocab.EOS]
        L = len(seq)
        if L > TrainConfig.max_len:
            print(L)
        return seq[: TrainConfig.max_len]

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

    # >>> НОВОЕ: кодируем только выходную часть так, как она генерится моделью
    def encode_query_output_tokens(self, out: Grid, with_eos: bool = True) -> List[int]:
        seq = [Vocab.OUT_START, Vocab.width(out.w), Vocab.height(out.h)]
        for r in out.grid:
            seq.append(Vocab.IN_START)
            seq += [Vocab.color(c) for c in r]
            seq.append(Vocab.ROW)
        if with_eos:
            seq.append(Vocab.EOS)
        return seq

    # >>> НОВОЕ: достаём только сгенерированный хвост после QUERY, обрезая по EOS
    def extract_generated_tail(self, tokens: List[int]) -> List[int]:
        i = self.find_query_out_start(tokens)
        tail = tokens[i:]
        # обрезаем всё после первого EOS (включая его)
        try:
            j = tail.index(Vocab.EOS)
            tail = tail[: j + 1]
        except ValueError:
            # если EOS нет, оставляем как есть (можно также принудительно добавить EOS)
            pass
        return tail


def build_prefix_lm_mask(tokens: List[int]):
    L = len(tokens)
    gen_start = next(i for i, t in enumerate(tokens) if t == Vocab.QUERY) + 1
    m = torch.triu(torch.ones((L, L), dtype=torch.bool), diagonal=1)
    m[:gen_start, :gen_start] = False
    return m


def make_labels(tokens: List[int]):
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
    def __init__(self, d_model):
        super().__init__()
        max_len = TrainConfig.pos_max_len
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
#  Grammar constraints
# ==========================================================
def allowed_next_tokens(seq: List[int]) -> Optional[List[int]]:
    try:
        q = seq.index(Vocab.QUERY)
    except ValueError:
        return None

    if len(seq) - 1 <= q:
        return [Vocab.OUT_START]

    tail = seq[q + 1 :]

    if len(tail) == 0 or tail[0] != Vocab.OUT_START:
        return [Vocab.OUT_START]

    if len(tail) == 1:
        return [Vocab.WIDTH_BASE + k for k in range(Vocab.MAX_SIZE + 1)]

    if len(tail) == 2:
        return [Vocab.HEIGHT_BASE + k for k in range(Vocab.MAX_SIZE + 1)]

    w = tail[1] - Vocab.WIDTH_BASE
    h = tail[2] - Vocab.HEIGHT_BASE
    i = 3
    rows_done = 0

    while i < len(tail) and rows_done < h:
        if tail[i] != Vocab.IN_START:
            return [Vocab.IN_START]
        i += 1

        colors_seen = 0
        while i < len(tail) and Vocab.COLOR_BASE <= tail[i] < Vocab.COLOR_BASE + Vocab.NUM_COLORS and colors_seen < w:
            i += 1
            colors_seen += 1

        if i == len(tail):
            if colors_seen < w:
                return [Vocab.COLOR_BASE + k for k in range(Vocab.NUM_COLORS)]
            else:
                return [Vocab.ROW]

        if tail[i] != Vocab.ROW:
            if colors_seen < w:
                return [Vocab.COLOR_BASE + k for k in range(Vocab.NUM_COLORS)]
            else:
                return [Vocab.ROW]
        i += 1
        rows_done += 1

    if rows_done < h:
        return [Vocab.IN_START]

    return [Vocab.EOS]


# ==========================================================
#  Trainer
# ==========================================================


class ARCTrainer:
    def __init__(self, cfg: TrainConfig):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ARCTransformer(cfg.d_model, cfg.nhead, cfg.num_layers, cfg.dim_ff, cfg.dropout).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scaler = torch.amp.GradScaler(enabled=cfg.amp)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, cfg.t_max) if cfg.use_scheduler else None
        self.cfg = cfg
        self.tok = Tokenizer()

    def step(self, seqs: List[List[int]], grad_accum: int = 1) -> Dict[str, float]:
        self.model.train()
        total_loss_sum = 0.0
        total_tokens = 0

        for idx, seq in enumerate(seqs):
            t = torch.tensor(seq, dtype=torch.long, device=self.device).unsqueeze(0)
            mask = build_prefix_lm_mask(seq).to(self.device)
            lbl = torch.tensor(make_labels(seq), dtype=torch.long, device=self.device).unsqueeze(0)

            with torch.amp.autocast(enabled=self.cfg.amp, device_type="cuda"):
                logits = self.model(t, mask)
                loss_sum = (
                    F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        lbl.view(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    / grad_accum
                )

            self.scaler.scale(loss_sum).backward()

            total_loss_sum += float(loss_sum.detach() * grad_accum)
            total_tokens += int((lbl.view(-1) != -100).sum().item())

            if (idx + 1) % grad_accum == 0:
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_grad)
                self.scaler.step(self.opt)
                self.scaler.update()
                self.opt.zero_grad(set_to_none=True)
                if self.scheduler:
                    self.scheduler.step()

        avg_loss = total_loss_sum / max(1, total_tokens)
        ppl = math.exp(avg_loss)
        return {"loss": avg_loss, "ppl": ppl}

    @torch.no_grad()
    def generate(self, demos, query_inp, max_new_tokens=512) -> List[int]:
        seq = self.tok.pack_task(demos, query_inp)
        gen_start = self.tok.find_query_out_start(seq)
        seq = seq[:gen_start]
        x = torch.tensor(seq, dtype=torch.long, device=self.device).unsqueeze(0)

        for _ in range(max_new_tokens):
            mask = build_prefix_lm_mask(x[0].tolist()).to(self.device)
            logits = self.model(x, mask)[0, -1]

            allowed = allowed_next_tokens(x[0].tolist())
            if allowed is not None:
                filtered = torch.full_like(logits, float("-inf"))
                idxs = torch.tensor(allowed, dtype=torch.long, device=logits.device)
                filtered[idxs] = logits[idxs]
                logits = filtered

            if torch.isinf(logits).all():
                next_id = Vocab.EOS
            else:
                next_id = int(torch.argmax(logits))

            x = torch.cat([x, torch.tensor([[next_id]], dtype=torch.long, device=self.device)], dim=1)
            if next_id == Vocab.EOS:
                break

        return x[0].tolist()


# ==========================================================
#  Data IO & Metrics
# ==========================================================
@dataclass
class ArcTask:
    demos: List[Tuple[Grid, Grid]]
    query_inp: Grid
    target_out: Optional[Grid]
    task_id: str


def _normalize_solutions_entry(entry):
    """
    Превращает разные варианты solutions в список выходных гридов.
    Допустимые входы:
      - single grid:            [[...], [...], ...]
      - list of grids:          [ [[...]], [[...]], ... ]
      - kaggle-like:            {"test":[{"output": grid}, {"output": grid2}]}
    Возвращает: List[List[List[int]]]
    """
    if entry is None:
        return []

    # {"test":[{"output": ...}]}
    if isinstance(entry, dict) and "test" in entry:
        outs = []
        for x in entry["test"]:
            if isinstance(x, dict) and "output" in x:
                outs.append(x["output"])
        return outs

    # single grid: [[...]]
    if isinstance(entry, list) and entry and isinstance(entry[0], list) and entry and isinstance(entry[0][0], int):
        return [entry]  # одна матрица -> список из одной

    # list of grids: [ [[...]], [[...]] ]
    if isinstance(entry, list) and entry and isinstance(entry[0], list) and isinstance(entry[0][0], list):
        return entry

    return []


def load_arc_agi(challenges_path, solutions_path=None) -> List[ArcTask]:
    ch = json.load(open(challenges_path, "r"))
    sol = json.load(open(solutions_path, "r")) if solutions_path else {}
    tasks: List[ArcTask] = []

    for tid, obj in ch.items():
        demos = [(Grid(t["input"]), Grid(t["output"])) for t in obj.get("train", [])]
        tests = obj.get("test", [])
        # нормализуем решения (массив выходных гридов в том же порядке, что tests)
        sol_outs = _normalize_solutions_entry(sol.get(tid))

        for i, tpair in enumerate(tests):
            qin = Grid(tpair["input"])
            qout = Grid(sol_outs[i]) if i < len(sol_outs) else None
            tasks.append(ArcTask(demos, qin, qout, f"{tid}::test{i}"))
    return tasks


def make_training_sequences(tok: Tokenizer, tasks: List[ArcTask]) -> List[List[int]]:
    return [tok.pack_task(t.demos, t.query_inp) for t in tasks if t.target_out is not None]


@torch.no_grad()
def greedy_matches_gold_tail(trainer: ARCTrainer, demos, query_inp, gold_tail: List[int]) -> bool:
    # Гарантируем eval-режим
    trainer.model.eval()

    # Префикс до начала генерации
    seq = trainer.tok.pack_task(demos, query_inp)
    gen_start = trainer.tok.find_query_out_start(seq)
    seq = seq[:gen_start]
    x = torch.tensor(seq, dtype=torch.long, device=trainer.device).unsqueeze(0)

    # генерим максимум до длины эталона
    steps = len(gold_tail)
    for k in range(steps):
        # маска по текущей длине
        mask = build_prefix_lm_mask(x[0].tolist()).to(trainer.device)
        logits = trainer.model(x, mask)[0, -1]

        allowed = allowed_next_tokens(x[0].tolist())
        if allowed is not None:
            filtered = torch.full_like(logits, float("-inf"))
            idxs = torch.tensor(allowed, dtype=torch.long, device=logits.device)
            filtered[idxs] = logits[idxs]
            logits = filtered

        # greedy
        if torch.isinf(logits).all():
            next_id = Vocab.EOS
        else:
            next_id = int(torch.argmax(logits))

        # раннее сравнение с эталоном
        if next_id != gold_tail[k]:
            return False

        # дописываем токен и продолжаем
        x = torch.cat([x, torch.tensor([[next_id]], dtype=torch.long, device=trainer.device)], dim=1)

        # если и модель, и эталон дали EOS — успех и ранний выход
        if next_id == Vocab.EOS:
            # если EOS раньше, чем k==steps-1, значит gold_tail тоже EOS на этом месте → уже совпали
            return True

    # если модель ровно повторила gold_tail целиком (включая финальный EOS) — успех
    return True


@torch.no_grad()
def evaluate_exact_match(trainer: ARCTrainer, tasks: List[ArcTask]) -> Dict[str, Any]:
    trainer.model.eval()
    correct, total = 0, 0
    tok = trainer.tok

    gold_tails: Dict[str, List[int]] = {}

    for t in tqdm(tasks):
        if t.target_out is None:
            continue
        if t.task_id not in gold_tails:
            gold_tails[t.task_id] = tok.encode_query_output_tokens(t.target_out)  # содержит EOS

        ok = greedy_matches_gold_tail(trainer, t.demos, t.query_inp, gold_tails[t.task_id])
        correct += int(ok)
        total += 1

    return {"acc": correct / max(1, total), "n": total}


@torch.no_grad()
def evaluate_task_level(trainer: ARCTrainer, tasks: List[ArcTask]) -> Dict[str, Any]:
    trainer.model.eval()
    tok = trainer.tok

    groups: Dict[str, List[ArcTask]] = defaultdict(list)
    for t in tasks:
        tid = t.task_id.split("::")[0]
        groups[tid].append(t)

    gold_tails: Dict[str, List[int]] = {}

    correct = 0
    for tid, tt in groups.items():
        ok = True
        for t in tt:
            if t.target_out is None:
                ok = False
                break

            # кэшируем эталонный хвост с EOS
            gt = gold_tails.get(t.task_id)
            if gt is None:
                gt = tok.encode_query_output_tokens(t.target_out)  # включает EOS
                gold_tails[t.task_id] = gt

            # быстрый матчинг с ранним прерыванием и steps = len(gt)
            if not greedy_matches_gold_tail(trainer, t.demos, t.query_inp, gt):
                ok = False
                break

        if ok:
            correct += 1

    return {"acc": correct / max(1, len(groups)), "n": len(groups)}


def train_epoch(trainer: ARCTrainer, train_tasks: List[ArcTask], batch_size=8, grad_accum=1) -> Dict[str, float]:
    random.shuffle(train_tasks)
    tok = trainer.tok
    losses, ppls = [], []

    for i in tqdm(range(0, len(train_tasks), batch_size)):
        batch = train_tasks[i : i + batch_size]
        # TODO: augmentation, hor flip, rot90 x 4, shift, color mapping
        seqs = make_training_sequences(tok, batch)
        st = trainer.step(seqs, grad_accum=grad_accum)
        losses.append(st["loss"])
        ppls.append(st["ppl"])
    return {"loss": float(np.mean(losses)), "ppl": float(np.mean(ppls))}


def make_submission(trainer: ARCTrainer, test_tasks: List[ArcTask], out_path="submission.json"):
    by_tid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    tok = trainer.tok
    for t in test_tasks:
        gen = trainer.generate(t.demos, t.query_inp)
        try:
            pred = tok.decode_query_output(gen)
            out_grid = pred.grid
        except Exception:
            out_grid = [[0]]
        tid, _ = t.task_id.split("::")
        by_tid[tid].append({"input": t.query_inp.grid, "output": out_grid})
    sub = {tid: {"test": items} for tid, items in by_tid.items()}
    with open(out_path, "w") as f:
        json.dump(sub, f)
    print(f"[OK] Saved submission to {out_path}")


# ==========================================================
#  Main
# ==========================================================
def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "eval", "test"], default="train")
    parser.add_argument("--train_ch", type=str, default="data/arc-agi_training_challenges.json")
    parser.add_argument("--train_sol", type=str, default="data/arc-agi_training_solutions.json")
    parser.add_argument("--eval_ch", type=str, default="data/arc-agi_evaluation_challenges.json")
    parser.add_argument("--eval_sol", type=str, default="data/arc-agi_evaluation_solutions.json")
    parser.add_argument("--test_ch", type=str, default="data/arc-agi_test_challenges.json")
    parser.add_argument("--submission_path", type=str, default="submission.json")

    parser.add_argument("--epochs", type=int, default=3)
    # parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=1)

    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--no_scheduler", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--t_max", type=int, default=1000)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = TrainConfig(amp=not args.no_amp, use_scheduler=not args.no_scheduler, t_max=args.t_max)
    trainer = ARCTrainer(cfg)

    if args.mode == "train":
        train_tasks = load_arc_agi(args.train_ch, args.train_sol)
        train_tasks = [t for t in train_tasks if t.target_out is not None]

        eval_tasks = load_arc_agi(args.eval_ch, args.eval_sol)
        eval_tasks = [t for t in eval_tasks if t.target_out is not None]

        print(
            f"[data] train_pairs={len(train_tasks)}  eval_pairs={len(eval_tasks)}  "
            f"(effective_batch={TrainConfig.batch_size * args.grad_accum})"
        )

        for ep in range(1, args.epochs + 1):
            tr = train_epoch(trainer, train_tasks, batch_size=TrainConfig.batch_size, grad_accum=args.grad_accum)
            print(f"Epoch {ep:02d}: loss={tr['loss']:.6f}  ppl={tr['ppl']:.6f}  ")
            val_em = evaluate_exact_match(trainer, eval_tasks)
            task_em = evaluate_task_level(trainer, eval_tasks)
            print(
                f"Epoch {ep:02d}: loss={tr['loss']:.6f}  ppl={tr['ppl']:.6f}  "
                f"eval_pairEM={val_em['acc']:.4f} (n={val_em['n']})  "
                f"eval_taskEM={task_em['acc']:.4f} (tasks={task_em['n']})"
            )

    elif args.mode == "eval":
        eval_tasks = load_arc_agi(args.eval_ch, args.eval_sol)
        eval_tasks = eval_tasks[:20]
        print(f"[data] eval_pairs={len(eval_tasks)}")
        val_em = evaluate_exact_match(trainer, eval_tasks)
        task_em = evaluate_task_level(trainer, eval_tasks)
        print(
            f"[evaluation] pairEM={val_em['acc']:.4f} (n={val_em['n']})  "
            f"taskEM={task_em['acc']:.4f} (tasks={task_em['n']})"
        )

    elif args.mode == "test":
        test_tasks = load_arc_agi(args.test_ch, None)
        print(f"[data] test_pairs={len(test_tasks)}")
        make_submission(trainer, test_tasks, out_path=args.submission_path)


if __name__ == "__main__":
    main()
#  python arc_nlp_pipeline.py --mode train
