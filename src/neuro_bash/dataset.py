"""NL2SH-ALFA dataset loading, leakage filtering, and stratified splitting."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass

from neuro_bash.config import BenchmarkConfig

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")


@dataclass(frozen=True)
class BashTask:
    """Single natural-language-to-Bash task with one or more valid references."""

    task_id: int
    nl: str
    refs: list[str]
    difficulty: int | None = None

    @property
    def primary_ref(self) -> str:
        return self.refs[0] if self.refs else ""

    @property
    def alt_ref(self) -> str:
        return self.refs[1] if len(self.refs) > 1 else ""


@dataclass
class TaskDatasetBundle:
    """Leak-free train/val/test split bundle for NL2SH-ALFA."""

    evo_train: list[BashTask]
    evo_val: list[BashTask]
    test: list[BashTask]
    num_filtered_leaks: int = 0
    num_deduped_train: int = 0

    def _complexity_strata(self) -> list[list[BashTask]]:
        ordered = sorted(self.evo_train, key=lambda t: (len(t.primary_ref), t.task_id))
        n = len(ordered)
        if n < 3:
            return [ordered]
        c1 = n // 3
        c2 = (2 * n) // 3
        return [ordered[:c1], ordered[c1:c2], ordered[c2:]]

    def sample_train_batch(
        self,
        generation: int,
        batch_size: int,
        seed: int,
        overlap: float = 0.0,
    ) -> list[BashTask]:
        """Deterministically sample a complexity-stratified, optionally overlapping mini-batch."""
        if not self.evo_train:
            raise ValueError("evo_train dataset is empty")
        if batch_size >= len(self.evo_train):
            rng = random.Random(seed + generation * 1009)
            shuffled = list(self.evo_train)
            rng.shuffle(shuffled)
            return shuffled

        strata = self._complexity_strata()
        current_batch: list[BashTask] = []
        start_gen = generation if overlap <= 0.0 or generation <= 1 else 1
        for gen_step in range(start_gen, generation + 1):
            rng = random.Random(seed + gen_step * 1009)
            kept: list[BashTask] = []
            if gen_step > 1 and overlap > 0.0 and current_batch:
                keep_n = min(len(current_batch), max(0, int(batch_size * overlap)))
                if keep_n > 0:
                    kept = rng.sample(current_batch, keep_n)

            kept_ids = {t.task_id for t in kept}
            need = batch_size - len(kept)
            fresh: list[BashTask] = []
            num_strata = len(strata)
            per_stratum = need // num_strata
            remainder = need % num_strata
            for s_idx, stratum in enumerate(strata):
                take = per_stratum + (1 if s_idx < remainder else 0)
                pool = [t for t in stratum if t.task_id not in kept_ids]
                if len(pool) >= take:
                    chosen = rng.sample(pool, take)
                else:
                    chosen = list(pool)
                fresh.extend(chosen)
                kept_ids.update(t.task_id for t in chosen)

            if len(kept) + len(fresh) < batch_size:
                remaining_pool = [t for t in self.evo_train if t.task_id not in kept_ids]
                shortfall = min(len(remaining_pool), batch_size - len(kept) - len(fresh))
                if shortfall > 0:
                    fresh.extend(rng.sample(remaining_pool, shortfall))

            current_batch = kept + fresh
            rng.shuffle(current_batch)

        return current_batch


def normalize_nl(text: str) -> str:
    """Normalize a natural language instruction for exact/near-duplicate leakage filtering."""
    lowered = text.lower().strip()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", no_punct).strip()


def _stratified_sample(
    tasks: list[BashTask],
    k: int,
    rng: random.Random,
) -> tuple[list[BashTask], list[BashTask]]:
    """Split `tasks` into (sampled_k, remaining) preserving difficulty proportions if present."""
    if k >= len(tasks):
        copied = list(tasks)
        rng.shuffle(copied)
        return copied, []

    buckets: dict[int | None, list[BashTask]] = defaultdict(list)
    for t in tasks:
        buckets[t.difficulty].append(t)

    sampled: list[BashTask] = []
    remaining: list[BashTask] = []
    total = len(tasks)

    # Sort bucket keys deterministically
    keys = sorted(buckets.keys(), key=lambda x: (-1 if x is None else x))
    allocated = 0
    for idx, key in enumerate(keys):
        group = list(buckets[key])
        rng.shuffle(group)
        if idx == len(keys) - 1:
            take = max(0, min(len(group), k - allocated))
        else:
            take = max(0, min(len(group), round(k * len(group) / total)))
        sampled.extend(group[:take])
        remaining.extend(group[take:])
        allocated += take

    # Top up or trim in case rounding drifted by 1
    if len(sampled) < k and remaining:
        rng.shuffle(remaining)
        need = k - len(sampled)
        sampled.extend(remaining[:need])
        remaining = remaining[need:]
    elif len(sampled) > k:
        rng.shuffle(sampled)
        overflow = len(sampled) - k
        remaining.extend(sampled[:overflow])
        sampled = sampled[overflow:]

    rng.shuffle(sampled)
    rng.shuffle(remaining)
    return sampled, remaining


def build_bundle_from_rows(
    train_rows: list[dict],
    test_rows: list[dict],
    val_size: int = 150,
    test_limit: int | None = None,
    seed: int = 42,
) -> TaskDatasetBundle:
    """Construct a leak-free TaskDatasetBundle from raw train/test row dicts."""
    test_tasks: list[BashTask] = []
    test_norm_set: set[str] = set()

    for idx, row in enumerate(test_rows):
        nl = str(row.get("nl", "")).strip()
        bash1 = str(row.get("bash", "")).strip()
        bash2 = str(row.get("bash2", "") or "").strip()
        refs = [r for r in (bash1, bash2) if r]
        if not nl or not refs:
            continue
        diff_raw = row.get("difficulty")
        difficulty = int(diff_raw) if diff_raw is not None else None
        test_tasks.append(BashTask(task_id=idx, nl=nl, refs=refs, difficulty=difficulty))
        test_norm_set.add(normalize_nl(nl))

    if test_limit is not None and test_limit < len(test_tasks):
        rng_test = random.Random(seed)
        selected_test, _ = _stratified_sample(test_tasks, test_limit, rng_test)
        test_tasks = selected_test

    seen_train_norms: set[str] = set()
    filtered_train: list[BashTask] = []
    num_filtered_leaks = 0
    num_deduped = 0

    for idx, row in enumerate(train_rows):
        nl = str(row.get("nl", "")).strip()
        bash = str(row.get("bash", "")).strip()
        if not nl or not bash:
            continue
        norm = normalize_nl(nl)
        if not norm:
            continue
        if norm in test_norm_set:
            num_filtered_leaks += 1
            continue
        if norm in seen_train_norms:
            num_deduped += 1
            continue
        seen_train_norms.add(norm)
        filtered_train.append(BashTask(task_id=idx, nl=nl, refs=[bash], difficulty=None))

    rng = random.Random(seed)
    actual_val_size = min(val_size, max(1, len(filtered_train) // 5)) if filtered_train else 0
    evo_val, evo_train = _stratified_sample(filtered_train, actual_val_size, rng)

    return TaskDatasetBundle(
        evo_train=evo_train,
        evo_val=evo_val,
        test=test_tasks,
        num_filtered_leaks=num_filtered_leaks,
        num_deduped_train=num_deduped,
    )


def load_nl2sh_alfa(config: BenchmarkConfig) -> TaskDatasetBundle:
    """Download and construct the leak-free NL2SH-ALFA benchmark bundle via Hugging Face."""
    from datasets import load_dataset

    raw_train = load_dataset(config.dataset_id, "train", split="train")
    raw_test = load_dataset(config.dataset_id, "test", split="train")
    return build_bundle_from_rows(
        train_rows=list(raw_train),
        test_rows=list(raw_test),
        val_size=config.val_size,
        test_limit=config.test_limit,
        seed=config.seed,
    )
