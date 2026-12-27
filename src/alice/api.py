"""Inference for the paper's 454k ALICE checkpoint."""
from dataclasses import dataclass
import json
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from ._model.network import DAGEstimator
from .decoder import decode_graph, predict_threshold

MODES = ("null_target", "target", "target_permutation", "subgraph_null_permutation", "subgraph_target_permutation")

@dataclass
class Result:
    """Matrices use [cause, effect] in the original column order; diagonals are zero."""
    scores: np.ndarray
    logits: np.ndarray
    adjacency: np.ndarray | None
    threshold: float | None
    coverage: np.ndarray
    columns: tuple
    metadata: dict

class ALICE:
    def __init__(self, network, decoder, device):
        self.network = network.to(device).eval()
        self.decoder = decoder
        self.device = torch.device(device)

    @classmethod
    def from_pretrained(cls, repo_id="SWARM-Lab/ALICE", *, device=None):
        """Download the model bundle from Hugging Face, reusing its standard cache."""
        def resolve(name):
            return Path(hf_hub_download(repo_id, filename=name))
        config = json.loads(resolve("config.json").read_text())
        decoder = json.loads(resolve("decoder.json").read_text())
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        keys = ("d", "r", "n_blocks", "n_pooled_blocks", "nhead", "max_rows", "symmetric")
        network = DAGEstimator(**{k: config[k] for k in keys}, device="cpu")
        network.load_state_dict(load_file(str(resolve("model.safetensors"))), strict=True)
        return cls(network, decoder, device)

    @torch.inference_mode()
    def _tokens(self, features, target, null):
        return self.network(torch.as_tensor(np.ascontiguousarray(features), device=self.device),
                            torch.as_tensor(np.ascontiguousarray(target), device=self.device),
                            null_target=null).float().cpu().numpy()

    def _base(self, table, target=None):
        width = table.shape[1]
        if target is None:
            placeholder = np.random.default_rng(0).standard_normal(len(table)).astype(np.float32)
            logits = self._tokens(table, placeholder, True)[:width, :width].copy()
        else:
            order = [i for i in range(width) if i != target] + [target]
            values = table[:, order]
            raw = self._tokens(values[:, :-1], values[:, -1], False)
            logits = np.zeros_like(raw)
            logits[np.ix_(order, order)] = raw
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))
        np.fill_diagonal(logits, 0)
        np.fill_diagonal(scores, 0)
        return scores.astype(np.float32), logits.astype(np.float32)

    def predict(self, table, *, mode="subgraph_target_permutation", target=None,
                n_permutations=None, subgraph_size=30, seed=0, decoder="paper"):
        """Predict directed scores and optionally decode them with the paper calibrator.

        ``target`` is a zero-based column index (or DataFrame column name).
        Target permutation averages probabilities over up to 10 distinct targets.
        Subgraph modes average logits over 64 random subsets of up to 30 columns.
        ``coverage[i,j]`` counts contributing passes. Uncovered pairs have score 0.5.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if decoder not in ("paper", None):
            raise ValueError("decoder must be 'paper' or None")
        columns = tuple(table.columns) if hasattr(table, "columns") else None
        values = np.asarray(table, dtype=np.float32)
        if values.ndim != 2 or min(values.shape) < 2 or not np.isfinite(values).all():
            raise ValueError("table must be a finite numeric matrix with at least two rows and columns")
        width = values.shape[1]
        columns = columns if columns is not None else tuple(range(width))
        if mode == "target":
            if isinstance(target, str) and target in columns:
                if columns.count(target) != 1:
                    raise ValueError("target column name must be unique")
                target = columns.index(target)
            if not isinstance(target, Integral) or isinstance(target, bool) or not 0 <= target < width:
                raise ValueError("target mode requires a valid target column index or name")
        elif target is not None:
            raise ValueError("target is only used in target mode")
        ensemble = "permutation" in mode
        if not ensemble and n_permutations is not None:
            raise ValueError("n_permutations is only used by permutation modes")
        count = n_permutations if n_permutations is not None else (10 if mode == "target_permutation" else 64)
        if not isinstance(count, Integral) or isinstance(count, bool) or count < 1:
            raise ValueError("n_permutations must be a positive integer")
        if not isinstance(subgraph_size, Integral) or isinstance(subgraph_size, bool) or subgraph_size < 2:
            raise ValueError("subgraph_size must be an integer >= 2")
        rng = np.random.default_rng(seed)
        coverage = np.zeros((width, width), dtype=np.int32)
        meta = {"mode": mode, "seed": seed}
        if mode in ("null_target", "target"):
            scores, logits = self._base(values, target if mode == "target" else None)
            coverage[:] = 1
            meta["calls"] = 1
        elif mode == "target_permutation":
            targets = rng.choice(width, size=min(count, width), replace=False)
            outputs = [self._base(values, int(t)) for t in targets]
            scores = np.mean([x[0] for x in outputs], axis=0)
            logits = np.mean([x[1] for x in outputs], axis=0)
            coverage[:] = len(targets)
            meta.update(calls=len(targets), targets=targets.tolist())
        else:
            summed = np.zeros((width, width), dtype=np.float64)
            subsets = []
            for _ in range(count):
                subset = rng.permutation(width)[:min(subgraph_size, width)]
                _, raw = self._base(values[:, subset], len(subset)-1 if mode == "subgraph_target_permutation" else None)
                summed[np.ix_(subset, subset)] += raw
                coverage[np.ix_(subset, subset)] += 1
                subsets.append(subset.tolist())
            logits = np.zeros((width, width), dtype=np.float32)
            covered = coverage > 0
            logits[covered] = (summed[covered] / coverage[covered]).astype(np.float32)
            scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))
            meta.update(calls=count, subsets=subsets)
        np.fill_diagonal(scores, 0)
        np.fill_diagonal(logits, 0)
        np.fill_diagonal(coverage, 0)
        threshold = predict_threshold(self.decoder, scores) if decoder == "paper" else None
        adjacency = decode_graph(scores, threshold) if threshold is not None else None
        return Result(scores, logits, adjacency, threshold, coverage, columns, meta)
