"""Evaluate frozen episodes and save complete inference outputs for later analysis."""
import argparse
import json
from itertools import islice
from pathlib import Path
import numpy as np
from .api import ALICE, MODES
from .datasets import load_dataset
from .metrics import get_task
from .decoder import decode_graph, predict_threshold
from .metrics.types import Prediction
from ._timeseries import LagDesign, lag_predict, lag_predict_target, logits_to_probabilities

def request_seed(episode_key, request_key, seed):
    label = f"{episode_key}/{request_key}"
    return seed + sum((index+1)*ord(char) for index,char in enumerate(label))

def predict_series(model, table, mode, target, seed, n_permutations=None):
    """Paper temporal preprocessing: 8 lags, stride 2, cap 2048, station max reduction."""
    design = LagDesign(k=8, stride=2, rows=2048)
    def null_tokens(values):
        y = np.random.default_rng(0).standard_normal(len(values)).astype(np.float32)
        return model._tokens(values, y, True)
    def target_tokens(x, y):
        return model._tokens(x, y, False)
    if mode == "null_target":
        logits = lag_predict(table, design, null_tokens)
        np.fill_diagonal(logits, 0)
        return Prediction(logits_to_probabilities(logits), logits).validated(table.shape[1])
    targets = [target]
    if mode == "target_permutation":
        count = 10 if n_permutations is None else n_permutations
        if count < 1:
            raise ValueError("n_permutations must be positive")
        targets = np.random.default_rng(seed).choice(table.shape[1], min(count, table.shape[1]), replace=False)
    elif mode != "target":
        raise ValueError("temporal benchmarks support null_target, target, or target_permutation")
    outputs = [lag_predict_target(table, design, int(t), target_tokens) for t in targets]
    for logits in outputs:
        np.fill_diagonal(logits, 0)
    return Prediction(np.mean([logits_to_probabilities(x) for x in outputs],axis=0),
                      np.mean(outputs,axis=0)).validated(table.shape[1])

def evaluate(model, dataset, output, *, mode="null_target", seed=0, n_permutations=None,
             subgraph_size=30, limit=None):
    """Write scores/logits/decoded graphs per episode plus metric rows and summaries.

    Output must be a new directory, so an earlier analysis cannot be overwritten.
    No inference results are discarded. Limit is for smoke checks, not paper reports.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if dataset.is_time_series and mode.startswith("subgraph"):
        raise ValueError("temporal benchmarks require a full-table mode")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    task = get_task(dataset.task)
    rows = []
    index = []
    episodes = iter(dataset) if limit is None else islice(dataset,limit)
    for i, episode in enumerate(episodes):
        predictions, arrays = {}, {}
        adjacency = None
        details = []
        for request in task.requests(episode):
            local_seed = request_seed(episode.key, request.request_key, seed)
            if request.mode == "time_series":
                pred = predict_series(model, request.table, mode, request.target_index, local_seed, n_permutations)
                threshold = predict_threshold(model.decoder, pred.probabilities)
                adjacency = decode_graph(pred.probabilities, threshold)
                arrays[f"{request.request_key}/adjacency"] = adjacency
                details.append({"request":request.request_key, "seed":local_seed, "threshold":threshold})
            else:
                result = model.predict(request.table, mode=mode,
                    target=request.target_index if mode == "target" else None,
                    n_permutations=n_permutations, subgraph_size=subgraph_size, seed=local_seed)
                pred = Prediction(result.scores, result.logits)
                adjacency = result.adjacency
                arrays[f"{request.request_key}/adjacency"] = adjacency
                arrays[f"{request.request_key}/coverage"] = result.coverage
                details.append({"request":request.request_key, "threshold":result.threshold, **result.metadata})
            predictions[request.request_key] = pred
            arrays[f"{request.request_key}/scores"] = pred.probabilities
            arrays[f"{request.request_key}/logits"] = pred.logits
        filename = f"{i:05d}.npz"
        np.savez_compressed(output/filename, **arrays)
        index.append({"episode":episode.key, "file":filename, "requests":details})
        scored = task.score(episode, predictions, adjacency=adjacency) if dataset.task == "graph_recovery" else task.score(episode, predictions)
        rows.extend({"episode":episode.key, **row} for row in scored)
        # Persist completed metadata even if a later episode fails.
        (output/"index.json").write_text(json.dumps(index,indent=2)+"\n")
        (output/"metrics.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    report = {"dataset":dataset.name, "episodes":len(index), "mode":mode, "seed":seed,
              "n_permutations":n_permutations, "subgraph_size":subgraph_size,
              **task.aggregate(rows)}
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--model", default="SWARM-Lab/ALICE", help="Hugging Face model repository ID")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device")
    parser.add_argument("--mode", choices=MODES, default="null_target")
    parser.add_argument("--n-permutations", type=int)
    parser.add_argument("--subgraph-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    model = ALICE.from_pretrained(args.model, device=args.device)
    dataset = load_dataset(args.dataset)
    report = evaluate(model, dataset, args.output, mode=args.mode, seed=args.seed,
                      n_permutations=args.n_permutations, subgraph_size=args.subgraph_size, limit=args.limit)
    print(json.dumps(report["headline"],indent=2))

if __name__ == "__main__":
    main()
