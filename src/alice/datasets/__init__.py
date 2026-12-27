"""Download and iterate the frozen ALICE benchmarks."""
import json
from importlib.resources import files
from pathlib import Path
import numpy as np
from huggingface_hub import hf_hub_download
from ..metrics.types import Episode

CATALOG = json.loads(files(__package__).joinpath("catalog.json").read_text())

class Dataset:
    def __init__(self, path):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.name = self.manifest["name"]
        self.task = self.manifest["task"]["id"]
        self.display_name = self.manifest.get("display_name", self.name)
        self.is_time_series = any(
            row.get("metadata", {}).get("mode") == "time_series"
            for row in self.manifest["episodes"]
        )

    def __len__(self):
        return len(self.manifest["episodes"])

    def __iter__(self):
        with np.load(self.path / "episodes.npz", allow_pickle=False) as archive:
            for row in self.manifest["episodes"]:
                arrays = {field: archive[f"{row['key']}/{field}"] for field in row["fields"]}
                yield Episode(row["key"], arrays, row["metadata"], row["target_index"])

def load_dataset(name, *, repo_id="SWARM-Lab/ALICE-Eval"):
    """Download the named benchmark from Hugging Face, reusing its standard cache."""
    if name not in {row["name"] for row in CATALOG}:
        raise ValueError(f"unknown dataset {name!r}; see alice.datasets.CATALOG")
    manifest = hf_hub_download(repo_id, f"{name}/manifest.json", repo_type="dataset")
    hf_hub_download(repo_id, f"{name}/episodes.npz", repo_type="dataset")
    return Dataset(Path(manifest).parent)
