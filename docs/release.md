# Published artifacts

The model and datasets are available in the
[ALICE collection](https://huggingface.co/collections/SWARM-Lab/alice-6b303db3d933f0dccb28ae7e).

| Repository | Content |
|---|---|
| [SWARM-Lab/ALICE](https://huggingface.co/SWARM-Lab/ALICE) | Paper checkpoint, architecture configuration, fitted decoder |
| [SWARM-Lab/ALICE-Eval](https://huggingface.co/datasets/SWARM-Lab/ALICE-Eval) | ALICE Synthetic Suite and seven paper invariance datasets |

```python
from alice import ALICE
from alice.datasets import load_dataset

model = ALICE.from_pretrained()
dataset = load_dataset("alice_synthetic_suite")
```

The API downloads artifacts from these repositories and reuses the standard
Hugging Face cache. Public downloads require no token. No model or dataset
files need to be placed inside the code repository.

The paper checkpoint is distributed as safetensors, with architecture
configuration and the fitted decoder stored separately. Training optimizer
states and intermediate ablation checkpoints are not included.
