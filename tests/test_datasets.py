import json
import pytest
from alice.datasets import Dataset
from alice.evaluate import evaluate


@pytest.mark.parametrize('name', ['realization_time_series', 'mechanism_time_series'])
def test_temporal_benchmarks_reject_subgraphs_before_inference(tmp_path, name):
    dataset_dir = tmp_path / name
    dataset_dir.mkdir()
    (dataset_dir / 'manifest.json').write_text(json.dumps({
        'name': name,
        'task': {'id': 'invariance'},
        'episodes': [{'metadata': {'mode': 'time_series'}}],
    }))
    dataset = Dataset(dataset_dir)
    output = tmp_path / 'results'
    with pytest.raises(ValueError, match='temporal benchmarks require a full-table mode'):
        evaluate(object(), dataset, output, mode='subgraph_target_permutation')
    assert not output.exists()
