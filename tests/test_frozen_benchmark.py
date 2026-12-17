"""Check the saved predictions and the exact validation selection used in the UI."""
import hashlib
import json

import numpy as np
from PIL import Image
import pytest

from backend.trained_architectures import trained_status


@pytest.fixture
def selection(tmp_path, monkeypatch):
    run = tmp_path / 'ege_unet'
    run.mkdir()
    checkpoint = b'tiny test fixture'
    config = b'{"model":"ege_unet"}'
    (run / 'best.pth').write_bytes(checkpoint)
    (run / 'config.json').write_bytes(config)
    grid = [{'threshold': .35, 'valid_dice': .7}, {'threshold': .4, 'valid_dice': .7}]
    frozen = dict(grid[0], threshold_search=grid, training_test_access=False,
                  config_sha256=hashlib.sha256(config).hexdigest(),
                  checkpoint_sha256=hashlib.sha256(checkpoint).hexdigest())
    (run / 'frozen-selection.json').write_text(json.dumps(frozen), encoding='utf-8')
    monkeypatch.setattr('backend.trained_architectures.find_spec', lambda name: True)
    assert trained_status('ege_unet', tmp_path) == {'inference_ready': True, 'threshold': .35}
    return run, frozen


@pytest.mark.parametrize('change', [
    {'threshold': .4}, {'threshold': '0.35'}, {'training_test_access': True},
    {'valid_dice': .6}, {'threshold_search': []}, {'checkpoint_sha256': '0' * 64},
    {'config_sha256': '0' * 64}, {'threshold_search': [{'threshold': .35, 'valid_dice': 2.0}],
                              'valid_dice': 2.0},
])
def test_inconsistent_selection_disables_inference(selection, change):
    run, frozen = selection
    (run / 'frozen-selection.json').write_text(json.dumps({**frozen, **change}), encoding='utf-8')
    assert trained_status('ege_unet', run.parent) == {'inference_ready': False, 'threshold': None}


@pytest.mark.parametrize('key', ['best.pth', 'config.json', 'frozen-selection.json'])
def test_incomplete_run_is_unavailable(selection, key):
    run, _ = selection
    (run / key).unlink()
    assert not trained_status('ege_unet', run.parent)['inference_ready']


def test_csv_index_distinguishes_methods_but_rejects_duplicates(tmp_path):
    pytest.importorskip('torch')
    from scripts.verify_benchmark import index_rows
    path = tmp_path / 'scores.csv'
    csv = 'method,id\nbaseline,x\ncompact,x\n'
    path.write_text(csv, encoding='utf-8-sig')
    assert set(index_rows(path)) == {('baseline', 'x'), ('compact', 'x')}
    path.write_text(csv + 'baseline,x\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Duplicate'):
        index_rows(path)


def test_reference_mask_and_scores_cannot_broadcast_or_hide_nan(tmp_path):
    pytest.importorskip('torch')
    from scripts.verify_benchmark import compare_prediction, SCORES
    path = tmp_path / 'stored.png'
    pred = np.zeros((2, 2), dtype=bool)
    scores = dict.fromkeys(SCORES, 1.0)
    Image.new('L', (1, 2)).save(path)
    with pytest.raises(ValueError, match='shape'):
        compare_prediction(path, pred, scores, scores)
    Image.new('L', (2, 2)).save(path)
    with pytest.raises(ValueError, match='finite'):
        compare_prediction(path, pred, scores, {**scores, 'recall': 'nan'})
    pred[0, 1] = True
    assert compare_prediction(path, pred, scores, {**scores, 'iou': .5}) == (1, .5)
