"""Load the validation-selected convolutional models used by the experiment and demo."""
from functools import lru_cache
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path

import numpy as np

from .runtime import compact_path, compact_status, matches_validation_grid, results_root
MODEL_IDS = ('compact_unet', 'ege_unet', 'unet2015')


def run_directory(name, comparison_root=None):
    if name not in MODEL_IDS:
        raise ValueError(f'Unknown trained architecture: {name}')
    if name == 'compact_unet':
        return compact_path().parent
    return (Path(comparison_root) if comparison_root else results_root() / 'architecture-comparison')/name


@lru_cache(maxsize=8)
def _digest(path, modified, size):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def valid_selection(run, freeze):
    if freeze['training_test_access'] is not False or not matches_validation_grid(freeze):
        return False
    for filename, key in [('config.json', 'config_sha256'), ('best.pth', 'checkpoint_sha256')]:
        path = run / filename
        stat = path.stat()
        if _digest(path, stat.st_mtime_ns, stat.st_size) != freeze[key]:
            return False
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    return isinstance(config, dict) and config.get('model') == run.name


def trained_status(name, comparison_root=None):
    if name == 'compact_unet':
        return compact_status()
    run = run_directory(name, comparison_root)
    try:
        freeze = json.loads((run/'frozen-selection.json').read_text('utf-8'))
        threshold = float(freeze['threshold'])
        if not valid_selection(run, freeze):
            raise ValueError('Invalid validation selection')
        ready = (run/'best.pth').is_file() and find_spec('torch') is not None
    except (OSError, ValueError, KeyError, TypeError):
        ready, threshold = False, None
    return {'inference_ready': ready, 'threshold': threshold}


@lru_cache(maxsize=3)
def _load(name, path, modified, expected_sha):
    import torch
    from .comparison_models import build_model
    from .compact_model import load_compact_checkpoint
    with open(path,'rb') as source:
        if hashlib.file_digest(source,'sha256').hexdigest() != expected_sha:
            raise RuntimeError(f'Checkpoint does not match frozen validation selection: {name}')
    if name == 'compact_unet':
        model,size,_ = load_compact_checkpoint(path)
        return model,size
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('model') != name:
        raise RuntimeError(f'Wrong checkpoint architecture: {name}')
    model=build_model(name)
    model.load_state_dict(payload['state_dict'],strict=True)
    return model.eval(),128


def load_model(name, comparison_root=None):
    run=run_directory(name,comparison_root)
    freeze=json.loads((run/'frozen-selection.json').read_text('utf-8'))
    path = compact_path() if name == 'compact_unet' else run / 'best.pth'
    if name != 'compact_unet' and not valid_selection(run, freeze):
        raise RuntimeError('Model or validation metadata mismatch: ' + name)
    model,size=_load(name, str(path), path.stat().st_mtime_ns, freeze['checkpoint_sha256'])
    return model,size,freeze


def predict_trained(image,name,comparison_root=None):
    if name == 'compact_unet':
        from .compact_model import predict_compact
        status = compact_status()
        if not status['inference_ready']:
            raise RuntimeError(status['error'] or 'Compact U-Net unavailable')
        return predict_compact(image, status['checkpoint_path'])
    import torch
    from .compact_model import resize_compact_input
    from .inference import probabilities_from_logits
    model,size,_=load_model(name,comparison_root)
    arr=np.asarray(resize_compact_input(image,size),dtype=np.float32)/255
    x=torch.from_numpy(arr).permute(2,0,1).unsqueeze(0)
    with torch.inference_mode():
        return probabilities_from_logits(model(x), image.size)
