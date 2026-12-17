"""Replay archived experiments on CPU. No training or writes to the study outputs."""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from backend.baseline import baseline_probability
from backend.compact_model import predict_compact
from backend.inference import predict_transunet
from backend.metrics import METRIC_NAMES, boundary_f1, segmentation_metrics
from backend.pixel_model import predict_pixel_model, load_pixel_model
from backend.runtime import matches_validation_grid
from backend.trained_architectures import predict_trained, load_model
from scripts.audit_data import discover_samples, file_sha256
from scripts.evaluate import load_reference
from scripts.evaluate_architecture import SETS, DEFAULT_OUT, verify_inputs

STUDY = DEFAULT_OUT.parent / 'completion'
PRIMARY = 'bce_dice_aug_s406'
SCORES = (*METRIC_NAMES, 'boundary_f1')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def index_rows(path, default=None):
    rows = {}
    with path.open(encoding='utf-8-sig', newline='') as source:
        for row in csv.DictReader(source):
            key = (row.get('method', default), row['id'])
            if key in rows:
                raise ValueError(f'Duplicate row {key} in {path}')
            rows[key] = row
    return rows


def compare_prediction(path, pred, scores, expected):
    """Require a matching 2-D grid and a finite value for every metric."""
    with Image.open(path) as stored:
        mask = np.asarray(stored)
        if mask.shape != pred.shape:
            raise ValueError(f'Mask shape mismatch in {path}: {mask.shape} vs {pred.shape}')
        different = int(np.count_nonzero(pred != (mask > 0)))
    deltas = [abs(scores[k] - float(expected[k])) for k in SCORES]
    if not np.isfinite(deltas).all():
        raise ValueError(f'Non-finite metric for {path}')
    return different, max(deltas)


def predictors():
    models = {
        'baseline': (.5, baseline_probability),
        'pixel_logistic': (load_pixel_model()['threshold'], predict_pixel_model),
        'transunet': (.5, predict_transunet),
    }
    for name in ['ege_unet', 'unet2015']:
        _, _, selection = load_model(name)
        models[name] = (selection['threshold'], lambda x, k=name: predict_trained(x, k))
    for run in sorted((STUDY/'compact-final').glob('*/frozen-selection.json')):
        selection = read_json(run)
        model = run.parent/'best.pth'
        if (file_sha256(model) != selection['checkpoint_sha256']
                or file_sha256(run.parent/'config.json') != selection['config_sha256']
                or selection['test_accessed'] is not False or not matches_validation_grid(selection)):
            raise ValueError(f'Checkpoint or selection mismatch in {run.parent}')
        models[run.parent.name] = (selection['threshold'], lambda x, p=model: predict_compact(x, p))
    if len(models) != 11 or PRIMARY not in models:
        raise ValueError('Expected six frozen Compact runs and five comparators.')
    return models


def replay(label, models, limit):
    directory, count = SETS[label]
    archive = STUDY/f'evaluation-{label}'
    summary = read_json(archive/'summary.json')
    samples = discover_samples(directory, 'test')
    if len(samples) != count:
        raise ValueError(f'Expected {count} images in {directory}')
    verify_inputs(samples, directory, summary)
    rows = index_rows(archive/'per_image.csv')
    masks = {name: archive/'masks'/name for name in models}
    for name in ['ege_unet', 'unet2015']:
        folder = DEFAULT_OUT/name/'evaluation'
        additional = index_rows(folder/f'{label}.csv', name)
        if rows.keys() & additional.keys():
            raise ValueError(f'Duplicate predictions for {name} on {label}')
        rows.update(additional)
        masks[name] = folder/label/'masks'
    if set(rows) != {(name, s['id']) for s in samples for name in models}:
        raise ValueError(f'Incomplete or unexpected CSV rows for {label}')
    values = {name: [] for name in models}
    mismatches = []
    for index, sample in enumerate(samples[:limit], 1):
        image_id = sample['id']
        with Image.open(sample['image']) as photo:
            rgb = photo.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR)
        target, _ = load_reference(sample, (256, 256))
        for name, (threshold, predict) in models.items():
            expected = rows[name, image_id]
            if threshold != float(expected['threshold']):
                raise ValueError(f'Unexpected threshold for {name}')
            probabilities = predict(rgb)
            if probabilities.shape != target.shape or not np.isfinite(probabilities).all():
                raise ValueError(f'Invalid scores on {image_id} for {name}')
            pred = probabilities >= threshold
            scores = segmentation_metrics(pred, target)
            scores['boundary_f1'] = boundary_f1(pred, target)
            values[name].append([scores[k] for k in SCORES])
            different, delta = compare_prediction(masks[name]/f'{image_id}.png', pred, scores, expected)
            if different or delta > 1e-9:
                mismatches.append(dict(id=image_id, method=name, pixels=different, max_error=delta))
        if index == 1 or index % 25 == 0:
            print(label, index, 'mismatches', len(mismatches), flush=True)
    return dict(images=len(samples[:limit]), mismatches=mismatches,
                macro={k: dict(zip(SCORES, np.mean(v, axis=0))) for k, v in values.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, help='Replay the first N images of each set.')
    parser.add_argument('--output', type=Path, required=True, help='New JSON path')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('limit must be positive')
    if args.output.exists():
        parser.error('choose a new output file')
    os.environ['TRANSUNET_DEVICE'] = 'cpu'
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    models = predictors()
    result = {label: replay(label, models, args.limit) for label in SETS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as dest:
        json.dump(result, dest, indent=2, allow_nan=False)
    if any(run['mismatches'] for run in result.values()):
        raise SystemExit(f'Check discrepancies in {args.output}')


if __name__ == '__main__':
    main()
