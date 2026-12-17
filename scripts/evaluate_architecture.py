"""Evaluate a frozen model against the exact RGB images and masks of the archived benchmark."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
import torch

from backend.metrics import boundary_f1, segmentation_metrics
from backend.trained_architectures import load_model, predict_trained
from scripts.audit_data import discover_samples, file_sha256
from scripts.evaluate import load_reference
from scripts.train_compact import write_json

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_OUT=ROOT/'results/architecture-comparison'
SETS={'local':(ROOT/'data',295),'isic':(ROOT/'data_external/isic2018_validation',100)}


def verify_inputs(samples, directory, archive):
    expected={item['id']:item for item in archive['input_inventory']}
    if len(samples)!=len(expected) or {s['id'] for s in samples}!=set(expected):
        raise ValueError('The evaluation IDs differ from the published benchmark.')
    for s in samples:
        source=expected[s['id']]
        masks={p.relative_to(directory).as_posix():p for p in s['masks']}
        if (s['image'].relative_to(directory).as_posix()!=source['image'] or
                file_sha256(s['image'])!=source['image_sha256'] or
                set(masks)!={m['path'] for m in source['masks']} or
                any(file_sha256(masks[m['path']])!=m['sha256'] for m in source['masks'])):
            raise ValueError('Image/annotation mismatch: '+s['id'])


def evaluate(model_name, output=DEFAULT_OUT, threads=4):
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    run=output/model_name
    _,_,selection=load_model(model_name,output)
    config=json.loads((run/'config.json').read_text('utf-8'))
    history=json.loads((run/'history.json').read_text('utf-8'))
    if (file_sha256(run/'config.json')!=selection['config_sha256'] or
            len(history)!=config['epochs'] or any(r['train_count']!=2179 or r['valid_count']!=157 for r in history) or
            selection['best_epoch']!=max(history,key=lambda r:r['valid_dice'])['epoch']):
        raise ValueError('Incomplete or mismatched training/selection records.')
    threshold=selection['threshold']
    final=run/'evaluation'
    if final.exists():
        prior=json.loads((final/'metrics.json').read_text('utf-8'))
        if prior['checkpoint_sha256']!=selection['checkpoint_sha256'] or prior['threshold']!=threshold:
            raise ValueError('Evaluation belongs to another checkpoint or threshold.')
        for name in SETS:
            if file_sha256(final/(name+'.csv'))!=prior['datasets'][name]['per_image_sha256']:
                raise ValueError('Evaluation CSV was modified.')
        return prior
    with TemporaryDirectory(dir=run,prefix='eval-') as tmp:
        stage=Path(tmp)/'evaluation'
        stage.mkdir()
        summary=dict(model=model_name,checkpoint_sha256=selection['checkpoint_sha256'],threshold=threshold,
                     evaluation_size=256,aggregation='macro per image; strict-majority reference',datasets={})
        for label,(directory,count) in SETS.items():
            archive_path=ROOT/f'results/completion/evaluation-{label}/summary.json'
            archive=json.loads(archive_path.read_text('utf-8'))
            samples=discover_samples(directory,'test')
            if len(samples)!=count:raise ValueError(f'{label}: expected {count} images')
            verify_inputs(samples,directory,archive)
            mask_dir=stage/label/'masks';mask_dir.mkdir(parents=True)
            rows=[]
            for sample in samples:
                with Image.open(sample['image']) as photo:
                    x=photo.convert('RGB').resize((256,256),Image.Resampling.BILINEAR)
                truth,_=load_reference(sample,(256,256))
                probability=predict_trained(x,model_name,output)
                if probability.shape!=truth.shape or not np.isfinite(probability).all():
                    raise ValueError('Invalid probability map for '+sample['id'])
                prediction=probability>=threshold
                scores=segmentation_metrics(prediction,truth)
                scores['boundary_f1']=boundary_f1(prediction,truth)
                rows.append(dict(id=sample['id'],threshold=threshold,**scores))
                Image.fromarray(prediction.astype('uint8')*255).save(mask_dir/(sample['id']+'.png'))
            csv_path=stage/(label+'.csv')
            with csv_path.open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
            macro={k:float(np.mean([r[k] for r in rows])) for k in scores}
            summary['datasets'][label]=dict(count=len(rows),macro=macro,per_image_sha256=file_sha256(csv_path),
                    reference_manifest_sha256=file_sha256(archive_path))
            print(model_name,label,macro,flush=True)
        write_json(stage/'metrics.json',summary)
        stage.rename(final)
        return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',choices=['ege_unet','unet2015'])
    p.add_argument('--output',type=Path,default=DEFAULT_OUT);p.add_argument('--threads',type=int,default=4)
    a=p.parse_args();evaluate(a.model,a.output,a.threads)
