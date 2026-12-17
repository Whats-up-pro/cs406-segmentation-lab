"""Train a from-scratch architecture on the Compact U-Net train/validation protocol."""
import argparse
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from backend.compact_model import binary_loss
from backend.comparison_models import build_model
from scripts.train_compact import CachedPairs, hard_dice, prepare_training_cache, select_threshold, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / 'results/completion/compact-cache'
DEFAULT_OUT = ROOT / 'results/architecture-comparison'


def save_torch(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def model_loss(model, name, x, target):
    if name == 'ege_unet':
        logits, masks = model(x, auxiliary=True)
        loss = binary_loss(logits.float(), target)
        for weight, mask in zip((.1, .2, .3, .4, .5), masks):
            loss = loss + weight * binary_loss(mask.float(), target)
        return loss, logits
    logits = model(x)
    return binary_loss(logits.float(), target), logits


def train(args):
    if args.microbatch < 1 or args.microbatch > 16 or args.epochs < 1:
        raise ValueError('Microbatch must be 1..16 and epochs must be positive.')
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(406)
    np.random.seed(406)
    random.seed(406)
    torch.backends.cudnn.benchmark = False
    cache = args.cache
    manifest = prepare_training_cache(ROOT/'data', cache, 128)
    if manifest['image_size'] != 128 or manifest.get('test_accessed') is not False or manifest['counts'] != {'train':2179,'valid':157}:
        raise ValueError('Expected the 128-pixel training cache for the declared study splits.')
    run = args.output / args.model
    run.mkdir(parents=True, exist_ok=True)
    config = dict(model=args.model, epochs=args.epochs, effective_batch=16, microbatch=args.microbatch,
                  seed=406, initial_weights='random', optimizer='AdamW', lr=.001, weight_decay=.0001,
                  clip_norm=1.0, train_count=2179, valid_count=157, fingerprint=manifest['fingerprint'],
                  augmentation='Compact flips/rotations/brightness/contrast', input_hw=128, eval_hw=256,
                  precision='AMP FP16' if device.type=='cuda' else 'FP32', device=str(device),
                  device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
                  torch_version=str(torch.__version__), selection='earliest maximum validation Dice @0.5, 128px',
                  loss='BCE + soft Dice', auxiliary_weights=[.1,.2,.3,.4,.5] if args.model=='ege_unet' else [],
                  source_sha256={n:sha256(ROOT/n) for n in ['backend/comparison_models.py','scripts/train_architecture.py','scripts/train_compact.py','backend/compact_model.py']})
    trainer_key = 'scripts/train_architecture.py'
    continuation = None
    if (run/'config.json').exists():
        original = json.loads((run/'config.json').read_text('utf-8'))
        starting_hash = original['source_sha256'][trainer_key]
        current_hash = config['source_sha256'][trainer_key]
        if starting_hash != current_hash:
            snapshot = args.output / 'training-source' / (starting_hash + '.py')
            if not snapshot.is_file() or sha256(snapshot) != starting_hash:
                raise ValueError('The original trainer is required to verify this run.')
            config['source_sha256'][trainer_key] = starting_hash
            continuation = dict(original_trainer=starting_hash, resumed_trainer=current_hash,
                                precision_policy='Retry a nonfinite AMP microbatch with FP32.')
        if original != config:
            raise ValueError('A different protocol exists here; use another output directory.')
        if (run/'frozen-selection.json').exists():
            frozen=json.loads((run/'frozen-selection.json').read_text('utf-8'))
            if sha256(run/'best.pth') != frozen['checkpoint_sha256']: raise ValueError('Frozen checkpoint was modified.')
            print('Already frozen:', run, flush=True)
            return
    else:
        write_json(run/'config.json', config)
    model = build_model(args.model).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, fused=device.type=='cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=device.type=='cuda',init_scale=128.)
    self_train, valid = CachedPairs(cache,'train',True,406), CachedPairs(cache,'valid')
    if (len(self_train),len(valid)) != (2179,157): raise ValueError('Unexpected cache tensor lengths')
    history, best_score, best_epoch = [], -1., 0
    if (run/'last.pth').is_file():
        ck=torch.load(run/'last.pth',map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler'])
        history,best_score,best_epoch=ck['history'],ck['best_score'],ck['best_epoch']
        del ck
    if continuation and not (run/'continuation.json').exists():
        write_json(run/'continuation.json', dict(**continuation, completed_epochs=len(history),
                   resume_checkpoint_sha256=sha256(run/'last.pth')))
    for epoch in range(len(history)+1,args.epochs+1):
        started=time.perf_counter()
        self_train.epoch=epoch
        loader=DataLoader(self_train,batch_size=16,shuffle=True,generator=torch.Generator().manual_seed(406+epoch))
        model.train()
        n_seen=0; total_loss=0.; total_dice=0.
        fp32_retries = []
        for step,(inputs,targets) in enumerate(loader,1):
            optimizer.zero_grad(set_to_none=True)
            for x,y in zip(inputs.split(args.microbatch),targets.split(args.microbatch)):
                x=x.to(device=device,memory_format=torch.channels_last); y=y.to(device)
                with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    loss,logits=model_loss(model,args.model,x,y)
                if device.type == 'cuda' and not torch.isfinite(loss):
                    del loss, logits
                    loss, logits = model_loss(model, args.model, x, y)
                    fp32_retries.append(dict(step=step, first_image_in_epoch=n_seen + 1))
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
                scaler.scale(loss*(len(x)/len(inputs))).backward()
                total_loss+=float(loss.detach())*len(x)
                total_dice+=float(hard_dice(logits.detach().float().sigmoid(),y).sum())
                n_seen+=len(x)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(optimizer);scaler.update()
            if step==1 or step%16==0:
                write_json(run/'progress.json',dict(epoch=epoch,step=step,steps=len(loader),train_seen=n_seen,seconds=time.perf_counter()-started))
        model.eval();val_score=0.
        with torch.inference_mode():
            for x,y in DataLoader(valid,batch_size=args.microbatch):
                logits=model(x.to(device=device,memory_format=torch.channels_last))
                val_score+=float(hard_dice(logits.float().sigmoid(),y.to(device)).sum())
        val_score/=len(valid)
        history.append(dict(epoch=epoch,train_loss=total_loss/n_seen,train_dice=total_dice/n_seen,
                            valid_dice=val_score,train_count=n_seen,valid_count=len(valid),
                            fp32_retries=fp32_retries,seconds=time.perf_counter()-started))
        if val_score>best_score:
            best_score,best_epoch=val_score,epoch
            save_torch(run/f'best-{epoch}.pth',dict(model=args.model,state_dict=model.state_dict(),epoch=epoch))
        save_torch(run/'last.pth',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                                       history=history,best_score=best_score,best_epoch=best_epoch))
        for obsolete in run.glob('best-*.pth'):
            if obsolete.name!=f'best-{best_epoch}.pth': obsolete.unlink()
        write_json(run/'history.json',history)
        print(args.model,history[-1],flush=True)
    best=run/f'best-{best_epoch}.pth'
    model.load_state_dict(torch.load(best,map_location='cpu',weights_only=True)['state_dict'])
    selection, grid=select_threshold(model,cache,args.microbatch,device)
    # Keep the epoch-named best until freeze succeeds so a retry remains valid.
    import shutil
    shutil.copyfile(best,run/'best.pth')
    write_json(run/'frozen-selection.json',dict(**selection,best_epoch=best_epoch,threshold_search=grid,
        checkpoint_sha256=sha256(run/'best.pth'),config_sha256=sha256(run/'config.json'),training_test_access=False))
    print('Frozen',args.model,selection,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=['ege_unet','unet2015'])
    p.add_argument('--cache',type=Path,default=DEFAULT_CACHE);p.add_argument('--output',type=Path,default=DEFAULT_OUT)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu',choices=['cuda','cpu'])
    p.add_argument('--microbatch',type=int,default=4);p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--threads',type=int,default=4);train(p.parse_args())
