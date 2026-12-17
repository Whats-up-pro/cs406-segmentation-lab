"""Measure batch-one model cost on a common 224px field and each deployed field."""
import argparse
import json
import math
from pathlib import Path
import platform
import statistics
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from backend.compact_model import CompactUNet
from backend.comparison_models import EGEUNet, OriginalUNet
from backend.transunet import TransUNet


MODELS = {'compact_unet': (CompactUNet,128), 'ege_unet':(EGEUNet,128),
          'unet2015':(OriginalUNet,128), 'transunet':(TransUNet,224)}


def device_name(device):
    if device == 'cuda':
        return torch.cuda.get_device_name()
    if platform.system() == 'Windows':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    return platform.processor() or platform.machine()


def profile(output, latency=False, threads=4, device='cpu', warmup=5, repeats=20):
    if threads < 1 or repeats < 2 or warmup < 1:
        raise ValueError('Invalid timing configuration.')
    torch.set_num_threads(threads)
    torch.manual_seed(406)
    rows=[]
    raw_valid_tiles=[]
    for name,(factory,native) in MODELS.items():
        model=factory().to(device).eval()
        count=sum(p.numel() for p in model.parameters())
        for size in sorted({native,224}):
            x=torch.rand(1,3,size,size,device=device)
            with torch.inference_mode(), FlopCounterMode(display=False) as counter:
                y=model(x)
            if y.shape != (1,1,size,size):raise ValueError(f'Output grid mismatch: {name} {size}')
            totals={str(op):int(v) for op,v in counter.get_flop_counts()['Global'].items() if v}
            allowed={'aten.convolution','aten._convolution','aten.mm','aten.bmm','aten.addmm','aten.baddbmm'}
            unexpected=set(totals)-allowed
            if unexpected:raise ValueError(f'Unexpected arithmetic operator for MAC counts: {unexpected}')
            flops=sum(totals.values())
            if flops<=0 or flops%2:raise ValueError('Invalid convolution/matrix-product count.')
            if name=='transunet' and not totals.get('aten.bmm'):
                raise ValueError('Missing attention matrix products')
            row=dict(model=name,field_hw=size,network_input_hw=OriginalUNet.tile_size(size) if name=='unet2015' else size,
                     output_hw=size,parameters=count,macs=flops//2,flops=flops,gmac=flops/2e9,gflops=flops/1e9,
                     native_field=(size==native),operators=totals)
            if latency:
                def sync():
                    if device=='cuda':torch.cuda.synchronize()
                with torch.inference_mode():
                    for _ in range(warmup):model(x)
                    sync()
                    elapsed=[]
                    for _ in range(repeats):
                        start=time.perf_counter();model(x);sync()
                        elapsed.append((time.perf_counter()-start)*1000)
                row.update(median_ms=statistics.median(elapsed),min_ms=min(elapsed),
                           p95_ms=sorted(elapsed)[math.ceil(.95*len(elapsed))-1],samples_ms=elapsed)
            print(name,size,count,row['gmac'],row['gflops'],flush=True)
            rows.append(row)
        if name == 'unet2015':
            for tile in (224, 572):
                x = torch.rand(1, 3, tile, tile, device=device)
                with torch.inference_mode(), FlopCounterMode(display=False) as counter:
                    prediction = model.forward_tile(x)
                operations = counter.get_total_flops()
                raw_valid_tiles.append(dict(input_hw=tile, output_hw=prediction.shape[-1],
                                            gmac=operations/2e9, gflops=operations/1e9))
        del model
    output.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(protocol='per RGB image, batch=1, FP32, forward logits; multiply+accumulate=2 FLOPs. '
                 'Counts convolution, transposed convolution, linear and attention matrix products. '
                 'Excludes elementwise operations (including Hadamard gates), bias, resize, activation, '
                 'normalization, pooling, transfers, and decoding of images. For UNet2015 the mirror context '
                 'is part of the profiled forward computation. Auxiliary loss-only upsampling is excluded.',
                 torch=str(torch.__version__),device=device,device_details=device_name(device),
                 threads=threads,warmup=warmup if latency else 0,repeats=repeats if latency else 0,
                 rows=rows, raw_valid_tiles=raw_valid_tiles)
    tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2),encoding='utf-8');tmp.replace(output)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('results/architecture-comparison/profile.json'))
    p.add_argument('--latency',action='store_true');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args(); profile(a.output,a.latency,a.threads,a.device)
