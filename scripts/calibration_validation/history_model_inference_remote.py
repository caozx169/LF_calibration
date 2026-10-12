"""E30 isolated V6 native inference, with sequential intensity branches.

Original integer dtype-max normalization/float units are the primary branch.
The optional p99.9 branch uses one common factor for all nine views. Both share
one model/GPU process. Byte-shuffled input storage is decoded exactly first.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def existing_status(target, entry, intensity):
    if not target.exists():
        return None
    try:
        with np.load(target, allow_pickle=False) as a:
            assert a['D_model'].shape == (len(a['xy']),)
            assert a['xy'].shape[1] == 2
            if 'intensity_branch' in a:
                assert str(a['intensity_branch']) == intensity
            elif not entry.get('anchor') or intensity != 'loader_saved':
                raise ValueError('Existing output lacks preprocessing identity')
        return dict(dataset=entry['dataset'], key=entry['key'], status='existing', intensity_branch=intensity)
    except Exception as e:
        return dict(dataset=entry['dataset'], key=entry['key'], status='existing_invalid',
                    intensity_branch=intensity, error=repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--gpu', type=int, default=4)
    ap.add_argument('--pilot', action='store_true')
    ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--max-samples', type=int)
    ap.add_argument('--intensity', choices=['loader_saved', 'stack_p999'], default='loader_saved')
    ap.add_argument('--wait-ready', action='store_true')
    ap.add_argument('--secondary-out', type=Path,
                    help='Also infer stack_p999 for float stacks with saved maximum >1.5, sequentially on the same GPU')
    args = ap.parse_args()
    exp = Path('/home/disk1/LFdisp/exps/V6Pretrain/version_4')
    sys.path.insert(0, str(exp/'backup/src'))
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from dataset.real_meta_dataset import _image_to_tensor
    from scipy.ndimage import map_coordinates
    torch.set_num_threads(4)
    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_per_process_memory_fraction(.60, args.gpu)
    cfg = OmegaConf.load(exp/'hparams.yaml')
    model = instantiate(cfg.model)
    ckpt = torch.load(exp/'checkpoints/last.ckpt', map_location='cpu', weights_only=False)
    state = {k.replace('model.', ''): v for k, v in ckpt['state_dict'].items() if k.startswith('model.')}
    status = model.load_state_dict(state, strict=False)
    model.eval().to(device)
    metadata = dict(checkpoint=str(exp/'checkpoints/last.ckpt'), code=str(exp/'backup/src'),
                    checkpoint_size=(exp/'checkpoints/last.ckpt').stat().st_size,
                    checkpoint_mtime_ns=(exp/'checkpoints/last.ckpt').stat().st_mtime_ns,
                    model_config=OmegaConf.to_container(cfg.model, resolve=True),
                    missing_keys=list(status.missing_keys), unexpected_keys=list(status.unexpected_keys),
                    torch_version=torch.__version__, numpy_version=np.__version__,
                    gpu=str(torch.cuda.get_device_name(args.gpu)), gpu_index=args.gpu,
                    float32_matmul_precision=torch.get_float32_matmul_precision(),
                    matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32, process_memory_fraction=.60,
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    preprocessing='Original RealMetaDataset _image_to_tensor, RGB repeat; no resize/source crop; right/bottom reflect pad to multiple32, followed by only output unpadding')
    policies = {
        'loader_saved': 'Integer dtype-max division, float units preserved, nonfinite pixels zeroed by original loader',
        'stack_p999': 'One all-nine-view stack p99.9 divisor, clip to [0,1], then original float loader; no per-view independent scaling',
    }
    destinations = {args.intensity: args.out}
    if args.secondary_out:
        assert args.intensity == 'loader_saved'
        destinations['stack_p999'] = args.secondary_out
    for intensity, directory in destinations.items():
        directory.mkdir(parents=True, exist_ok=True)
        (directory/'runtime.json').write_text(json.dumps(dict(metadata, intensity_branch=intensity,
            intensity_policy=policies[intensity]), ensure_ascii=False, indent=2))
    (args.out/'worker.pid').write_text(str(os.getpid()))
    del ckpt, state
    manifest = json.loads((args.root/'manifest.json').read_text())
    entries = manifest['entries']
    if args.datasets:
        entries = [e for e in entries if e['dataset'] in args.datasets]
    if args.pilot:
        entries = entries[:1]
    if args.max_samples:
        entries = entries[:args.max_samples]
    records = {intensity: [] for intensity in destinations}
    for entry in entries:
        if args.wait_ready:
            marker = args.root/'_ready'/(entry['dataset']+'.json')
            waited = time.time()
            while not marker.exists():
                if time.time()-waited > 7200:
                    raise TimeoutError(f'Dataset upload readiness timed out: {entry["dataset"]}')
                time.sleep(2)
        branches = [args.intensity]
        if args.secondary_out and entry['dtype'].startswith('float') and entry['intensity_min_max'][1] > 1.5:
            branches.append('stack_p999')
        views = xy = None
        storage_codec = None
        for intensity in branches:
            directory = destinations[intensity]
            target = directory/entry['dataset']/(entry['sample_id']+'.npz')
            target.parent.mkdir(parents=True, exist_ok=True)
            done = existing_status(target, entry, intensity)
            if done is not None:
                records[intensity].append(done)
                continue
            start = time.time()
            tensor = padded_pred = pred = None
            try:
                torch.cuda.reset_peak_memory_stats(args.gpu)
                gpu_free, _ = torch.cuda.mem_get_info(args.gpu)
                if views is None:
                    with np.load(args.root/entry['input_npz'], allow_pickle=False) as a:
                        if 'views' in a:
                            views = a['views']
                            storage_codec = 'npz_original'
                        else:
                            views = np.moveaxis(a['views_byteshuffled'], 0, -1).copy().view(
                                np.dtype(str(a['dtype']))).reshape(tuple(a['shape']))
                            storage_codec = 'numpy_byteshuffle_zlib_v1'
                        xy = a['xy']
                scale = 1.0
                if intensity == 'stack_p999':
                    finite = np.isfinite(views)
                    scale = float(np.percentile(views[finite], 99.9))
                    if not scale > 0:
                        raise ValueError('Nonpositive stack p99.9')
                    prepared = np.clip(views.astype(np.float32)/scale, 0, 1)
                    tensor = _image_to_tensor(prepared, entry['input_npz'])
                    del prepared, finite
                else:
                    tensor = _image_to_tensor(views, entry['input_npz'])
                tensor_sha = hashlib.sha256(tensor.contiguous().numpy().view(np.uint8)).hexdigest() if entry.get('anchor') else None
                tensor = tensor.repeat(1, 3, 1, 1).unsqueeze(0).to(device)
                h, w = views.shape[-2:]
                ph, pw = (-h)%32, (-w)%32
                if ph or pw:
                    tensor = torch.nn.functional.pad(tensor.reshape(9, 3, h, w),
                        (0, pw, 0, ph), mode='reflect').reshape(1, 9, 3, h+ph, w+pw)
                with torch.no_grad():
                    padded_pred = model(tensor)['disp'].squeeze().float().cpu().numpy()
                if padded_pred.shape != (h+ph, w+pw):
                    raise ValueError(f'Output/padded-input shape mismatch: {padded_pred.shape}')
                pred = padded_pred[:h, :w]
                valid = np.isfinite(xy).all(1)
                corner = np.full(len(xy), np.nan)
                corner[valid] = -map_coordinates(pred.astype(np.float64),
                    [xy[valid, 1]-1, xy[valid, 0]-1], order=1, mode='constant', cval=np.nan, prefilter=False)
                arrays = dict(D_model=corner, xy=xy,
                    pred_quantiles=np.nanpercentile(pred, [0, 1, 50, 99, 100]),
                    input_shape=np.array(views.shape), right_bottom_reflect_padding=np.array([pw, ph]),
                    intensity_branch=np.array(intensity), normalization_scale=np.array(scale),
                    storage_codec=np.array(storage_codec),
                    pred_finite_fraction=np.array(np.isfinite(pred).mean()))
                if entry.get('anchor'):
                    arrays.update(pred_disp=pred, loader_tensor_sha256=np.array(tensor_sha))
                temporary = target.with_name(target.stem+'.writing.npz')
                np.savez_compressed(temporary, **arrays)
                temporary.replace(target)
                record = dict(dataset=entry['dataset'], key=entry['key'], status='complete',
                    seconds=time.time()-start, shape=list(pred.shape), n=int(np.isfinite(corner).sum()),
                    intensity_branch=intensity, pred_finite_fraction=float(np.isfinite(pred).mean()),
                    normalization_scale=scale, right_bottom_reflect_padding=[pw, ph],
                    peak_memory_GB=torch.cuda.max_memory_allocated(args.gpu)/1e9,
                    peak_reserved_GB=torch.cuda.max_memory_reserved(args.gpu)/1e9,
                    gpu_free_before_GB=gpu_free/1e9)
            except Exception as e:
                record = dict(dataset=entry['dataset'], key=entry['key'], status='failed',
                              intensity_branch=intensity, error=repr(e), seconds=time.time()-start)
            finally:
                del tensor, padded_pred, pred
                gc.collect()
                torch.cuda.empty_cache()
            records[intensity].append(record)
            (directory/'progress.json').write_text(json.dumps(records[intensity], ensure_ascii=False, indent=2))
            print(json.dumps(record, ensure_ascii=False), flush=True)
        del views, xy
    for intensity, directory in destinations.items():
        (directory/'completion.json').write_text(json.dumps(records[intensity], ensure_ascii=False, indent=2))
    (args.out/'worker_completed.json').write_text(json.dumps(
        dict(pid=os.getpid(), branches={k: len(v) for k, v in records.items()}), indent=2))


if __name__ == '__main__':
    main()
