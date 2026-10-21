"""Distance-grouped V5 adaptation experiments on the 1019 cross9 caches.

The laser supervises only the mean disparity inside the measured target disk.
All five repeats of a distance stay in one fold. Final all-data training is a
separate operation, never reported as held-out accuracy.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import math
import sys
import time
import shutil
import numpy as np


def fit(z, d):
    return np.linalg.lstsq(np.c_[1 / np.asarray(z), np.ones(len(z))], d, rcond=None)[0]


def metrics(errors):
    e = np.asarray(errors)
    return dict(rmse_m=float(np.sqrt(np.mean(e**2))), mae_m=float(np.mean(abs(e))),
                max_abs_m=float(max(abs(e))), within_02_fraction=float(np.mean(abs(e) <= .2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--inputs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--module', choices=['head', 'update', 'decoder', 'full'], default='update')
    ap.add_argument('--steps', type=int, default=480)
    ap.add_argument('--eval-steps', type=int, nargs='+', default=[80, 240, 480])
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--all-data', action='store_true')
    ap.add_argument('--sequence', action='store_true')
    ap.add_argument('--augment', action='store_true')
    ap.add_argument('--spatial-augment', action='store_true')
    ap.add_argument('--refocus-augment', type=float, default=0., help='Uniform synthetic disparity shift in sensor-step pixels')
    ap.add_argument('--target', choices=['laser_linear', 'circle_disparity'], default='laser_linear')
    ap.add_argument('--circle-labels', type=Path)
    ap.add_argument('--held-points', type=int, nargs='+')
    ap.add_argument('--split', choices=['threefold', 'lodo'], default='threefold')
    ap.add_argument('--accumulate', type=int, default=1)
    ap.add_argument('--roi', type=float, default=.6)
    ap.add_argument('--anchor', type=float, default=0.)
    ap.add_argument('--seed', type=int, default=20261019)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, args.out/'training_source.py')
    import torch
    import torch.nn.functional as F
    from omegaconf import OmegaConf
    from hydra.utils import instantiate
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    asset = args.repo / 'assets/models/lfdisp_v5_20260526_2'
    runtime = args.repo / 'assets/models/lfdisp_v6_pretrain_version_4/runtime_src'
    sys.path.insert(0, str(runtime))
    cfg = OmegaConf.load(asset / 'hparams.yaml')
    cfg.model.vit_ckpt = str(asset / 'da_ckpts')
    model = instantiate(cfg.model)
    base = torch.load(asset / 'last.ckpt', map_location='cpu', weights_only=False)
    initial = {k.removeprefix('model.'): v.clone() for k, v in base['state_dict'].items() if k.startswith('model.')}
    model.load_state_dict(initial, strict=True)
    del base
    model = model.eval().cuda()
    prefixes = {'head': ('update_block.disp_head.',), 'update': ('update_block.',),
                'decoder': ('update_block.', 'cnet.', 'feat_compress.', 'mask_enhanced.'),
                'full': ('encoder.', 'update_block.', 'cnet.', 'feat_compress.', 'mask_enhanced.')}[args.module]
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(prefixes))
    trainable = [p for p in model.parameters() if p.requires_grad]
    source = json.loads((args.inputs / 'results.json').read_text())
    rows = sorted([r for r in source['rows'] if r['stride'] == args.stride and r['mode'] == 'selected_step'],
                  key=lambda r: (r['point'], r['repeat']))
    assert len(rows) == 105 and {r['repeat'] for r in rows} == {1, 2, 3, 4, 5}
    points = sorted({r['point'] for r in rows}, key=lambda p: next(r['Z_m'] for r in rows if r['point'] == p))
    z = {p: next(r['Z_m'] for r in rows if r['point'] == p) for p in points}
    circle_labels = np.load(args.circle_labels) if args.target == 'circle_disparity' else None
    if circle_labels is not None:
        assert circle_labels.shape == (21, 5) and np.isfinite(circle_labels).all()
    stat_key = {0.6: 'inner60', 0.8: 'inner80'}[args.roi]
    baseline = {p: float(np.median([r['stats_sensor_step'][stat_key]['mean'] for r in rows if r['point'] == p])) for p in points}
    arrays, masks, row_by_key = {}, {}, {}
    yy, xx = np.indices((512, 512))
    for r in rows:
        key = (r['point'], r['repeat'])
        arrays[key] = np.load(args.inputs / f'inputs/stride{args.stride}/{key[0]:02d}_{key[1]:02d}.npy')
        assert arrays[key].shape == (9, 512, 512) and np.isfinite(arrays[key]).all()
        cx, cy, radius = r['circle_crop_xy_radius']
        masks[key] = torch.from_numpy((xx-cx)**2 + (yy-cy)**2 < (args.roi*radius)**2).cuda()
        row_by_key[key] = r
    result = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  source_checkpoint=str(asset / 'last.ckpt'), model_name=cfg.name,
                  trainable_parameters=sum(p.numel() for p in trainable),
                  precision='FP32, TF32 off', torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                  split=f'{args.split}; sort distances; complete distance groups held out; '
                        f'explicit held points={args.held_points}; all-data run has no held-out evaluation',
                  supervision='ROI mean only; laser_linear target (A_train/Z+C_train) fitted on training groups only, '
                              'or independently measured per-frame circle disparity; sensor-step units',
                  runs=[])
    (args.out / 'settings.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('LOADED', cfg.name, args.module, result['trainable_parameters'], 'stride', args.stride, flush=True)

    def tensor(key, augment=False):
        x = torch.from_numpy(arrays[key])[None, :, None].repeat(1, 1, 3, 1, 1).cuda()
        if augment:
            # Same photometric transform in all views; no geometry or disparity-unit change.
            gain = float(rng.uniform(.94, 1.06))
            offset = float(rng.uniform(-.008, .008))
            x = (x * gain + offset).clamp(0, 1)
        return x

    def training_sample(key):
        x = tensor(key, args.augment)
        scale, mask = 1., masks[key]
        if args.spatial_augment:
            scale = float(rng.uniform(.88, 1.12))
            tx, ty = rng.uniform(-16, 16, 2)
            theta = torch.tensor([[[1/scale, 0, -2*tx/(512*scale)],
                                   [0, 1/scale, -2*ty/(512*scale)]]], dtype=x.dtype, device=x.device)
            grid = F.affine_grid(theta, (1, 27, 512, 512), align_corners=False)
            x = F.grid_sample(x.view(1, 27, 512, 512), grid, mode='bilinear',
                              padding_mode='reflection', align_corners=False).view(1, 9, 3, 512, 512)
            cx, cy, rad = row_by_key[key]['circle_crop_xy_radius']
            cx = scale*(cx-255.5)+255.5+tx; cy = scale*(cy-255.5)+255.5+ty
            mask = torch.from_numpy((xx-cx)**2+(yy-cy)**2 < (args.roi*rad*scale)**2).cuda()
        delta = 0.
        if args.refocus_augment:
            delta = float(rng.uniform(-args.refocus_augment, args.refocus_augment))
            theta = torch.eye(2, 3, device=x.device)[None].repeat(9, 1, 1)
            offsets = model.viewspos.to(x.device)
            theta[:, 0, 2] = 2*delta*args.stride*scale*offsets[:, 1]/512
            theta[:, 1, 2] = 2*delta*args.stride*scale*offsets[:, 0]/512
            grid = F.affine_grid(theta, (9, 3, 512, 512), align_corners=False)
            x = F.grid_sample(x[0], grid, mode='bilinear', padding_mode='reflection', align_corners=False)[None]
        # Spatial resize scales the disparity in sub-aperture pixels by the same factor.
        return x, mask, scale, delta

    for fold in ([-1] if args.all_data else args.folds):
        model.load_state_dict(initial, strict=True)
        model.eval()
        torch.manual_seed(args.seed + max(fold, 0))
        rng = np.random.default_rng(args.seed + max(fold, 0))
        held = [] if fold == -1 else (args.held_points if args.held_points else
                                     ([points[fold]] if args.split=='lodo' else points[fold::3]))
        train = [p for p in points if p not in held]
        assert not set(train) & set(held)
        a, c = fit([z[p] for p in train], [baseline[p] for p in train])
        target_a = a
        if circle_labels is not None:
            target_a = fit([z[p] for p in train], [np.median(circle_labels[p-1]) for p in train])[0]
        key = (points[0], 1)
        with torch.no_grad():
            actual = float(model(tensor(key))['disp'][0, 0][masks[key]].mean()) / args.stride
        expected = row_by_key[key]['stats_sensor_step'][stat_key]['mean']
        # Cross-platform CUDA differences can exceed Windows bitwise equality.
        assert abs(actual - expected) < 2e-5, (actual, expected)
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
        order, losses, checkpoints = [], [], []
        seen = {f'{p:02d}_{rep:02d}': 0 for p in train for rep in range(1, 6)}
        start = time.perf_counter()
        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            lr_factor = .2 + .8 * .5 * (1 + math.cos(math.pi * (step-1) / args.steps))
            for pg in optimizer.param_groups:
                pg['lr'] = args.lr * lr_factor
            loss_value = 0.
            for _ in range(args.accumulate):
                if not order:
                    order = rng.permutation(train).tolist()
                p = order.pop()
                key = (p, int(rng.integers(1, 6)))
                seen[f'{key[0]:02d}_{key[1]:02d}'] += 1
                x, mask, spatial_scale, delta = training_sample(key)
                output = model(x)
                maps = (output['disp_preds'][-2:] + [output['disp']]) if args.sequence else [output['disp']]
                loss = 0.
                for i, disp in enumerate(maps):
                    mu = disp[0, 0][mask].mean() / (args.stride * spatial_scale) - delta
                    target = float(a/z[p]+c) if circle_labels is None else float(circle_labels[key[0]-1, key[1]-1])
                    err_m = (mu - target) * (z[p]**2 / target_a)
                    loss = loss + (.8 ** (len(maps)-1-i)) * F.smooth_l1_loss(err_m, torch.zeros_like(err_m), beta=.1)
                loss = loss / sum(.8**i for i in range(len(maps)))
                if args.anchor:
                    anchor = sum((param - initial[name].to(param.device)).square().mean()
                                 for name, param in model.named_parameters() if param.requires_grad)
                    loss = loss + args.anchor * anchor
                assert torch.isfinite(loss)
                (loss / args.accumulate).backward()
                loss_value += float(loss.detach()) / args.accumulate
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.))
            assert np.isfinite(grad_norm) and grad_norm > 0
            optimizer.step()
            losses.append(loss_value)
            if step == 1 or step % 40 == 0:
                print('TRAIN', fold, step, 'loss', round(float(np.mean(losses[-40:])), 5),
                      'sec', round(time.perf_counter()-start, 1), 'memGB', round(torch.cuda.max_memory_allocated()/1e9, 2), flush=True)
            if step in args.eval_steps or step == args.steps:
                predictions = []
                with torch.inference_mode():
                    for r in rows:
                        key = (r['point'], r['repeat'])
                        disp = model(tensor(key))['disp'][0, 0] / args.stride
                        assert torch.isfinite(disp).all()
                        values = disp[masks[key]]
                        predictions.append(dict(point=key[0], repeat=key[1], D=float(values.mean()),
                                                spatial_std=float(values.std())))
                        if fold == -1 and step == args.steps and key[1] == 1:
                            (args.out / 'maps').mkdir(exist_ok=True)
                            np.save(args.out / f'maps/{key[0]:02d}_01.npy', disp.cpu().numpy())
                after = {p: float(np.median([r['D'] for r in predictions if r['point'] == p])) for p in points}
                aa, cc = fit([z[p] for p in train], [after[p] for p in train])
                evaluation = [dict(point=p, Z_m=z[p], D_before=baseline[p], D_after=after[p],
                                   baseline_prediction_m=float(a/(baseline[p]-c)),
                                   fine_tuned_prediction_m=float(aa/(after[p]-cc)), heldout=p in held)
                              for p in points]
                record = dict(step=step, train_points=train, heldout_points=held,
                              baseline_coefficients=[float(a), float(c)], coefficients=[float(aa), float(cc)],
                              predictions=predictions, evaluation=evaluation,
                              train_metrics=metrics([r['fine_tuned_prediction_m']-r['Z_m'] for r in evaluation if not r['heldout']]))
                if held:
                    record['heldout_metrics'] = metrics([r['fine_tuned_prediction_m']-r['Z_m'] for r in evaluation if r['heldout']])
                checkpoints.append(record)
                changed = {name: value.detach().cpu().clone() for name, value in model.state_dict().items() if name.startswith(prefixes)}
                torch.save(dict(changed_state_dict=changed, source_checkpoint=str(asset/'last.ckpt'),
                                arguments=result['arguments'], fold=fold, step=step, coefficients=record['coefficients']),
                           args.out / f'fold{fold}_step{step}.pt')
                result['active_run'] = dict(fold=fold, losses=losses, checkpoints=checkpoints)
                (args.out/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
                print('EVAL', fold, step, record.get('heldout_metrics', record['train_metrics']), flush=True)
        result['runs'].append(dict(fold=fold, losses=losses, checkpoints=checkpoints, seconds=time.perf_counter()-start,
                                   training_frame_visits=seen))
        result.pop('active_run', None)
        (args.out/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        if fold == -1:
            assert len(seen) == 105 and min(seen.values()) > 0, 'All-data candidate must actually visit every frame'
            # Runtime-compatible complete checkpoint; separate filename, original never changed.
            torch.save(dict(state_dict={'model.'+k: v.detach().cpu() for k, v in model.state_dict().items()},
                            adaptation=result['arguments'], calibration=checkpoints[-1]['coefficients']), args.out/'last.ckpt')
            OmegaConf.save(cfg, args.out/'hparams.yaml')
    print('COMPLETE', str(args.out), flush=True)


if __name__ == '__main__':
    main()
