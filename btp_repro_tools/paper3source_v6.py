import csv, fcntl, hashlib, json, math, os, statistics, subprocess, sys
from pathlib import Path
from data.anomaly_datasets import PointCloudDataset as D

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'results/paper_claimed_cvpr2026_v6/three_source_10seed'
MODEL = ROOT/'pretrained/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt'
EVALUATOR = ROOT/'btp_repro_tools/test_cvpr2026_original.py'
DATA = {
    'Real3D': ROOT/'data/Real3D-AD-2048-clean-npz',
    'AnomalyShapeNet': ROOT/'data/AnomalyShapeNet-2048-clean-npz'
}
SOURCES = {
    'Real3D': ('car', 'chicken', 'gemstone'),
    'AnomalyShapeNet': ('jar0', 'cup0', 'bowl5')
}
M = ('obj_AUROC','obj_AP','obj_F1max',
     'point_AUROC','point_AP','point_AUPRO',
     'full_point_AUROC','full_point_AP','full_point_AUPRO')

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()

def snapshot():
    files = [ROOT/p for p in (
        'train.py', 'test.py', 'loss.py',
        'data/anomaly_datasets.py',
        'btp_repro_tools/paper3source_v6.py',
        'btp_repro_tools/preflight_cvpr.py',
        'btp_repro_tools/test_cvpr2026_original.py'
    )]
    files += sorted((ROOT/'models').rglob('*.py'))
    files += sorted((ROOT/'utils').rglob('*.py'))
    files.append(MODEL)

    for name, root in DATA.items():
        seen = {}
        for cls in D.PRESETS[name]:
            d = D(root_dir=str(root), split='test',
                  classes=[cls], dataset_name=name)
            assert len(d) > 1, f'Missing class: {name}/{cls}'

            for p in d.samples:
                h = sha(p)
                assert h not in seen or seen[h] == cls, (
                    f'Cross-category duplicate: {p}'
                )
                seen[h] = cls
                files.append(Path(p).resolve())

    return {
        'settings': (
            'epochs=100;batch=2;points=2048;n_ctx=4;'
            'alpha=0.5;seeds=111-120;train_split=test;'
            'heldout_only=yes;fullres=yes'
        ),
        'hashes': {
            str(p.relative_to(ROOT)): sha(p) for p in files
        }
    }

def verify_csv(p, name, source, ckpt):
    with p.open(newline='') as f:
        rows = list(csv.DictReader(f))

    classes = set(D.PRESETS[name])
    assert len(rows) == len(classes)
    assert {r['class'] for r in rows} == classes

    for r in rows:
        assert r['train_class'] == source
        assert Path(r['checkpoint']).resolve() == ckpt.resolve()
        values = [float(r[k]) for k in M]

        if r['class'] == source:
            assert all(math.isnan(x) for x in values)
        else:
            assert all(math.isfinite(x) for x in values)

    return rows

def execute(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')

    with log.open('w') as f:
        rc = subprocess.run(
            args, cwd=ROOT, env=env,
            stdout=f, stderr=subprocess.STDOUT
        ).returncode

    if rc:
        raise RuntimeError(f'Exit code {rc}; inspect {log}')


REUSE_ROOTS = [
    ROOT/'results/paper_claimed_cvpr2026_v3/pilot/train',
    ROOT/'results/paper_claimed_cvpr2026_v5/released_script_seed111/train',
    ROOT/'results/paper_claimed_cvpr2026_v4/full/train',
    ROOT/'results/exhaustive_v4_archive_20261115_235230/train',
]

def find_reusable(name, source, i):
    seed = 111 + i
    run = f'run_{i:02d}_seed{seed}'

    for root in REUSE_ROOTS:
        folder = root/name/source/run
        ckpt = folder/'best.pth'
        config = folder/'config.json'
        summary = folder/'run_summary.json'

        if not all(x.is_file() for x in (ckpt, config, summary)):
            continue
        if ckpt.stat().st_size == 0:
            continue

        c = json.loads(config.read_text())
        r = json.loads(summary.read_text())

        expected = {
            'train_class': source,
            'train_split': 'test',
            'seed': seed,
            'epochs': 100,
            'num_points': 2048,
            'batch_size': 2,
            'n_ctx': 4,
            't_n_ctx': 4,
            'return_layers': [2, 5, 8, 11],
            'geo_loss': 'contrastive',
            'global_alpha': 0.5,
            'global_loss_weight': 0.5,
            'geo_loss_weight': 0.1,
            'learning_rate': 0.001,
            'min_lr': 1e-6,
            'weight_decay': 0.0001,
        }

        if any(c.get(k) != v for k, v in expected.items()):
            continue
        if r.get('class') != source or r.get('seed') != seed:
            continue

        if 'model_path' not in c or 'data_root' not in c:
            continue

        def absolute(path):
            path = Path(path)
            return (path if path.is_absolute()
                    else ROOT/path).resolve()

        if absolute(c['model_path']) != MODEL.resolve():
            continue
        if absolute(c['data_root']) != DATA[name].resolve():
            continue

        return folder

    return None

def reuse_checkpoint(name, source, i, destination):
    origin = find_reusable(name, source, i)
    if origin is None:
        return False

    assert not destination.exists()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(origin.resolve(), target_is_directory=True)

    record = {
        'dataset': name,
        'source': source,
        'seed': 111 + i,
        'origin': str(origin.resolve()),
        'checkpoint_sha256': sha(origin/'best.pth')
    }
    manifest = BASE/'metadata/checkpoint_reuse.jsonl'
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open('a') as f:
        f.write(json.dumps(record, sort_keys=True) + '\n')

    print('REUSED:', origin, flush=True)
    return True


def archive_incomplete(path):
    """Preserve interrupted V6 output without deleting it."""
    assert path.is_dir() and not path.is_symlink()

    for i in range(1, 1000):
        dst = path.with_name(path.name + f'.incomplete_{i:03d}')
        if not dst.exists() and not dst.is_symlink():
            path.rename(dst)
            print('ARCHIVED INCOMPLETE:', dst, flush=True)
            return dst

    raise RuntimeError(f'No safe archive name for {path}')

def run_one(name, source, i, fingerprint):
    seed = 111 + i
    run = f'run_{i:02d}_seed{seed}'
    t = BASE/'train'/name/source/run
    e = BASE/'eval'/name/source/run
    log = BASE/'logs'/name/source
    ckpt = t/'best.pth'

    print(f'{name} | {source} | seed {seed}', flush=True)

    if t.is_symlink() and not t.exists():
        raise RuntimeError(f'Broken checkpoint link: {t}')

    if t.exists() and not t.is_symlink():
        required = (
            t/'best.pth',
            t/'config.json',
            t/'run_summary.json'
        )
        if not all(x.is_file() for x in required):
            archive_incomplete(t)

    if not t.exists():
        reuse_checkpoint(name, source, i, t)

    if not t.exists():
        execute([
            sys.executable, '-u', 'train.py',
            '--dataset_name', name,
            '--data_root', str(DATA[name]),
            '--model_path', str(MODEL),
            '--output_root', str(BASE/'train'),
            '--train_class', source,
            '--train_split', 'test',
            '--run_idx', str(i), '--seed', str(seed),
            '--epochs', '100', '--num_points', '2048',
            '--batch_size', '2', '--n_ctx', '4',
            '--global_alpha', '0.5'
        ], log/(run+'_train.log'))

    assert ckpt.is_file() and ckpt.stat().st_size > 0, (
        f'Incomplete checkpoint: {t}'
    )
    assert (t/'run_summary.json').is_file()

    c = json.loads((t/'config.json').read_text())
    s = json.loads((t/'run_summary.json').read_text())

    assert c['train_class'] == source
    assert c['train_split'] == 'test'
    assert c['seed'] == seed and c['epochs'] == 100
    assert c['n_ctx'] == 4
    assert s['class'] == source and s['seed'] == seed

    marker = e/'.complete.json'

    if e.is_symlink():
        raise RuntimeError(f'Unexpected evaluation symlink: {e}')

    if e.exists() and not (e/'.complete.json').is_file():
        archive_incomplete(e)

    if not e.exists():
        e.mkdir(parents=True)
        held = [c for c in D.PRESETS[name] if c != source]

        execute([
            sys.executable, '-u', str(EVALUATOR),
            '--dataset_name', name,
            '--data_root', str(DATA[name]),
            '--model_path', str(MODEL),
            '--ckpt_root', str(ckpt),
            '--train_class', source,
            '--classes', *held,
            '--output_dir', str(e),
            '--num_points', '2048', '--n_ctx', '4',
            '--global_alpha', '0.5',
            '--fullres_eval'
        ], log/(run+'_eval.log'))

        verify_csv(e/'test_per_class.csv', name, source, ckpt)
        marker.write_text(json.dumps({
            'protocol': fingerprint,
            'ckpt': sha(ckpt)
        }) + '\n')

    else:
        assert marker.is_file(), f'Incomplete evaluation: {e}'
        assert json.loads(marker.read_text()) == {
            'protocol': fingerprint,
            'ckpt': sha(ckpt)
        }
        verify_csv(e/'test_per_class.csv', name, source, ckpt)

    print('RUN: PASS', flush=True)

def report(name):
    sources = []
    seeds = []

    for i in range(10):
        seed = 111 + i
        group = []

        for source in SOURCES[name]:
            run = f'run_{i:02d}_seed{seed}'
            e = BASE/'eval'/name/source/run
            assert (e/'.complete.json').is_file(), (
                f'Missing evaluation: {e}'
            )

            ckpt = BASE/'train'/name/source/run/'best.pth'
            rows = verify_csv(
                e/'test_per_class.csv', name, source, ckpt
            )

            r = {'dataset': name, 'source': source, 'seed': seed}
            r.update({
                m: 100 * statistics.mean(
                    float(x[m]) for x in rows
                    if x['class'] != source
                ) for m in M
            })
            sources.append(r)
            group.append(r)

        r = {'dataset': name, 'seed': seed}
        r.update({
            m: statistics.mean(x[m] for x in group)
            for m in M
        })
        seeds.append(r)

    out = BASE/'reports'
    out.mkdir(exist_ok=True)

    for filename, items, columns in [
        (f'{name}_source_seed.csv', sources,
         ['dataset', 'source', 'seed', *M]),
        (f'{name}_seed_macro.csv', seeds,
         ['dataset', 'seed', *M])
    ]:
        with (out/filename).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            w.writerows(items)

    with (out/f'{name}_summary.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'metric', 'mean_pct', 'std_pct'])

        for m in M:
            vals = [r[m] for r in seeds]
            mean = statistics.mean(vals)
            sd = statistics.stdev(vals)
            w.writerow([name, m, mean, sd])
            print(f'{name} {m}: {mean:.2f} ± {sd:.2f}')

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'plan'

    if mode == 'plan':
        total = 0
        for name, sources in SOURCES.items():
            count = len(sources) * 10
            total += count
            print(f'{name}: {count} runs')
        print(f'Total: {total} runs')
        print('Evaluator:', EVALUATOR)
        print('Full-resolution evaluation: enabled')
        print('Output:', BASE)
        return

    if mode == 'reuse-plan':
        reused = 0
        missing = 0
        for name, sources in SOURCES.items():
            for source in sources:
                for i in range(10):
                    origin = find_reusable(name, source, i)
                    if origin is None:
                        missing += 1
                    else:
                        reused += 1
                        print('REUSABLE:', name, source, 111+i, origin)
        print('Reusable combinations:', reused)
        print('Missing combinations:', missing)
        print('No files modified by reuse-plan')
        return

    assert mode in DATA and len(sys.argv) == 2, (
        'Usage: paper3source_v6.py plan|Real3D|AnomalyShapeNet'
    )

    import torch
    assert torch.cuda.is_available(), 'CUDA unavailable'

    BASE.mkdir(parents=True, exist_ok=True)

    with (BASE/'.runner.lock').open('w') as lock:
        fcntl.flock(
            lock, fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        execute(
            [sys.executable, '-u',
             'btp_repro_tools/preflight_cvpr.py'],
            BASE/'metadata/preflight.log'
        )

        current = snapshot()
        p = BASE/'metadata/protocol.json'
        p.parent.mkdir(exist_ok=True)

        if p.exists():
            assert json.loads(p.read_text()) == current, (
                'Experiment protocol changed: STOP'
            )
        else:
            assert not (BASE/'train').exists()
            assert not (BASE/'eval').exists()
            p.write_text(
                json.dumps(current, sort_keys=True, indent=2)
                + '\n'
            )

        fingerprint = sha(p)

        for source in SOURCES[mode]:
            for i in range(10):
                run_one(mode, source, i, fingerprint)

        report(mode)

if __name__ == '__main__':
    main()
