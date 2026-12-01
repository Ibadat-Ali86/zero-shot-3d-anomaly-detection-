import csv, fcntl, hashlib, json, math, os, statistics, subprocess, sys
from pathlib import Path
from data.anomaly_datasets import PointCloudDataset as D

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'results/paper_claimed_cvpr2026_v4/full'
MODEL = ROOT/'pretrained/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt'
EVALUATOR = ROOT/'btp_repro_tools/test_cvpr2026_original.py'
DATA = {
    'Real3D': ROOT/'data/Real3D-AD-2048-clean-npz',
    'AnomalyShapeNet': ROOT/'data/AnomalyShapeNet-2048-clean-npz'
}
M = ('obj_AUROC','obj_AP','obj_F1max',
     'point_AUROC','point_AP','point_AUPRO')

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
        'btp_repro_tools/full_cvpr.py',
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
            'heldout_only=yes;fullres=no'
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

def run_one(name, source, i, fingerprint):
    seed = 111 + i
    run = f'run_{i:02d}_seed{seed}'
    t = BASE/'train'/name/source/run
    e = BASE/'eval'/name/source/run
    log = BASE/'logs'/name/source
    ckpt = t/'best.pth'

    print(f'{name} | {source} | seed {seed}', flush=True)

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
            '--no-fullres_eval'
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

        for source in D.PRESETS[name]:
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
        print('Real3D: 120 training runs')
        print('AnomalyShapeNet: 400 training runs')
        print('Total: 520 training runs')
        print('Output:', BASE)
        return

    assert mode in DATA and len(sys.argv) == 2, (
        'Usage: full_cvpr.py plan|Real3D|AnomalyShapeNet'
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

        for source in D.PRESETS[mode]:
            for i in range(10):
                run_one(mode, source, i, fingerprint)

        report(mode)

if __name__ == '__main__':
    main()
