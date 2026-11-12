"""Train and evaluate the current 18-channel BCFX module-ablation suite.

All variants are trained afresh on the same newly generated corpus. Archived
main-table scores and the older enhanced-recipe ablations are not used here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT/'data/ablation_v1'
OUT = ROOT/'results/paper_cea/module_ablation_v1'
CONFIGS = ROOT/'configs/ablation_v1'
VARIANTS = ('full', 'no_context', 'no_rejection')
SEEDS = (42, 43, 44)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2)+'\n', encoding='utf-8')


def tag_for(variant, seed):
    return f'ablation_v1_{variant}_s{seed}'


def configure():
    configs = {}
    for variant in VARIANTS:
        for seed in SEEDS:
            cfg = read(ROOT/f'configs/bcfxnet_s{seed}.json')
            cfg['data_seed'] = seed
            # Windows sandbox blocks multiprocessing named pipes. Use the same
            # single-process loading policy for every arm and seed.
            cfg['num_workers'] = 0
            if variant == 'no_context':
                cfg['model']['use_context'] = False
            elif variant == 'no_rejection':
                cfg['model']['use_rejection'] = False
            tag = tag_for(variant, seed)
            path = CONFIGS/f'{tag}.json'
            if path.exists() and read(path) != cfg:
                raise ValueError(f'Different configuration already exists: {path}')
            save(path, cfg)
            configs[tag] = cfg
    return configs


def prepare():
    configs = configure()
    rows = read(DATA/'manifest.json')
    counts = {split:sum(r['split']==split for r in rows) for split in ('train','val','test')}
    if counts != {'train':4096,'val':256,'test':512}:
        raise ValueError(f'Unexpected corpus size: {counts}')
    if len({r['seed'] for r in rows}) != len(rows):
        raise ValueError('Rendering seeds overlap')
    sources = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted((ROOT/'cottoncross').glob('*.py'))}
    sources['scripts/tools/run_module_ablation.py'] = sha(__file__)
    inputs = {r[k]:sha(DATA/r[k]) for r in rows for k in ('image','target')}
    protocol = dict(dataset=str(DATA.relative_to(ROOT)), counts=counts,
        manifest_sha256=sha(DATA/'manifest.json'), input_sha256=inputs,
        source_sha256=sources, configs=configs, seeds=SEEDS, variants=VARIANTS,
        background_sources='training partition only',
        evaluation='fresh shared corpus; not assumed identical to the archived main-table corpus',
        context_removal='context stream and auxiliary mask head removed; local fusion retained',
        rejection_removal='rejection head, nonnegative logit penalty and associated rejection/hard-negative losses removed',
        execution='three independent training/evaluation processes per matched seed; shared GPU; no runtime benchmark claimed',
        data_order='independent DataLoader generator for batch order; NumPy augmentation stream reset by the same seed; num_workers=0 for all arms',
        selection='best EMA mean mask/center Dice on 256 synthetic validation images',
        test_policy='all 512 images, fixed existing mask and centerline thresholds; no test tuning')
    path=OUT/'protocol.json'
    if path.exists() and read(path)!=json.loads(json.dumps(protocol)):
        raise ValueError('Protocol changed; choose a new experiment namespace')
    save(path, protocol)
    for rel in sources:
        dst=OUT/'source_snapshot'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes((ROOT/rel).read_bytes())
    return protocol


def train_one(tag):
    import torch, cv2
    from cottoncross.trainer import run
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    run(str(CONFIGS/f'{tag}.json'),synth=str(DATA),real=str(ROOT/'data/real'),
        out=str(ROOT/'runs'/tag))


def evaluate_one(tag):
    import torch, cv2
    from cottoncross.evaluate import evaluate_split
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    checkpoint=ROOT/'runs'/tag/'best.pt'
    result=OUT/'evaluations'/tag
    evaluate_split(checkpoint,DATA,'test',result)
    save(result/'provenance.json',dict(checkpoint_sha256=sha(checkpoint),
         protocol_sha256=sha(OUT/'protocol.json'),config_sha256=sha(CONFIGS/f'{tag}.json')))


def run_all():
    protocol=prepare()
    started=time.time()
    logdir=OUT/'logs';logdir.mkdir(exist_ok=True)
    def run_tag(tag):
            for phase,flag,complete in [
                ('train','--train-one',ROOT/'runs'/tag/'summary.json'),
                ('evaluate','--evaluate-one',OUT/'evaluations'/tag/'provenance.json')]:
                if complete.exists():
                    if phase=='train':
                        if read(ROOT/'runs'/tag/'config.json')!=protocol['configs'][tag]:
                            raise ValueError(f'{tag}: saved training configuration differs')
                        if read(complete)['steps']!=2400:
                            raise ValueError(f'{tag}: incomplete training')
                    else:
                        prov=read(complete)
                        if prov['checkpoint_sha256']!=sha(ROOT/'runs'/tag/'best.pt') or prov['protocol_sha256']!=sha(OUT/'protocol.json'):
                            raise ValueError(f'{tag}: stale evaluation')
                    print(f'{tag} {phase}: verified complete',flush=True)
                    continue
                save(OUT/'run_status'/f'{tag}.json',dict(state='running',tag=tag,phase=phase,elapsed_seconds=time.time()-started))
                print(f'{tag} {phase}: started',flush=True)
                with (logdir/f'{tag}_{phase}.txt').open('w',encoding='utf-8') as log:
                    result=subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).resolve()),flag,tag],
                                          cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:
                    save(OUT/'run_status'/f'{tag}.json',dict(state='failed',tag=tag,phase=phase,returncode=result.returncode))
                    raise RuntimeError(f'{tag} {phase} failed; inspect {logdir}')
                print(f'{tag} {phase}: completed',flush=True)
            save(OUT/'run_status'/f'{tag}.json',dict(state='complete',tag=tag))
    # Process isolation preserves each model's RNG stream. Three arms fit in the
    # 32 GB device; parallel loading reduces the single-process I/O bottleneck.
    for seed in SEEDS:
        tags=[tag_for(v,seed) for v in VARIANTS]
        save(OUT/'status.json',dict(state='running',seed=seed,active_tags=tags,elapsed_seconds=time.time()-started))
        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures=[pool.submit(run_tag,tag) for tag in tags]
                for future in as_completed(futures):future.result()
        except Exception:
            save(OUT/'status.json',dict(state='failed',seed=seed,active_tags=tags,elapsed_seconds=time.time()-started))
            raise
    save(OUT/'status.json',dict(state='complete',runs=9,elapsed_seconds=time.time()-started))
    print('All nine current-version training and test evaluations are complete.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--configure-only',action='store_true')
    group.add_argument('--train-one')
    group.add_argument('--evaluate-one')
    args=parser.parse_args()
    if args.configure_only:configure()
    elif args.train_one:train_one(args.train_one)
    elif args.evaluate_one:evaluate_one(args.evaluate_one)
    else:run_all()
