"""FiberCount as specified in PDF Section 4.4: mean of three seed posteriors.

The archived JSON format contains 14 coordinates; four endpoint coordinates are
inactive. The paper model has ten effective parameters. Temperature scaling from
older experiments is deliberately not applied to the paper's mixture posterior.
"""
from pathlib import Path
import numpy as np
from ..common import load_json
from .geocount import CountModel, FULL, NAMES, N_MAX, prediction_set

SEEDS = (42,43,44)
CLASSES = np.arange(1,N_MAX+1)


def validate_evidence(evidence):
    for e in evidence:
        values = [e.get(k) for k in ('length','mlength','junctions')]
        if any(v is None or not np.isfinite(v) or v < 0 for v in values):
            raise ValueError('Evidence needs finite nonnegative length, mlength and junctions')
        if e['mlength'] + 1e-8 < e['length']:
            raise ValueError('Multiplicity-weighted length must be >= centerline length')
        if any(not np.isfinite(v) or v <= 0 for v in e.get('rulers', [])):
            raise ValueError('Ruler lengths must be positive and finite')


def load_ensemble(path, backbone=None):
    payload = load_json(path)
    if payload.get('type') != 'geocount-ensemble':
        raise ValueError('Expected a geocount-ensemble calibration JSON')
    if backbone is not None and payload.get('backbone') != backbone:
        raise ValueError('Calibration and segmentation backbone differ')
    if payload.get('seeds') != list(SEEDS) or payload.get('classes') != CLASSES.tolist():
        raise ValueError('Expected seeds 42/43/44 and count support 1..15')
    if len(payload.get('models', [])) != 3:
        raise ValueError('One count model per segmentation seed is required')
    models = []
    for record in payload['models']:
        theta = np.asarray(record.get('theta'), dtype=float)
        if theta.shape != (len(NAMES),) or not np.isfinite(theta).all() or record.get('flags') != FULL:
            raise ValueError('Invalid parameters or non-paper count-model flags')
        models.append(CountModel.from_json(record))
    return models, payload


def analyse(evidence, models, tau=None):
    if len(evidence) != 3 or len(models) != 3:
        raise ValueError('Three seed measurements and calibrated models are required')
    if tau is not None and (not np.isfinite(tau) or not 0 <= tau <= 1):
        raise ValueError('Review threshold must be in [0,1]')
    validate_evidence(evidence)
    if not any(e['length'] > 0 for e in evidence):
        return dict(count=None, confidence=None, posterior=[], status='no_evidence',
                    review=True, review_threshold=tau,
                    reason='No retained centerline; zero fibers and segmentation failure cannot be distinguished')
    # Endpoint evidence is excluded from this model but required by the legacy storage API.
    outputs = [m.posterior(dict(e, ends=e.get('ends',0))) for m,e in zip(models,evidence)]
    posts = np.asarray([o[0] for o in outputs])
    if not np.isfinite(posts).all() or not np.allclose(posts.sum(1),1):
        raise ValueError('Invalid seed posterior')
    post = posts.mean(0)
    means = posts @ CLASSES
    within = float((posts*(CLASSES-means[:,None])**2).sum(1).mean())
    between = float(means.var())
    incomplete = any(e['length'] <= 0 for e in evidence)
    return dict(count=int(post.argmax()+1), confidence=float(post.max()), posterior=post.tolist(),
                seed_posteriors=posts.tolist(), set90=prediction_set(post),
                fiber_length_px=float(np.exp(np.mean([np.log(o[1]) for o in outputs]))),
                within_seed_variance=within, between_seed_variance=between,
                predictive_variance=within+between,
                review=True if incomplete else None if tau is None else bool(post.max()<tau),
                review_threshold=tau, status='partial_evidence' if incomplete else 'estimated',
                posterior_rule='arithmetic mean of three seed posteriors; no temperature scaling')


def calibration_for_image(directory, metadata):
    """Use the omitted-batch fit for registered study photos; deployment for new images."""
    directory = Path(directory)
    if metadata.get('registered') and metadata.get('group'):
        candidate = directory/f"nested_{metadata['group']}.json"
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        return candidate
    return directory/'deployment_all64.json'


def measure_image(gray, networks):
    from ..config_c.inference import predict
    from .evidence import extract
    from concurrent.futures import ThreadPoolExecutor
    bundles = []
    for model,device in networks:
        bundle = predict(gray, model, device, keys=('mask','center','multiplicity','endpoint'))
        bundles.append({k:v.astype(np.float16).astype(np.float32) for k,v in bundle.items()})
    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(lambda b:extract(gray,b), bundles))


def serial_evidence(e):
    return {k:v for k,v in e.items() if k not in
            ('skeleton','removed','labels','multiplicity','end_points','joins')}
