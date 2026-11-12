"""PDF Section 4.3: junction reconstruction followed by joint port matching."""
import numpy as np
from . import junction_graph
from .pairing_model import PairScorer
from .predict import binarise

GEOMETRIC_COSTS = dict(angle=1.0, embedding=0.6, intensity=0.25, support=0.2,
                       overlap=0.0, moments=0.1, unmatched=0.9)


def trace(gray, bundle, pairnet=None, device='cpu', unmatched=2.0, seed=42):
    binary=binarise(bundle).astype(np.uint8)
    scorer=(PairScorer(pairnet,device,bundle,gray,binary,unmatched) if pairnet is not None else None)
    skeleton,graph=junction_graph.analyze(binary,gray,bundle,steps=junction_graph.ADOPTED,
                                         method='angle_joint',costs=GEOMETRIC_COSTS,
                                         pair_scorer=scorer,margin_threshold=0.0,seed=seed)
    graph['pipeline']='reconstructed+pairnet' if pairnet is not None else 'reconstructed+geometric'
    graph['unmatched_cost']=float(unmatched if pairnet is not None else .9)
    return binary,skeleton,graph


def json_ready(value):
    """Convert graph arrays/scalars without truncating coordinates or silently losing fields."""
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {str(k):json_ready(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_ready(v) for v in value]
    return value
