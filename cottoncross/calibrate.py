"""Original classical hysteresis mask used by the v1 baseline."""
import numpy as np
from scipy import ndimage as ndi
from .background import ridge_response

def fiber_mask(gray: np.ndarray, quantile: float = 0.995, min_size: int = 40) -> np.ndarray:
    """Unsupervised fiber mask via hysteresis on the background-normalised ridge map."""
    r = ridge_response(gray)
    high = max(float(np.quantile(r, quantile)), 1e-5)
    strong = r > high
    weak = r > high * 0.30
    mask = ndi.binary_propagation(strong, mask=weak)
    lab, _ = ndi.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[lab]
