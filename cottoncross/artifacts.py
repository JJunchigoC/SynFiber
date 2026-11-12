"""Create a new output directory without overwriting an experiment."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def fresh_directory(path):
    path = Path(path).absolute()
    for parent in (path, *path.parents):
        if parent.is_symlink() or (hasattr(parent, 'is_junction') and parent.is_junction()):
            raise ValueError('Linked output paths are not allowed')
    target = path.resolve()
    if not any(target.is_relative_to(ROOT / name) and target != ROOT / name
               for name in ('runs', 'results', 'outputs')):
        raise ValueError('Output must be a subdirectory of runs, results or outputs')
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f'Choose a new output directory: {target}')
    target.mkdir(parents=True, exist_ok=True)
    return target
