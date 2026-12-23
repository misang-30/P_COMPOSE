"""Preflight only: check imports, versions, CUDA and model paths; no inference/pickle load."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'sam-3d-body-main'))
failed = []


def report(label, ok, detail=''):
    print('[OK]' if ok else '[FAIL]', label, detail)
    if not ok:
        failed.append(label)


report('Python 3.11', sys.version_info[:2] == (3, 11), sys.version.split()[0])
modules = {}
for name in ('torch', 'torchvision', 'torchaudio', 'cv2', 'numpy', 'pandas',
             'sklearn', 'pyrender', 'PyQt6.QtWidgets', 'PyQt6.QtMultimedia',
             'sam2', 'detectron2', 'moge.model.v2', 'utils3d', 'sam_3d_body'):
    try:
        module = importlib.import_module(name)
        modules[name] = module
        report(name, True, getattr(module, '__version__', ''))
    except Exception as exc:
        report(name, False, str(exc))

for name, version in {'torch': '2.3.1+cu121', 'torchvision': '0.18.1+cu121',
                      'torchaudio': '2.3.1+cu121', 'sklearn': '1.9.1'}.items():
    if name in modules:
        actual = getattr(modules[name], '__version__', '')
        report(f'{name} version', actual == version, f'{actual} (expected {version})')

if 'PyQt6.QtWidgets' in modules:
    try:
        from PyQt6.QtCore import PYQT_VERSION_STR
        report('PyQt6 version', PYQT_VERSION_STR == '6.11.0', PYQT_VERSION_STR)
    except Exception as exc:
        report('PyQt6 version', False, str(exc))

if 'torch' in modules:
    torch = modules['torch']
    report('PyTorch CUDA build', torch.version.cuda == '12.1', str(torch.version.cuda))
    try:
        ok = torch.cuda.is_available()
        report('CUDA', ok, torch.cuda.get_device_name(0) if ok else 'unavailable')
        if ok:
            torch.ones(1, device='cuda').cpu().numpy()
            report('CUDA tensor -> NumPy', True)
    except Exception as exc:
        report('CUDA tensor -> NumPy', False, str(exc))

if 'utils3d' in modules:
    try:
        from utils3d import torch as utils_torch
        for name in ('depth_to_points', 'intrinsics_from_focal_center'):
            report(f'utils3d.torch.{name}', callable(getattr(utils_torch, name, None)))
    except Exception as exc:
        report('utils3d.torch', False, str(exc))

if 'sam2' in modules:
    actual = Path(modules['sam2'].__file__).resolve()
    expected = ROOT / '1_HoldMap' / 'third_party' / 'sam2'
    report('SAM 2 source path', actual.is_relative_to(expected), str(actual))

for rel in (
    '1_HoldMap/third_party/sam2/checkpoints/sam2.1_hiera_base_plus.pt',
    'sam-3d-body-main/checkpoints/sam-3d-body-dinov3/model.ckpt',
    'sam-3d-body-main/checkpoints/sam-3d-body-dinov3/model_config.yaml',
    'sam-3d-body-main/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt',
    '2_Hold_Usage/_2_Learned/models/gbdt_seed0_all.pkl',
    '2_Hold_Usage/_2_Learned/models/model_info.json',
):
    path = ROOT / rel
    report(rel, path.is_file() and path.stat().st_size > 0)

print('Preflight passed (inference not tested).' if not failed else f'Preflight failed: {len(failed)} issue(s).')
sys.exit(bool(failed))
