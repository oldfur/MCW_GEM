"""Run the unchanged LF sampler while saving raw final-window logits and geometry.

This entrypoint is intended for sample_multi_gpu.py. It patches only the
in-memory Python methods in this process, then executes main_LF_sample.py.
The original decoder still runs in raw_argmax mode; no sampling equation or
random-number consumption is changed.
"""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from equivariant_diffusion.en_diffusion_LF_wrap import EquiTransVariationalDiffusion_LF_wrap  # noqa: E402


def arg_value(flag: str) -> str:
    for i, value in enumerate(sys.argv[1:], 1):
        if value == flag and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    raise SystemExit(f'Capture worker requires {flag}')


save_dir = Path(arg_value('--save_dir'))
capture_dir = save_dir / 'raw_capture'
capture_dir.mkdir(parents=True, exist_ok=True)

original_finalize = EquiTransVariationalDiffusion_LF_wrap._finalize_atom_type_logits
original_score_sde = EquiTransVariationalDiffusion_LF_wrap.sample_score_sde


def captured_finalize(self, logits, node_mask, *args, **kwargs):
    ensemble = kwargs.get('final_window_ensemble_logits')
    selected = ensemble if ensemble is not None else logits
    self._e1e2_capture = (
        selected.detach().cpu().numpy().astype(np.float32, copy=True),
        node_mask.detach().cpu().numpy().astype(np.uint8, copy=True),
        str(kwargs.get('source_tag', 'unknown')),
    )
    return original_finalize(self, logits, node_mask, *args, **kwargs)


def captured_score_sde(self, *args, **kwargs):
    round_index = int(kwargs.get('round_index', 0))
    self._e1e2_capture = None
    result = original_score_sde(self, *args, **kwargs)
    captured = self._e1e2_capture
    if captured is None:
        raise RuntimeError(f'No final-window logits captured in round {round_index}')
    logits, node_mask, source_tag = captured
    if source_tag != 'sample_score_sde':
        raise RuntimeError(f'Unexpected logits source: {source_tag}')
    frac, _h, lengths, angles = result[:4]
    if logits.shape[:2] != frac.shape[:2] or node_mask.shape[:2] != frac.shape[:2]:
        raise RuntimeError('Captured logits/mask and sampled coordinates disagree')
    path = capture_dir / f'round_{round_index:06d}.npz'
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as handle:
        np.savez_compressed(
            handle,
            frac=frac.detach().cpu().numpy().astype(np.float32),
            logits=logits,
            node_mask=node_mask,
            lengths=lengths.detach().cpu().numpy().astype(np.float32),
            angles=angles.detach().cpu().numpy().astype(np.float32),
        )
    os.replace(temp, path)
    self._e1e2_capture = None
    return result


EquiTransVariationalDiffusion_LF_wrap._finalize_atom_type_logits = captured_finalize
EquiTransVariationalDiffusion_LF_wrap.sample_score_sde = captured_score_sde
sys.argv[0] = str(ROOT / 'main_LF_sample.py')
runpy.run_path(sys.argv[0], run_name='__main__')
