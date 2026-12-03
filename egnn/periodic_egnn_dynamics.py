"""LF_wrap dynamics adapter using the original UniGEM EGNN blocks.

The diffusion objective and sampler remain in LF_wrap.  Message geometry is
periodic in Cartesian space; the coordinate head returns a fractional vector.
"""

import itertools

import torch
from torch import nn

from crystalgrw.data_utils import lattice_params_to_matrix_torch
from egnn.egnn_new import EGNN
from egnn.Equiformer_dynamics_F import (DTypeSafeLayerNorm, DTypeSafeLinear,
                                          DTypeSafeSequential, StableTimeMLP,
                                          get_timestep_embedding)


class PeriodicEGNNDynamics(nn.Module):
    def __init__(self, num_atom_types, hidden_nf=64, n_layers=4,
                 inv_sublayers=2, normalization_factor=100,
                 aggregation_method='sum', device='cpu'):
        super().__init__()
        self.num_atom_types = num_atom_types
        # Match the Equiformer LF_wrap conditioning features (128-d time and
        # 128-d lattice); only the message-passing backbone changes.
        self.time_embed = StableTimeMLP(time_dim=128)
        self.lattice_embed = DTypeSafeSequential(
            DTypeSafeLayerNorm(9), DTypeSafeLinear(9, 128), nn.SiLU(),
            DTypeSafeLayerNorm(128), DTypeSafeLinear(128, 128))
        # Reuse the early EGNN message and coordinate update blocks.  The
        # adapter supplies minimum-image vectors to those unchanged blocks.
        self.egnn = EGNN(
            in_node_nf=256, in_edge_nf=1, out_node_nf=num_atom_types,
            hidden_nf=hidden_nf,
            device=device, n_layers=n_layers, inv_sublayers=inv_sublayers,
            normalization_factor=normalization_factor,
            aggregation_method=aggregation_method, branch_layers_num=0,
        )
        self.register_buffer('image_shifts', torch.tensor(
            list(itertools.product((-1., 0., 1.), repeat=3)), dtype=torch.float32
        ), persistent=False)
        self.last_atom_debug_info = {}
        self._warned_singular_lattice = False

    def _cartesian_to_fractional_delta(self, lattices, batch, cart_delta):
        """Keep exact conversion for valid cells; tolerate singular sampled cells.

        The lattice is not changed.  A singular cell remains an invalid raw
        generation attempt, but must not abort all other crystals in the batch.
        """
        matrix = lattices[batch].transpose(-1, -2)
        rhs = cart_delta.unsqueeze(-1)
        try:
            return torch.linalg.solve(matrix, rhs).squeeze(-1)
        except torch.linalg.LinAlgError:
            solved, info = torch.linalg.solve_ex(matrix, rhs, check_errors=False)
            singular = info != 0
            if not singular.any():
                raise
            fallback = torch.matmul(torch.linalg.pinv(matrix[singular]), rhs[singular])
            solved = solved.clone()
            solved[singular] = fallback
            if not self._warned_singular_lattice:
                affected = torch.unique(batch[singular]).detach().cpu().tolist()
                print(f'[EGNN] Singular sampled lattice in batch crystals {affected}; '
                      'using pseudoinverse for coordinate conversion only. '
                      'Lattice remains unchanged and may yield an invalid CIF.', flush=True)
                self._warned_singular_lattice = True
            return solved.squeeze(-1)

    def configure_atom_type_mapping(self, **_kwargs):
        # LF_wrap owns the canonical atom mapping; the EGNN never embeds a
        # provisional atomic number, exactly as in the Equiformer run.
        pass

    def _periodic_edge_geometry(self, frac, cell, row, col, edge_batch):
        delta = frac[row] - frac[col]
        shifts = self.image_shifts.to(delta)
        candidates = delta[:, None, :] + shifts[None, :, :]
        cart = torch.einsum('eij,ejk->eik', candidates, cell[edge_batch])
        best = cart.square().sum(-1).argmin(-1)
        vector = cart[torch.arange(cart.size(0), device=cart.device), best]
        radial = vector.square().sum(-1, keepdim=True)
        direction = vector / (radial.sqrt() + 1.0)
        return radial, direction

    def forward(self, t, pos, atom_types, natoms, lattices=None,
                noisy_atom_types=None, lengths=None, angles=None, z=None,
                cond_feat=None, batch=None, previous_atom_logits=None):
        del atom_types, noisy_atom_types, z, cond_feat, previous_atom_logits
        param = next(self.parameters())
        pos = torch.remainder(pos.to(dtype=param.dtype), 1.0)
        t = t.to(dtype=param.dtype)
        if lengths is not None:
            lengths = lengths.to(dtype=param.dtype)
        if angles is not None:
            angles = angles.to(dtype=param.dtype)
        if lattices is None:
            if lengths is None or angles is None:
                raise ValueError('EGNN requires lattice lengths and angles')
            lattices = lattice_params_to_matrix_torch(lengths, angles)
        else:
            lattices = lattices.to(dtype=param.dtype)
        if batch is None:
            batch = torch.arange(natoms.numel(), device=pos.device).repeat_interleave(natoms)
        if pos.numel() == 0:
            raise ValueError('EGNN received an empty crystal batch')
        cumulative_delta = torch.zeros_like(pos)
        h_lattice = self.lattice_embed(lattices.reshape(-1, 9))
        h_time = self.time_embed(get_timestep_embedding(t.reshape(-1), 128))
        h = torch.cat((h_time[batch], h_lattice[batch]), dim=-1)
        h = self.egnn.embedding(h)

        # Match the Equiformer configuration's 12 A / 12-neighbor envelope.
        # One nearest periodic image is retained for each distinct atom pair.
        same = batch[:, None] == batch[None, :]
        candidate_row, candidate_col = (same & ~torch.eye(
            len(batch), device=batch.device, dtype=torch.bool)).nonzero(as_tuple=True)
        candidate_radial, _ = self._periodic_edge_geometry(
            pos, lattices, candidate_row, candidate_col, batch[candidate_row])
        pair_distance = pos.new_full((len(batch), len(batch)), float('inf'))
        pair_distance[candidate_row, candidate_col] = candidate_radial.detach().sqrt().squeeze(-1)
        nearest = pair_distance.topk(min(12, max(len(batch) - 1, 1)),
                                     dim=1, largest=False)
        valid = nearest.values < 12.0
        row = torch.arange(len(batch), device=pos.device)[:, None].expand_as(nearest.indices)[valid]
        col = nearest.indices[valid]
        edge_index = (row, col)
        first_radial, _ = self._periodic_edge_geometry(pos, lattices, row, col, batch[row])
        for layer_idx in range(self.egnn.n_layers):
            block = getattr(self.egnn, f'e_block_{layer_idx}')
            radial, direction = self._periodic_edge_geometry(pos, lattices, row, col, batch[row])
            edge_attr = torch.cat((radial, first_radial), dim=-1)
            for sub_idx in range(block.n_layers):
                h, _ = getattr(block, f'gcl_{sub_idx}')(h, edge_index, edge_attr=edge_attr)
            cart = torch.bmm(pos.unsqueeze(1), lattices[batch]).squeeze(1)
            updated = block.gcl_equiv.coord_model(h, cart, edge_index, direction, edge_attr, None)
            frac_delta = self._cartesian_to_fractional_delta(
                lattices, batch, updated - cart)
            cumulative_delta = cumulative_delta + frac_delta
            pos = torch.remainder(pos + frac_delta, 1.0)

        # The diffusion loss expects an unrestricted score-like vector.
        coord = cumulative_delta
        atom_logits = self.egnn.embedding_out(h)
        return {'coords': coord, 'atom_types': atom_logits,
                'atom_types_adjust': atom_logits}
