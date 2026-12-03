"""One-batch backbone cost probe; performs no sampling or checkpoint writes."""

import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main_LF_train import build_parser, construct_model, get_dataset, get_dataset_info, get_dataloaders, get_optim
from mp20.batch_reshape import reshape
from mp20.utils import compute_loss_and_nll


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.device = torch.device(args.device)
    args.dtype = torch.float32
    args.context_node_nf = 0
    args.property_norms = None
    if args.probabilistic_model != 'diffusion_LF_wrap':
        parser.error('Use diffusion_LF_wrap')
    info = get_dataset_info(args)
    batch = next(iter(get_dataloaders(args, get_dataset(args))['train']))
    data = reshape(batch, args.device, args.dtype, include_charges=True)
    frac = data['frac_coords'].to(args.device, args.dtype)
    lengths = data['lengths'].to(args.device, args.dtype)
    angles = data['angles'].to(args.device, args.dtype)
    mask = data['atom_mask'].to(args.device, args.dtype).unsqueeze(-1)
    edge_mask = data['edge_mask'].to(args.device, args.dtype)
    one_hot = data['one_hot'][:, :, :max(info['atom_encoder'].values())].to(args.device, args.dtype)
    charges = (data['charges'] if args.include_charges else torch.zeros(0)).to(args.device, args.dtype)
    h = {'categorical': one_hot, 'integer': charges}
    results = []
    for backbone in ('egnn', 'equiformerv2'):
        args.backbone = backbone
        model, nodes_dist, _ = construct_model(args, info, None)
        optimizer = get_optim(args, model)
        if args.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(args.device)
        step_times = []
        for step in range(4):
            sync(args.device)
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            nll, reg, _, _ = compute_loss_and_nll(args, model, nodes_dist,
                frac, h, lengths, angles, mask, edge_mask, None,
                property_label=None, bond_info=None)
            loss = nll + args.ode_regularization * reg
            loss.backward()
            optimizer.step()
            sync(args.device)
            if step > 0:
                step_times.append(time.perf_counter() - start)
        model.eval()
        natoms = mask.squeeze(-1).sum(-1).long()
        pos = frac[mask.squeeze(-1).bool()]
        batch_ids = torch.arange(len(natoms), device=args.device).repeat_interleave(natoms)
        times = []
        with torch.no_grad():
            for _ in range(3):
                sync(args.device)
                start = time.perf_counter()
                outs = model.dynamics(torch.full((len(natoms), 1), 0.5, device=args.device),
                    pos, torch.zeros(len(pos), dtype=torch.long, device=args.device), natoms,
                    lengths=lengths, angles=angles, batch=batch_ids)
                sync(args.device)
                times.append(time.perf_counter() - start)
        result = {
            'backbone': backbone,
            'parameters': sum(p.numel() for p in model.parameters()),
            'step_seconds_median': sorted(step_times)[1],
            'inference_seconds_median': sorted(times)[1],
            'peak_allocated_mib': (torch.cuda.max_memory_allocated(args.device) / 2**20
                                   if args.device.type == 'cuda' else None),
            'batch_size': args.batch_size,
            'atom_counts': natoms.tolist(),
            'loss': float(loss.detach().cpu()),
            'output_shapes': {k: list(v.shape) for k, v in outs.items() if torch.is_tensor(v)},
        }
        results.append(result)
        print(json.dumps(result), flush=True)
        del model, optimizer, loss, nll, reg, outs
        if args.device.type == 'cuda':
            torch.cuda.empty_cache()
    print(json.dumps({'results': results}, indent=2))


if __name__ == '__main__':
    main()
