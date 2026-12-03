"""Two-rank LF_wrap backbone pretraining; no evaluation sampling.

Run from the output-volume working directory using torchrun.  The local
batch size is per rank, so two ranks with --batch_size 64 match the historical
DataParallel global batch of 128.
"""

import copy
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import utils
from equivariant_diffusion import utils as flow_utils
from main_LF_train import (build_parser, construct_model, get_dataset,
                           get_dataset_info, get_dataloaders, get_optim)
from mp20.utils import compute_loss_and_nll
from mp20.batch_reshape import reshape


def main():
    parser = build_parser()
    parser.add_argument('--checkpoint-every', type=int, default=10)
    parser.add_argument('--smoke-steps', type=int, default=0,
                        help='Stop after this many steps; no checkpoint is saved')
    parser.add_argument('--cpu-smoke', action='store_true',
                        help='Use Gloo on CPU for local validation only')
    args = parser.parse_args()
    if args.probabilistic_model != 'diffusion_LF_wrap':
        parser.error('Only diffusion_LF_wrap is supported by this DDP entry point')
    if args.conditioning or args.property_pred or args.bond_pred:
        parser.error('This ablation supports the unconditional MP-20 training path')
    if args.batch_size <= 0 or args.checkpoint_every <= 0:
        parser.error('batch_size and checkpoint-every must be positive')
    if os.environ.get('WORLD_SIZE') != '2':
        parser.error('Use torchrun --nproc_per_node=2 for the two-GPU ablation')

    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    cpu_smoke = args.device == 'cpu' and args.cpu_smoke
    if args.device == 'cpu' and not cpu_smoke:
        parser.error('CPU execution requires --cpu-smoke')
    if not cpu_smoke:
        torch.cuda.set_device(local_rank)
    dist.init_process_group('gloo' if cpu_smoke else 'nccl')
    args.device = torch.device('cpu') if cpu_smoke else torch.device('cuda', local_rank)
    args.dtype = torch.float32

    output_dir = (Path.cwd() / 'outputs' / args.exp_name / args.probabilistic_model).resolve()
    if args.backbone == 'egnn' and 'egnn' not in args.exp_name.lower():
        parser.error('EGNN exp_name must explicitly identify its separate experiment')
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / 'args.json').write_text(json.dumps(
            {k: str(v) if isinstance(v, torch.device) else v for k, v in vars(args).items()},
            indent=2, default=str))
        print(f'output_dir={output_dir} global_batch={args.batch_size * dist.get_world_size()}', flush=True)
    dist.barrier()

    dataset = get_dataset(args)
    dataset_info = get_dataset_info(args)
    split_loaders = get_dataloaders(args, dataset)
    train_set = split_loaders['train'].dataset
    if len(train_set) < args.batch_size * 2:
        raise ValueError('Training split is smaller than the two-rank global batch')
    sampler = DistributedSampler(train_set, num_replicas=2, rank=rank,
                                 shuffle=True, seed=args.seed, drop_last=True)
    loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler,
                        num_workers=args.num_workers, drop_last=True)
    args.context_node_nf = 0
    args.property_norms = None
    model, nodes_dist, _ = construct_model(args, dataset_info, loader)
    optimizer = get_optim(args, model)
    model_ema = copy.deepcopy(model)
    ema = flow_utils.EMA(args.ema_decay) if args.ema_decay > 0 else None
    gradnorm_queue = utils.Queue()
    gradnorm_queue.add(3000)
    # Keep model initialization identical across ranks, then de-correlate
    # stochastic diffusion times/noise for the two data shards.
    torch.manual_seed(args.seed + rank)
    if not cpu_smoke:
        torch.cuda.manual_seed_all(args.seed + rank)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=args.device, weights_only=False)
        if checkpoint['backbone'] != args.backbone:
            raise ValueError('Resume checkpoint backbone does not match --backbone')
        if checkpoint['global_batch'] != args.batch_size * 2:
            raise ValueError('Resume checkpoint global batch does not match')
        model.load_state_dict(checkpoint['model'])
        model_ema.load_state_dict(checkpoint['ema'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        gradnorm_queue.items = checkpoint['gradnorm_queue']
        args.start_epoch = checkpoint['epoch'] + 1
        if rank == 0:
            print(f'resumed {args.resume}; next epoch={args.start_epoch}', flush=True)
    elif args.start_epoch != 0:
        raise ValueError('--start_epoch requires --resume')

    model_ddp = DistributedDataParallel(model,
                                        device_ids=None if cpu_smoke else [local_rank],
                                        output_device=None if cpu_smoke else local_rank,
                                        find_unused_parameters=True)
    one_hot_shape = max(dataset_info['atom_encoder'].values())
    steps = 0
    for epoch in range(args.start_epoch, args.n_epochs):
        torch.manual_seed(args.seed + rank + epoch * dist.get_world_size())
        if not cpu_smoke:
            torch.cuda.manual_seed_all(args.seed + rank + epoch * dist.get_world_size())
        sampler.set_epoch(epoch)
        model_ddp.train()
        epoch_start = time.perf_counter()
        # Every rank has the same number of full batches. Summing their batch
        # means gives the true epoch mean across the two data shards.
        epoch_totals = torch.zeros(3, device=args.device, dtype=torch.float64)
        for data in loader:
            batch = reshape(data, args.device, args.dtype, include_charges=True)
            frac = batch['frac_coords'].to(args.device, args.dtype)
            lengths = batch['lengths'].to(args.device, args.dtype)
            angles = batch['angles'].to(args.device, args.dtype)
            node_mask = batch['atom_mask'].to(args.device, args.dtype).unsqueeze(2)
            edge_mask = batch['edge_mask'].to(args.device, args.dtype)
            one_hot = batch['one_hot'][:, :, :one_hot_shape].to(args.device, args.dtype)
            charges = (batch['charges'] if args.include_charges else torch.zeros(0)).to(args.device, args.dtype)
            h = {'categorical': one_hot, 'integer': charges}
            optimizer.zero_grad(set_to_none=True)
            nll, reg, _, loss_dict = compute_loss_and_nll(
                args, model_ddp, nodes_dist, frac, h, lengths, angles,
                node_mask, edge_mask, None, property_label=None, bond_info=None)
            loss = nll + args.ode_regularization * reg
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite loss at epoch={epoch} step={steps}')
            epoch_totals[0] += loss.detach().mean()
            epoch_totals[1] += loss_dict['x_error'].detach().mean()
            epoch_totals[2] += 1
            loss.backward()
            if args.clip_grad:
                utils.gradient_clipping(model, gradnorm_queue)
                torch.nn.utils.clip_grad_value_(model.parameters(), 1.0)
            optimizer.step()
            if args.smoke_steps:
                signature = torch.stack([p.detach().sum() for p in model.parameters()])
                smallest = signature.clone()
                largest = signature.clone()
                dist.all_reduce(smallest, op=dist.ReduceOp.MIN)
                dist.all_reduce(largest, op=dist.ReduceOp.MAX)
                max_rank_diff = (largest - smallest).abs().max().item()
                if rank == 0:
                    print(f'ddp_parameter_max_rank_diff={max_rank_diff:.3e}', flush=True)
                if max_rank_diff > 1e-6:
                    raise RuntimeError('DDP parameters diverged across ranks')
            if ema is not None:
                ema.update_model_average(model_ema, model)
            steps += 1
            if rank == 0 and (steps == 1 or steps % args.n_report_steps == 0):
                print(f'epoch={epoch} step={steps} loss={loss.item():.6f} '
                      f'x_error={loss_dict["x_error"].mean().item():.6f}', flush=True)
            if args.smoke_steps and steps >= args.smoke_steps:
                break
        dist.all_reduce(epoch_totals, op=dist.ReduceOp.SUM)
        if rank == 0:
            count = epoch_totals[2].item()
            print(f'epoch={epoch} train_loss={epoch_totals[0].item()/count:.6f} '
                  f'train_x_error={epoch_totals[1].item()/count:.6f} '
                  f'steps={int(count / dist.get_world_size())} '
                  f'elapsed_s={time.perf_counter()-epoch_start:.1f}', flush=True)
        if args.smoke_steps:
            break
        if rank == 0:
            if (epoch + 1) % args.checkpoint_every == 0:
                checkpoint = {
                    'epoch': epoch, 'backbone': args.backbone,
                    'global_batch': args.batch_size * 2,
                    'model': model.state_dict(), 'ema': model_ema.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'gradnorm_queue': gradnorm_queue.items,
                }
                path = output_dir / f'checkpoint_epoch{epoch}.pt'
                torch.save(checkpoint, path)
                print(f'checkpoint={path}', flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
