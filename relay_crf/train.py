"""Train Relay CRF from a memory-mapped tensor of token sequences."""

import argparse
import json
import os
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from . import DuoConfig, RelayCRF


class TrainingModel(nn.Module):
    """Run the training loss through DDP's forward entry point."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        return self.model.training_loss(batch)


def load_dataset(path):
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if isinstance(data, torch.Tensor):
        data = {"input_ids": data}
    tokens = data["input_ids"]
    if tokens.ndim != 2 or tokens.shape[1] == 0 or tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must be an int32 or int64 tensor of shape [rows, length]")
    mask = data.get("attention_mask")
    if mask is None:
        return TensorDataset(tokens)
    if mask.shape != tokens.shape:
        raise ValueError("attention_mask must have the same shape as input_ids")
    return TensorDataset(tokens, mask)


def iter_batches(loader, sampler, start_batch):
    epoch, offset = divmod(start_batch, len(loader))
    while True:
        sampler.set_epoch(epoch)
        yield from islice(loader, offset, None)
        epoch += 1
        offset = 0


def save_checkpoint(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp_path = Path(file.name)
    try:
        torch.save(state, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_backbone(model, path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    backbone = {
        name.removeprefix("backbone."): tensor
        for name, tensor in state.items()
        if name.startswith("backbone.")
    }
    model.backbone.load_state_dict(backbone or state)


def train(args, device, rank, world_size):
    dataset = load_dataset(args.data)
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, seed=args.seed, drop_last=True
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        drop_last=True,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed),
    )
    if len(loader) == 0:
        raise ValueError("the dataset must contain at least batch-size × world-size rows")

    run_settings = {
        "data": str(args.data.resolve()),
        "data_shape": tuple(dataset.tensors[0].shape),
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "seed": args.seed,
        "world_size": world_size,
    }
    model_config = {"vocab_size": 50_258}
    if args.model_config:
        model_config.update(json.loads(args.model_config.read_text()))
    checkpoint = None
    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.output, weights_only=True, map_location="cpu", mmap=True)
        if checkpoint["run_settings"] != run_settings:
            raise ValueError("resume requires the same dataset, batch settings, seed and rank count")
        if args.model_config and checkpoint["model_config"] != model_config:
            raise ValueError("resume requires the same model config")
        model_config = checkpoint["model_config"]
        start_step = checkpoint["step"]
    if start_step >= args.steps:
        if rank == 0:
            print(f"Already completed {start_step} optimizer steps.", flush=True)
        return

    torch.manual_seed(args.seed)
    config = {**model_config, "duo": DuoConfig(**model_config.get("duo", {}))}
    model = RelayCRF(**config)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
    elif args.init_backbone:
        load_backbone(model, args.init_backbone)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        del checkpoint

    runner = TrainingModel(model)
    if world_size > 1:
        device_ids = [device.index] if device.type == "cuda" else None
        runner = DistributedDataParallel(runner, device_ids=device_ids)
    batches = iter_batches(loader, sampler, start_step * args.accumulation_steps)
    for step in range(start_step + 1, args.steps + 1):
        # A resumed step recovers its data order, corruption and dropout seed.
        torch.manual_seed(args.seed + step * world_size + rank)
        optimizer.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), device=device)
        for micro_step in range(args.accumulation_steps):
            batch = {
                name: tensor.to(device, non_blocking=True)
                for name, tensor in zip(("input_ids", "attention_mask"), next(batches))
            }
            batch["input_ids"] = batch["input_ids"].long()
            last_micro_step = micro_step + 1 == args.accumulation_steps
            with runner.no_sync() if world_size > 1 and not last_micro_step else nullcontext():
                loss = runner(batch) / args.accumulation_steps
                loss.backward()
            step_loss += loss.detach()
        optimizer.step()

        if step == start_step + 1 or step % args.log_every == 0 or step == args.steps:
            if world_size > 1:
                dist.reduce(step_loss, dst=0)
            if rank == 0:
                print(f"step {step}/{args.steps}  loss {step_loss.item() / world_size:.4f}", flush=True)
        if rank == 0 and (step % args.save_every == 0 or step == args.steps):
            save_checkpoint(args.output, {
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "model_config": model_config,
                "run_settings": run_settings,
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="torch.save file of token sequences")
    parser.add_argument("--output", required=True, type=Path, help="path for the latest checkpoint")
    parser.add_argument("--steps", required=True, type=int, help="total optimizer steps, including any resumed steps")
    parser.add_argument("--batch-size", type=int, default=1, help="examples per rank per microbatch")
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4, help="initial AdamW learning rate")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=1000, help="checkpoint interval in optimizer steps")
    parser.add_argument("--log-every", type=int, default=10, help="loss logging interval in optimizer steps")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model-config", type=Path, help="JSON overrides for RelayCRF and its nested duo config")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--init-backbone", type=Path, help="initialize DUO weights from a state dict")
    initialization.add_argument("--resume", action="store_true", help="resume optimizer and model from --output")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.accumulation_steps, args.save_every, args.log_every) < 1:
        parser.error("step counts and batch size must be positive")
    if args.output.exists() and not args.resume:
        parser.error("--output already exists; pass --resume or choose a new path")

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    try:
        train(args, device, rank, world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
