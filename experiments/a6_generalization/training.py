"""Small single-GPU A6 loop. Local and cluster runs call exactly this function."""

from dataclasses import asdict
from pathlib import Path
import json
import math
import os
from uuid import uuid4
import numpy as np
import torch
from torch.nn import functional as F
from optimizers import build_masked_weight_decay_parameter_groups
from . import models, optimizers
from .common import data


def autocast(device):
    device = torch.device(device)
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')


def nll(logits, ids):
    return F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)
    )


@torch.no_grad()
def evaluate(model, rows, batch=8, device='cuda', predictions=None):
    model.eval()
    losses = []
    for start in range(0, len(rows), batch):
        ids = torch.as_tensor(
            np.array(rows[start : start + batch]), dtype=torch.long, device=device
        )
        with autocast(device):
            logits = model(ids).float()
        chunk = (
            F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                ids[:, 1:].reshape(-1),
                reduction='none',
            )
            .reshape(len(ids), -1)
            .mean(1)
        )
        if not torch.isfinite(chunk).all():
            raise FloatingPointError('Nonfinite validation loss')
        losses.extend(chunk.cpu().tolist())
        if predictions is not None:
            predictions[start : start + len(ids)] = logits[:, :-1].cpu().numpy()
    return float(np.mean(losses))


def save_progress(path, config, step, model, optimizer, history):
    state = dict(
        config=asdict(config),
        step=step,
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        history=history,
        rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    )
    partial = path.with_name(path.name + '.partial')
    torch.save(state, partial)
    os.replace(partial, path)


def load_progress(path, config, model, optimizer):
    """Restore an interrupted run in place; returns (completed steps, history)."""
    if not path.exists():
        return 0, []
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state['config'] != asdict(config):
        raise ValueError(f'{path} is from a different recipe; choose a new run name.')
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['rng'])
    if state['cuda_rng'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state['cuda_rng'])
    print(f"Resuming {config.name} after step {state['step']}", flush=True)
    return state['step'], state['history']


def start_wandb(config, output):
    import wandb
    from utils import WANDB_ENTITY, WANDB_PROJECT

    id_file = output / 'wandb_id.txt'  # A resumed run continues the same W&B run.
    if not id_file.exists():
        id_file.write_text(uuid4().hex[:8])
    return wandb.init(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=f'a6-{config.name}',
        id=id_file.read_text(),
        resume='allow',
        config=asdict(config),
        tags=['a6'],
    )


def train(config, *, root=None, output=None, device='cuda', wandb_online=False):
    c = config
    if c.schedule not in ('linear', 'constant') or c.epochs < 1 or c.batch < 1 or c.micro_batch < 1:
        raise ValueError('Use linear/constant schedules, positive epochs and batch sizes.')
    train_rows, val = data(c, root)
    torch.set_num_threads(4)
    model = models.build(c, root).to(device)
    optimizer = optimizers.build(model, c)
    rates = [g['lr'] for g in optimizer.param_groups]
    decay = build_masked_weight_decay_parameter_groups(model, c.wd)[0]['params']
    initial = (
        {id(p): p.detach().clone() for p in decay}
        if c.adaptation == 'toward_initialization'
        else {}
    )
    order = np.random.default_rng(c.data_seed).permutation(len(train_rows))
    per_epoch = math.ceil(len(train_rows) / c.batch)
    total = per_epoch * c.epochs
    warmup = min(math.ceil(4800 / c.batch), total - 1)
    if output is None:
        from utils import MODEL_DIR

        output = Path(MODEL_DIR) / 'a6' / c.name
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'model.pt').exists():
        raise FileExistsError('Choose a new run name/output directory.')
    progress = output / 'latest.pt'
    start_step, history = load_progress(progress, c, model, optimizer)
    wandb_run = start_wandb(c, output) if wandb_online else None
    for step in range(start_step, total):
        # Native schedule semantics: step0 LR0, common 4,800-sequence warmup.
        if warmup and step < warmup:
            multiplier = step / warmup
        elif c.schedule == 'constant':
            multiplier = 1.0
        else:
            multiplier = max(0.0, (total - step) / (total - warmup))
        for g, rate in zip(optimizer.param_groups, rates):
            g['lr'] = rate * multiplier
        start = (step % per_epoch) * c.batch
        rows = train_rows[order[start : start + c.batch]]
        model.train()

        def backward():
            for offset in range(0, len(rows), c.micro_batch):
                ids = torch.as_tensor(
                    np.array(rows[offset : offset + c.micro_batch]), dtype=torch.long, device=device
                )
                with autocast(device):
                    logits = model(ids)
                    loss = nll(logits, ids)
                    if hasattr(model, 'auxiliary_loss'):
                        loss = loss + model.auxiliary_loss()
                    loss = loss * len(ids) / len(rows)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                loss.backward()

        optimizer.zero_grad(set_to_none=True)
        rng = (
            torch.cuda.get_rng_state() if str(device).startswith('cuda') else torch.get_rng_state()
        )
        backward()
        if c.optimizer == 'sam':
            ps = [p for p in model.parameters() if p.grad is not None]
            norm = torch.stack([p.grad.float().norm() for p in ps]).norm()
            saved = [p.detach().clone() for p in ps]
            with torch.no_grad():
                for p in ps:
                    p.add_(p.grad, alpha=float(c.rho / (norm + 1e-12)))
            optimizer.zero_grad(set_to_none=True)
            if str(device).startswith('cuda'):
                torch.cuda.set_rng_state(rng)
            else:
                torch.set_rng_state(rng)
            try:
                backward()
            finally:
                with torch.no_grad():
                    for p, value in zip(ps, saved):
                        p.copy_(value)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if initial:
            with torch.no_grad():
                for p in decay:
                    p.add_(p - initial[id(p)], alpha=-optimizer.param_groups[0]['lr'] * c.wd)
        optimizer.step()
        if hasattr(model, 'finish_step'):
            model.finish_step()
        if (step + 1) % max(1, total // 16) == 0 or step + 1 == total:
            point = dict(
                step=step + 1,
                epochs=(step + 1) / per_epoch,
                validation_nll=evaluate(model, val, device=device),
            )
            history.append(point)
            (output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
            print(point, flush=True)
            if wandb_run is not None:
                wandb_run.log(
                    dict(
                        optimizer_step=step,
                        val_loss=point['validation_nll'],
                        epochs=point['epochs'],
                        learning_rate=optimizer.param_groups[0]['lr'],
                    )
                )
            save_progress(progress, c, step + 1, model, optimizer, history)
    torch.save(dict(model=model.cpu().state_dict(), config=asdict(c)), output / 'model.pt')
    (output / 'config.json').write_text(json.dumps(asdict(c), indent=2) + '\n')
    progress.unlink(missing_ok=True)
    if wandb_run is not None:
        wandb_run.finish()
    return history


def run(config):
    """Cluster worker."""
    from utils import MODEL_DIR

    output = Path(MODEL_DIR) / 'a6' / config.name
    if (output / 'model.pt').exists():
        print(f'{output} is already trained; use a new run name to train again.')
        return json.loads((output / 'history.json').read_text())
    return train(config, output=output, wandb_online=True)


def launch(config, gpu=None):
    from cluster.launch import check_wandb_entity, launch as launch_on_cluster

    check_wandb_entity()
    return launch_on_cluster(
        [('experiments.a6_generalization.training:run', (config,), {})],
        name=f'a6-{config.name}',
        gpu=gpu,
        wandb=True,
    )
