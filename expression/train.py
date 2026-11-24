"""NB13: resumable, FP32 head-only / LoRA training. Run through torchrun."""
import argparse
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from io import StringIO
import json
import os
from pathlib import Path
import random
import signal
import time

# Load PyTorch first to avoid native library conflicts on Windows.
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd

from data_preparation._tables import sha256
from data_preparation.haplotypes import HaplotypeStore
from src import geuvadis_dataset as gd
from src.nb11_pairwise_model import PersonalExpressionHead, PersonalExpressionModel

from .core import (
    EpochPairDataset, advance_trace, capture_rng, evaluation_metrics, lr_multiplier,
    restore_rng, train_batches,
)
from .prepare_manifest import read_full400_manifest
from .validation import BEST_VALIDATION_FILE


INPUT_PATHS = {"manifest", "gene_manifest", "windows", "weights", "haplotypes_dir", "targets_dir",
               "haplotype_fingerprints"}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--gene-manifest", type=Path, required=True)
    p.add_argument("--windows", type=Path, required=True)
    p.add_argument("--haplotypes-dir", type=Path, required=True)
    p.add_argument("--haplotype-fingerprints", type=Path, help="Reuse a local HDF5 preflight on unchanged files.")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--mode", choices=["head", "lora"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation-seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--single-weight", type=float, default=0.01)
    p.add_argument("--pairs-per-gpu", type=int, default=1)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--max-updates", type=int, required=True)
    p.add_argument("--warmup-updates", type=int, default=200)
    p.add_argument("--validate-every", type=int, default=2000)
    p.add_argument("--checkpoint-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-batch-size", type=int, default=4)
    p.add_argument("--val-genes-per-group", type=int, default=0,
                   help="Smoke test only. 0 evaluates all validation genes.")
    p.add_argument("--stop-after", type=int,
                   help="Stop after this absolute update; does NOT change LR horizon.")
    p.add_argument("--max-session-minutes", type=float, default=0,
                   help="Checkpoint and exit between updates when reached. 0 disables.")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    for name in ("manifest", "gene_manifest", "windows", "haplotypes_dir", "weights", "output"):
        setattr(a, name, getattr(a, name).resolve())
    assert 0 < a.warmup_updates < a.max_updates
    assert min(a.pairs_per_gpu, a.accumulation, a.validate_every,
               a.checkpoint_every, a.log_every, a.val_batch_size) > 0
    assert a.lr > 0 and a.weight_decay >= 0 and a.single_weight >= 0
    if a.stop_after is not None:
        assert 0 < a.stop_after <= a.max_updates
    return a


def make_data(a, *, store):
    records = read_full400_manifest(a.manifest)
    for filename in records["sequence_file"].unique():
        store.open(filename)

    names = pd.read_csv(a.gene_manifest, sep="\t", dtype={"gene_id": str})
    names = names.set_index("gene_id", verify_integrity=True)["author_gene_name"]
    if not records["gene_id"].isin(names.index).all():
        raise ValueError("The gene manifest is missing Full400 genes.")
    common = dict(haplotype_dir=a.haplotypes_dir, gene_name_map=names.to_dict(), augment=False,
                  haplotype_store=store)
    base = gd.GeuvadisDataset(records, split="train", seed=a.seed, **common)
    training = EpochPairDataset(base, gd.apply_augmentation, a.seed)
    val_records = records.loc[records["split"].eq("val")].copy()
    if a.val_genes_per_group:
        chosen = (val_records[["group", "gene_id"]].drop_duplicates()
                  .sort_values(["group", "gene_id"]).groupby("group", sort=False)
                  .head(a.val_genes_per_group)["gene_id"])
        val_records = val_records[val_records["gene_id"].isin(chosen)]
    validation = gd.GeuvadisDataset(val_records, split="val", seed=a.validation_seed, **common)
    return training, validation


def make_model(a, device):
    if a.mode == "lora":
        from src.nb11_lora_model import build_lora_model
        return build_lora_model(a.weights, device, seed=a.seed)
    from alphagenome_pytorch import AlphaGenome
    from alphagenome_pytorch.config import DtypePolicy
    backbone = AlphaGenome.from_pretrained(
        a.weights, dtype_policy=DtypePolicy.full_float32(), device=device,
    )
    backbone.requires_grad_(False)
    torch.manual_seed(a.seed)
    head = PersonalExpressionHead(embedding_dim=3072, center_bins=10).to(device)
    return PersonalExpressionModel(backbone, head)


def atomic_save(obj, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def atomic_write_text(text, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temp, path)


def write_validation(output, prefix, validation):
    predictions = pd.read_csv(
        StringIO(validation["predictions"]), sep="\t", dtype=str, keep_default_na=False,
    )
    predictions["checkpoint_kind"] = prefix
    atomic_write_text(predictions.to_csv(sep="\t", index=False), output / f"{prefix}_val_predictions.tsv")
    atomic_write_text(validation["gene_metrics"], output / f"{prefix}_val_gene_metrics.tsv")


def mark_best_pending(output):
    atomic_write_text('{"status": "pending"}\n', output / BEST_VALIDATION_FILE)


def publish_best(output, checkpoint):
    best_path = output / "best.pt"
    atomic_save(checkpoint, best_path)
    write_validation(output, "best", checkpoint["validation"])
    config = checkpoint["config"]
    metadata = {
        "model": config["mode"],
        "update": checkpoint["update"],
        "checkpoint_sha256": sha256(best_path),
        "predictions_sha256": sha256(output / "best_val_predictions.tsv"),
        "training_inputs": {
            "manifest": config["manifest_sha256"],
            "weights": config.get("pretrained_weights_sha256"),
            "windows": config.get("windows_sha256"),
            "haplotypes": config.get("haplotypes_sha256"),
        },
    }
    atomic_write_text(json.dumps(metadata, indent=2) + "\n", output / BEST_VALIDATION_FILE)


def write_histories(output, history, train_history):
    for name, rows in (("validation", history), ("training", train_history)):
        atomic_write_text(
            pd.DataFrame(rows).to_csv(sep="\t", index=False),
            output / f"{name}_history.tsv",
        )


@contextmanager
def lock_run(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Could not lock training run {output}.") from error
        yield


def should_resume(a, rank, world):
    checkpoint = a.output / "last.pt"
    state = [None]
    if rank == 0:
        if checkpoint.is_file():
            state[0] = "resume" if a.resume else "existing"
        elif (a.output / "best.pt").exists():
            state[0] = "archive"
        elif a.resume and not (a.output / "config.json").is_file():
            state[0] = "missing"
        else:
            state[0] = "start"
    if world > 1:
        dist.broadcast_object_list(state, src=0)
    if state[0] == "existing":
        raise FileExistsError("Run exists; use --resume or a new output.")
    if state[0] == "archive":
        raise FileExistsError(f"Found a best checkpoint without last.pt in {a.output}. Use a new output.")
    if state[0] == "missing":
        raise FileNotFoundError(f"No training checkpoint or interrupted startup in {a.output}.")
    return state[0] == "resume"


def run_training(a, load_data, build_model, *, extra_sources=(), haplotype_store=None):
    local_rank, rank, world = (int(os.environ[k]) for k in ["LOCAL_RANK", "RANK", "WORLD_SIZE"])
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(hours=2))
    resume = should_resume(a, rank, world)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    training, validation = load_data(a)
    global_batch = world * a.pairs_per_gpu * a.accumulation
    assert len(training) % global_batch == 0
    raw = build_model(a, device)
    trainable = {n: p for n, p in raw.named_parameters() if p.requires_grad}
    if a.mode == "head":
        assert not any(p.requires_grad for p in raw.backbone.parameters())
    model = DDP(raw, device_ids=[local_rank] if device.type == "cuda" else None,
                broadcast_buffers=False)
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=a.lr, weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(step, a.warmup_updates, a.max_updates))

    excluded = {"resume", "stop_after", "max_session_minutes", "output"}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k not in excluded}
    windows_digest = haplotype_store.windows_digest if haplotype_store is not None else sha256(a.windows)
    config.update(world_size=world, global_batch_size=global_batch,
                  updates_per_anchor_epoch=len(training) // global_batch,
                  train_records=len(training), validation_records=len(validation),
                  dtype="float32", checkpoint_metric="val_all_pairs_mse",
                  manifest_sha256=sha256(a.manifest),
                  windows_sha256=windows_digest,
                  pretrained_weights_sha256=sha256(a.weights),
                  trainable_parameters={n: p.numel() for n, p in trainable.items()})
    if getattr(a, "gene_manifest", None) is not None:
        config["gene_manifest_sha256"] = sha256(a.gene_manifest)
    if haplotype_store is not None:
        config["haplotypes_sha256"] = dict(haplotype_store.digests)
        if world > 1:
            rank_digests = [None] * world
            dist.all_gather_object(rank_digests, config["haplotypes_sha256"])
            if any(digests != rank_digests[0] for digests in rank_digests):
                raise ValueError("Training processes see different Full400 HDF5 inputs.")
    here = Path(__file__).resolve().parent
    source_paths = [here / name for name in ("train.py", "core.py", "prepare_manifest.py", "validation.py")]
    source_paths.append(here.parent / "data_preparation" / "_tables.py")
    source_paths += [here.parent / "src" / name for name in (
        "geuvadis_dataset.py", "nb11_pairwise_model.py", "nb11_lora_model.py",
    )]
    config["source_sha256"] = {path.relative_to(here.parent).as_posix(): sha256(path)
                               for path in [*source_paths, *extra_sources]}

    completed, best, history, train_history = 0, float("inf"), [], []
    last_validation, best_checkpoint = None, None
    validation_pending = False
    window = torch.zeros(3, device=device, dtype=torch.float64)
    window_n, trace = 0, ""
    if resume:
        # Load only checkpoints created by this trainer in the user's run directory.
        checkpoint = torch.load(a.output / "last.pt", map_location="cpu", weights_only=False)
        saved = {key: value for key, value in checkpoint["config"].items() if key not in INPUT_PATHS}
        current = {key: value for key, value in config.items() if key not in INPUT_PATHS}
        if saved != current:
            raise ValueError("Resume configuration or input contents changed. Use a new run.")
        missing, unexpected = raw.load_state_dict(checkpoint["trainable_state_dict"], strict=False)
        assert not unexpected and not (set(missing) & set(trainable))
        buffers = dict(raw.named_buffers())
        for name, value in checkpoint["buffers"].items():
            buffers[name].copy_(value.to(device))
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        completed, best = checkpoint["update"], checkpoint["best_val_all_pairs_mse"]
        history, train_history = checkpoint["history"], checkpoint["train_history"]
        last_validation, best_checkpoint = checkpoint["last_validation"], checkpoint["best_checkpoint"]
        validation_pending = checkpoint["validation_pending"]
        state = checkpoint["rank_states"][rank]
        window.copy_(state["window"].to(device))
        window_n, trace = state["window_n"], state["sample_trace"]
        restore_rng(state["rng"], device)
        del checkpoint
    if rank == 0:
        a.output.mkdir(parents=True, exist_ok=True)
        atomic_write_text(json.dumps(config, indent=2), a.output / "config.json")
        if resume:
            mark_best_pending(a.output)
            publish_best(a.output, best_checkpoint)
            write_validation(a.output, "last", last_validation)
            write_histories(a.output, history, train_history)
        print(json.dumps({k: v for k, v in config.items() if k != "trainable_parameters"}, indent=2), flush=True)
        print(f"Trainable parameters: {sum(p.numel() for p in trainable.values()):,}", flush=True)
        print(f"Starting at update {completed}; device={device}", flush=True)
    dist.barrier()

    stop_requested = False
    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    start = time.perf_counter()
    limit = min(a.max_updates, a.stop_after or a.max_updates)
    iterator = train_batches(training, completed, a.pairs_per_gpu, a.accumulation, rank, world, a.seed)
    val_loader = DataLoader(validation, batch_size=a.val_batch_size, shuffle=False,
                            num_workers=0, pin_memory=device.type == "cuda",
                            generator=torch.Generator().manual_seed(a.validation_seed)) if rank == 0 else None

    def save(update, is_best=False, validated=False, validation_pending=False):
        nonlocal best_checkpoint
        if haplotype_store is not None:
            haplotype_store.verify_unchanged(haplotype_store.digests)
        state = dict(rng=capture_rng(device), window=window.cpu().clone(),
                     window_n=window_n, sample_trace=trace)
        states = [None] * world
        dist.all_gather_object(states, state)
        if rank == 0:
            payload = dict(update=update, best_val_all_pairs_mse=best, config=config,
                           trainable_state_dict={n: p.detach().cpu().clone() for n, p in trainable.items()},
                           buffers={n: b.detach().cpu().clone() for n, b in raw.named_buffers()},
                           optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                           rank_states=states, history=history, train_history=train_history)
            if is_best:
                best_checkpoint = {
                    key: payload[key] for key in (
                        "update", "best_val_all_pairs_mse", "config", "trainable_state_dict", "buffers",
                    )
                }
                best_checkpoint["validation"] = last_validation
                mark_best_pending(a.output)
            # last.pt commits both the training state and the best validation snapshot.
            payload.update(
                last_validation=last_validation, best_checkpoint=best_checkpoint,
                validation_pending=validation_pending,
            )
            atomic_save(payload, a.output / "last.pt")
            if is_best:
                publish_best(a.output, best_checkpoint)
            if validated:
                write_validation(a.output, "last", last_validation)
            write_histories(a.output, history, train_history)
        dist.barrier()

    def validate(update):
        nonlocal best, last_validation
        dist.barrier()
        is_best = False
        if rank == 0:
            before = time.perf_counter()
            raw.eval()
            pred = []
            with torch.inference_mode():
                for batch in val_loader:
                    pred.append(raw(batch["seq"].to(device, non_blocking=True)).cpu().numpy())
            result, predictions, genes = evaluation_metrics(
                validation.records, np.concatenate(pred), a.single_weight, a.validation_seed)
            result.update(update=update, anchor_epochs=update * global_batch / len(training),
                          validation_seconds=time.perf_counter() - before,
                          session_minutes=(time.perf_counter() - start) / 60)
            history.append(result)
            is_best = result["val_all_pairs_mse"] < best
            if is_best:
                best = result["val_all_pairs_mse"]
            last_validation = {
                "predictions": predictions.assign(model=a.mode, checkpoint_update=update).to_csv(
                    sep="\t", index=False,
                ),
                "gene_metrics": genes.to_csv(sep="\t", index=False),
            }
            print("Validation:", json.dumps(result), flush=True)
        # All ranks participate; only rank zero writes the checkpoints.
        save(update, is_best, validated=True)
        model.train()
        raw.backbone.eval()

    if not resume:
        validate(0)
    elif validation_pending:
        validate(completed)
    model.train()
    raw.backbone.eval()
    train_start, train_updates = time.perf_counter(), 0
    for update in range(completed + 1, limit + 1):
        optimizer.zero_grad(set_to_none=True)
        for micro in range(a.accumulation):
            batch = next(iterator)
            trace = advance_trace(trace, batch, update, micro)
            with nullcontext() if micro == a.accumulation - 1 else model.no_sync():
                seq = torch.cat([batch["seq1"], batch["seq2"]]).to(device, non_blocking=True)
                z1 = batch["z1"].to(device, dtype=torch.float32, non_blocking=True)
                z2 = batch["z2"].to(device, dtype=torch.float32, non_blocking=True)
                p1, p2 = model(seq).chunk(2)
                pair = F.mse_loss(p1 - p2, z1 - z2)
                single = (F.mse_loss(p1, z1) + F.mse_loss(p2, z2)) / 2
                total = pair + a.single_weight * single
                (total / a.accumulation).backward()
            window += torch.stack([pair, single, total]).detach().double() / a.accumulation
        if update <= 2:
            norms = {}
            for label, prefix in [("head", "head."), ("backbone", "backbone.")]:
                grads = [p.grad.detach().float().norm() for n, p in trainable.items()
                         if n.startswith(prefix) and p.grad is not None]
                norms[label + "_grad_norm"] = float(torch.stack(grads).norm()) if grads else 0.0
            assert all(np.isfinite(v) for v in norms.values()), "Nonfinite gradients."
            assert norms["head_grad_norm"] > 0
            if a.mode == "lora":
                assert norms["backbone_grad_norm"] > 0
            if rank == 0:
                print("Gradient check:", json.dumps(dict(update=update, **norms)), flush=True)
        optimizer.step()
        scheduler.step()
        window_n += 1
        train_updates += 1

        if update % a.log_every == 0:
            sums = window.clone()
            dist.all_reduce(sums)
            if rank == 0:
                values = (sums / (window_n * world)).tolist()
                row = dict(update=update, train_pairwise_mse=values[0],
                           train_single_mse=values[1], train_total_loss=values[2],
                           lr_next=optimizer.param_groups[0]["lr"],
                           seconds_per_update=(time.perf_counter() - train_start) / train_updates,
                           peak_gpu_gb=torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0)
                train_history.append(row)
                print("Train:", json.dumps(row), flush=True)
            window.zero_()
            window_n = 0
            train_start, train_updates = time.perf_counter(), 0

        stop = stop_requested or (a.max_session_minutes > 0 and
                                  (time.perf_counter() - start) / 60 >= a.max_session_minutes)
        flag = torch.tensor(int(stop), device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        stop = bool(flag.item())
        validation_due = update % a.validate_every == 0 or update == a.max_updates
        if validation_due and not stop:
            before = time.perf_counter()
            validate(update)
            train_start += time.perf_counter() - before
        elif stop or update == limit or update % a.checkpoint_every == 0:
            save(update, validation_pending=validation_due)
        completed = update
        if stop:
            break
    if rank == 0:
        print(f"Session finished at update {completed}/{a.max_updates}. Results: {a.output}", flush=True)
    dist.destroy_process_group()


def main():
    args = arguments()
    lock = lock_run(args.output) if os.environ.get("RANK") == "0" else nullcontext()
    store_source = Path(__file__).resolve().parents[1] / "data_preparation" / "haplotypes.py"
    with lock, HaplotypeStore(args.haplotypes_dir, sha256(args.windows),
                             fingerprints_path=getattr(args, "haplotype_fingerprints", None)) as store:
        run_training(args, lambda a: make_data(a, store=store), make_model,
                     extra_sources=(store_source,), haplotype_store=store)


if __name__ == "__main__":
    main()
