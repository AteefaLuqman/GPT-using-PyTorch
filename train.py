"""Train the from-scratch GPT on Tiny Shakespeare (character-level).

Usage:
    python train.py --preset small --max_iters 5000
    python train.py --preset nano --max_iters 500 --device cpu   # quick CPU smoke test
"""

import argparse
import time
from pathlib import Path

import torch

from gpt.config import get_config
from gpt.data import load_dataset, get_batch
from gpt.model import GPT


def parse_args():
    p = argparse.ArgumentParser(description="Train a from-scratch GPT on Tiny Shakespeare")
    p.add_argument("--data_path", type=str, default="data/tinyshakespeare.txt")
    p.add_argument("--preset", type=str, default="small", choices=["pico", "nano", "small", "medium"])
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_iters", type=int, default=5000)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out_dir", type=str, default="checkpoints")
    return p.parse_args()


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, eval_iters, device):
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(it, warmup_iters, max_iters, base_lr):
    """Linear warmup then cosine decay to 10% of base_lr, standard GPT-2 schedule."""
    if it < warmup_iters:
        return base_lr * (it + 1) / warmup_iters
    if it > max_iters:
        return base_lr * 0.1
    decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + torch.cos(torch.tensor(decay_ratio * 3.141592653589793)).item())
    return base_lr * 0.1 + coeff * (base_lr - base_lr * 0.1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    train_data, val_data, tokenizer = load_dataset(args.data_path)
    tokenizer.save(f"{args.out_dir}/tokenizer.json")
    print(f"Vocab size: {tokenizer.vocab_size}")
    print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,}")

    config = get_config(args.preset, vocab_size=tokenizer.vocab_size)
    model = GPT(config).to(args.device)
    print(f"Model preset: {args.preset} | Params (non-embedding): {model.num_params():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    best_val_loss = float("inf")
    t0 = time.time()

    for it in range(args.max_iters + 1):
        lr = get_lr(it, args.warmup_iters, args.max_iters, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if it % args.eval_interval == 0 or it == args.max_iters:
            losses = estimate_loss(
                model, train_data, val_data, config.block_size, args.batch_size,
                args.eval_iters, args.device,
            )
            elapsed = time.time() - t0
            print(
                f"iter {it:5d} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | lr {lr:.2e} | {elapsed:.1f}s"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                torch.save(
                    {"model_state_dict": model.state_dict(), "config": config, "iter": it,
                     "val_loss": best_val_loss},
                    f"{args.out_dir}/best_model.pt",
                )

        x, y = get_batch(train_data, config.block_size, args.batch_size, args.device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    print(f"Training complete. Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoint saved to {args.out_dir}/best_model.pt")


if __name__ == "__main__":
    main()
