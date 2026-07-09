"""Generate text from a trained GPT checkpoint.

Usage:
    python generate.py --checkpoint checkpoints/best_model.pt --prompt "ROMEO:" --max_new_tokens 300
"""

import argparse

import torch

from gpt.data import CharTokenizer
from gpt.model import GPT


def parse_args():
    p = argparse.ArgumentParser(description="Sample text from a trained GPT")
    p.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    p.add_argument("--tokenizer", type=str, default="checkpoints/tokenizer.json")
    p.add_argument("--prompt", type=str, default="\n")
    p.add_argument("--max_new_tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    tokenizer = CharTokenizer.load(args.tokenizer)
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)

    model = GPT(checkpoint["config"]).to(args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded checkpoint from iter {checkpoint['iter']} (val loss {checkpoint['val_loss']:.4f})")

    idx = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=args.device)
    out = model.generate(
        idx, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k
    )
    print("-" * 60)
    print(tokenizer.decode(out[0].tolist()))
    print("-" * 60)


if __name__ == "__main__":
    main()
