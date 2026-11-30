from pathlib import Path

import torch

from bpe_tokenizer import BPETokenizer
from transformer import GPT

# device
device = torch.device(
    "cuda" if torch.cuda.is_available() 
    else "cpu"
)

print("Using device:", device)

# tokenizer
project_dir = Path(__file__).resolve().parent

tokenizer_path = project_dir / "tokenizer_files"

if not tokenizer_path.is_dir():
    raise FileNotFoundError(
        f"Tokenizer files not found at {tokenizer_path}. Run train.py to create them."
    )

tokenizer = BPETokenizer.load(tokenizer_path)

# load checkpoint
checkpoint_path = project_dir / "checkpoint.pt"

if not checkpoint_path.is_file():
    raise FileNotFoundError(
        f"Checkpoint not found at {checkpoint_path}. Run train.py to create it."
    )

checkpoint = torch.load(
    checkpoint_path,
    map_location=device
)

config = checkpoint["config"]

# recreate model
model = GPT(**config).to(device)


# load learned weights
model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

# prompt
print("enter prompt")
prompt = " ".join(input().split())

if not prompt:
    raise ValueError("Prompt cannot be empty")

unknown_chars = sorted(set(prompt) - tokenizer.stoi.keys())
if unknown_chars:
    raise ValueError(
        "Prompt contains characters outside the training vocabulary: "
        + ", ".join(repr(ch) for ch in unknown_chars)
    )

token_ids = tokenizer.encode(prompt)

token_ids = torch.tensor([token_ids], dtype=torch.long, device=device)

# generate
generated_ids = model.generate(token_ids, max_new_tokens=150)

# decode
generated_text = tokenizer.decode(generated_ids[0].tolist())

print("\nGenerated text:")
print(generated_text)
