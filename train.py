import math
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from attention import causal_mask
from bpe_tokenizer import BPETokenizer
from dataset import StreamingLanguageModelDataset
from transformer import GPT


def compute_loss(model, x, y):
    mask = causal_mask(x.size(1), device=x.device)
    logits, _ = model(x, mask=mask)
    B, T, V = logits.shape
    return F.cross_entropy(logits.reshape(B * T, V), y.reshape(B * T))


def get_lr(current_step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float = 1e-5) -> float:
    """Computes learning rate with linear warmup and cosine decay."""
    if current_step < warmup_steps:
        return max_lr * float(current_step + 1) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def get_or_train_tokenizer(data_path: Path, tokenizer_path: Path, vocab_size: int = 256, sample_bytes: int = 2 * 1024 * 1024):
    """Loads saved tokenizer if available; otherwise trains on a sample from disk."""
    if tokenizer_path.is_dir() and (tokenizer_path / "vocab.json").is_file():
        print(f"[Tokenizer] Loading existing tokenizer from {tokenizer_path}")
        return BPETokenizer.load(tokenizer_path)

    print(f"[Tokenizer] Training tokenizer on sample from {data_path} (vocab_size={vocab_size})...")
    with open(data_path, "r", encoding="utf-8", errors="ignore") as f:
        sample_text = f.read(sample_bytes)

    sample_text = " ".join(sample_text.split())
    tokenizer = BPETokenizer(vocab_size=vocab_size)
    tokenizer.train(sample_text)
    tokenizer.save(tokenizer_path)
    print(f"[Tokenizer] Saved new tokenizer to {tokenizer_path}")
    return tokenizer


def main():
    # -------------------------------------------------------------------------
    # Optimal Configuration for RTX 3050 6GB Laptop GPU + 2+ GB Dataset
    # -------------------------------------------------------------------------
    data_path = Path("data.txt")
    tokenizer_path = Path("tokenizer_files")
    checkpoint_path = Path("checkpoint.pt")
    final_model_path = Path("mini_gpt.pt")

    # Architecture Settings (Sweet-Spot 6.5M parameter GPT for 6GB VRAM)
    max_seq_len = 128             # Context window (128 tokens ~ 1 full story/paragraph)
    d_model = 256                 # Embedding / hidden dimension (standard head_dim = 32)
    num_heads = 8                 # 8 attention heads (256 // 8 = 32 per head)
    d_ff = 1024                   # 4x d_model feed-forward dimension (GPT standard)
    num_layers = 8                # 8 Transformer blocks

    # Mini-batch & Gradient Accumulation Settings
    micro_batch_size = 32         # Mini-batch size per forward/backward pass
    gradient_accumulation_steps = 4  # Accumulate 4 micro-batches before stepping optimizer
    effective_batch_size = micro_batch_size * gradient_accumulation_steps  # 128 sequences = 16,384 tokens/step

    # Optimization & Training Schedule
    learning_rate = 5e-4          # Peak learning rate
    min_learning_rate = 1e-5      # Minimum cosine decay learning rate
    weight_decay = 0.01           # Regularization to prevent overfitting
    clip_grad_norm = 1.0          # Prevent exploding gradients
    epochs = 20                   # Training epochs
    steps_per_epoch = 250         # Micro-batch steps per epoch (~1M tokens/epoch)
    val_steps = 40                # Micro-batch steps for validation
    val_split = 0.2               # 20% held out for evaluation
    warmup_steps = 150            # Linear warmup steps
    early_stopping_patience = 5   # Early stopping patience
    shuffle_buffer_size = 2000    # Streaming shuffle reservoir buffer
    checkpoint_interval = 500     # Save after every 500 optimizer updates

    # -------------------------------------------------------------------------
    # Device Setup (CUDA with Automatic Mixed Precision)
    # -------------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    print("=" * 70)
    print("Mini-GPT Training Configuration")
    print("=" * 70)
    print(f"Device: {device}")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        total_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU Model: {gpu_name} ({total_vram:.2f} GB VRAM)")
        print("Mixed Precision (AMP): Enabled (FP16 Tensor Cores)")
    else:
        print("[WARNING] Running on CPU. For 10x-30x faster training, run using .venv\\Scripts\\python.exe")

    print(f"Architecture: d_model={d_model}, heads={num_heads}, d_ff={d_ff}, layers={num_layers}, seq_len={max_seq_len}")
    print(f"Batching: micro_batch={micro_batch_size}, accum_steps={gradient_accumulation_steps} -> effective_batch={effective_batch_size} sequences ({effective_batch_size * max_seq_len:,} tokens/step)")
    print(f"Schedule: {epochs} epochs x {steps_per_epoch} steps = {epochs * steps_per_epoch:,} total steps")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # Tokenizer & Streaming Dataset
    # -------------------------------------------------------------------------
    if not data_path.is_file():
        raise FileNotFoundError(f"Data file not found at {data_path.resolve()}")

    tokenizer = get_or_train_tokenizer(data_path, tokenizer_path, vocab_size=256)
    vocab_size = tokenizer.vocab_size_actual

    file_size_mb = data_path.stat().st_size / (1024 * 1024)
    print(f"[Dataset] Streaming {file_size_mb:.1f} MB text from disk ({data_path.name})...")

    train_dataset, val_dataset = StreamingLanguageModelDataset.create_train_val_datasets(
        file_path=data_path,
        tokenizer=tokenizer,
        seq_len=max_seq_len,
        val_split=val_split,
        shuffle_buffer_size=shuffle_buffer_size,
        infinite_train=True,
    )

    # pin_memory speeds up CPU-to-GPU memory copies
    pin_mem = (device.type == "cuda")
    train_loader = DataLoader(train_dataset, batch_size=micro_batch_size, pin_memory=pin_mem)
    val_loader = DataLoader(val_dataset, batch_size=micro_batch_size, pin_memory=pin_mem)

    # -------------------------------------------------------------------------
    # Model & Optimizer Initialization
    # -------------------------------------------------------------------------
    model = GPT(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        num_layers=num_layers,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Total Trainable Parameters: {total_params / 1e6:.2f}M ({total_params:,})")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # -------------------------------------------------------------------------
    # Checkpoint Handling (With Architecture Compatibility Check)
    # -------------------------------------------------------------------------
    start_epoch = 0
    start_step = 0
    global_step = 0
    optimizer_step = 0
    best_val_loss = float("inf")
    best_train_loss = None
    best_epoch = -1
    best_model_state = None
    best_optimizer_state = None

    current_config = {
        "vocab_size": vocab_size,
        "max_seq_len": max_seq_len,
        "d_model": d_model,
        "num_heads": num_heads,
        "d_ff": d_ff,
        "num_layers": num_layers,
    }

    def save_checkpoint(epoch, step_in_epoch):
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "step_in_epoch": step_in_epoch,
            "global_step": global_step,
            "optimizer_step": optimizer_step,
            "best_epoch": best_epoch,
            "training_loss": best_train_loss,
            "validation_loss": best_val_loss,
            "best_model_state": best_model_state,
            "config": current_config,
            "training_config": {
                "micro_batch_size": micro_batch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "effective_batch_size": effective_batch_size,
                "learning_rate": learning_rate,
                "clip_grad_norm": clip_grad_norm,
            },
        }
        torch.save(checkpoint, checkpoint_path)

    if checkpoint_path.is_file():
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            ckpt_config = checkpoint.get("config", {})

            # Check if architecture matches
            if ckpt_config == current_config:
                print(f"[Checkpoint] Resuming from compatible checkpoint {checkpoint_path}...")
                model.load_state_dict(checkpoint["model_state_dict"])
                if "optimizer_state_dict" in checkpoint:
                    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                if "scaler_state_dict" in checkpoint:
                    scaler.load_state_dict(checkpoint["scaler_state_dict"])
                start_epoch = checkpoint.get("epoch", 0)
                start_step = checkpoint.get("step_in_epoch", 0)
                best_epoch = checkpoint.get("best_epoch", start_epoch - 1)
                best_val_loss = checkpoint.get("validation_loss", float("inf"))
                best_train_loss = checkpoint.get("training_loss")
                best_model_state = checkpoint.get("best_model_state", deepcopy(model.state_dict()))
                best_optimizer_state = deepcopy(optimizer.state_dict())
                global_step = checkpoint.get("global_step", start_epoch * steps_per_epoch + start_step)
                optimizer_step = checkpoint.get("optimizer_step", global_step // gradient_accumulation_steps)
                print(f"[Checkpoint] Loaded epoch {start_epoch + 1}, step {start_step} (Best Val Loss: {best_val_loss:.4f})")
            else:
                print("[Checkpoint] Previous checkpoint has a different architecture:")
                print(f"             Saved:   {ckpt_config}")
                print(f"             Current: {current_config}")
                print("             Starting fresh training for new optimal configuration.")
        except Exception as e:
            print(f"[Checkpoint] Could not load existing checkpoint ({e}). Starting fresh.")

    if start_epoch >= epochs:
        print(f"Training already completed ({start_epoch}/{epochs} epochs).")
        return

    # -------------------------------------------------------------------------
    # Training Loop
    # -------------------------------------------------------------------------
    total_steps = epochs * steps_per_epoch
    train_iter = iter(train_loader)
    epochs_without_improvement = 0

    print("\nStarting training loop...")
    for epoch in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad()

        epoch_start_time = time.time()
        running_train_loss = 0.0
        accumulated_loss = 0.0
        epoch_optimizer_steps = 0
        first_step = start_step if epoch == start_epoch else 0

        for step in range(first_step, steps_per_epoch):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # Dynamic learning rate update (Warmup + Cosine Decay)
            current_lr = get_lr(global_step, total_steps, warmup_steps, learning_rate, min_learning_rate)
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            # Forward pass with Mixed Precision
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = compute_loss(model, x, y)
                loss_scaled = loss / gradient_accumulation_steps

            # Backward pass with gradient scaling
            scaler.scale(loss_scaled).backward()

            loss_val = loss.item()
            running_train_loss += loss_val
            accumulated_loss += loss_val
            global_step += 1

            # Optimizer Step at Accumulation Boundary
            if (step + 1) % gradient_accumulation_steps == 0:
                if clip_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                epoch_optimizer_steps += 1
                optimizer_step += 1

                if optimizer_step % checkpoint_interval == 0:
                    checkpoint_epoch = epoch
                    checkpoint_step = step + 1

                    if checkpoint_step == steps_per_epoch:
                        checkpoint_epoch += 1
                        checkpoint_step = 0

                    save_checkpoint(checkpoint_epoch, checkpoint_step)
                    print(f"[*] Checkpoint saved at optimizer step {optimizer_step}")

                # Progress logging
                if epoch_optimizer_steps % 10 == 0 or (step + 1) == steps_per_epoch:
                    avg_micro_loss = accumulated_loss / gradient_accumulation_steps
                    accumulated_loss = 0.0
                    tokens_per_sec = (micro_batch_size * max_seq_len * (step + 1)) / max(0.1, time.time() - epoch_start_time)
                    print(
                        f"Epoch [{epoch + 1:02d}/{epochs:02d}] | "
                        f"Step [{step + 1:04d}/{steps_per_epoch:04d}] | "
                        f"Opt Step: {optimizer_step:04d} | "
                        f"Loss: {loss_val:.4f} | "
                        f"LR: {current_lr:.2e} | "
                        f"Speed: {tokens_per_sec:.0f} tok/s"
                    )

        # Handle leftover gradients at the end of epoch
        if steps_per_epoch % gradient_accumulation_steps != 0:
            if clip_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            epoch_optimizer_steps += 1
            optimizer_step += 1

            if optimizer_step % checkpoint_interval == 0:
                save_checkpoint(epoch + 1, 0)
                print(f"[*] Checkpoint saved at optimizer step {optimizer_step}")

        avg_train_loss = running_train_loss / steps_per_epoch
        epoch_time = time.time() - epoch_start_time

        # -------------------------------------------------------------------------
        # Validation Loop (Streamed)
        # -------------------------------------------------------------------------
        model.eval()
        val_loss = 0.0
        val_iter = iter(val_loader)
        val_batches_counted = 0

        with torch.no_grad():
            for _ in range(val_steps):
                try:
                    x, y = next(val_iter)
                except StopIteration:
                    break
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    batch_loss = compute_loss(model, x, y)

                val_loss += batch_loss.item()
                val_batches_counted += 1

        avg_val_loss = val_loss / max(1, val_batches_counted)

        print("-" * 70)
        print(
            f"Epoch {epoch + 1:02d}/{epochs:02d} Summary | "
            f"Time: {epoch_time:.1f}s | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f}"
        )
        print("-" * 70)

        # -------------------------------------------------------------------------
        # Model Checkpoint & Early Stopping
        # -------------------------------------------------------------------------
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_train_loss = avg_train_loss
            best_epoch = epoch
            best_model_state = deepcopy(model.state_dict())
            best_optimizer_state = deepcopy(optimizer.state_dict())
            epochs_without_improvement = 0

            print(f"[*] New best validation loss: {best_val_loss:.4f}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stopping_patience:
                print(f"[!] Early stopping triggered: validation loss did not improve for {early_stopping_patience} epochs.")
                break

    # Save final best weights
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    torch.save(model.state_dict(), final_model_path)
    print(f"[✓] Final model weights saved to {final_model_path}")
    tokenizer.save(tokenizer_path)


if __name__ == "__main__":
    main()
