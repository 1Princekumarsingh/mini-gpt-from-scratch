import math
import random
from collections import deque
from pathlib import Path
from typing import Optional, Union, Tuple, Iterator

import torch
from torch.utils.data import Dataset, IterableDataset


class LanguageModelDataset(Dataset):
    """
    Standard in-memory Map-style dataset for language modeling.
    """
    def __init__(self, token_ids, seq_len: int):
        if len(token_ids) < seq_len + 1:
            raise ValueError("token_ids must contain at least seq_len + 1 tokens")

        self.token_ids = token_ids
        self.seq_len = seq_len

    def __len__(self):
        return len(self.token_ids) - self.seq_len

    def __getitem__(self, idx: int):
        x = self.token_ids[idx : idx + self.seq_len]
        y = self.token_ids[idx + 1 : idx + self.seq_len + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class StreamingLanguageModelDataset(IterableDataset):
    """
    Streams and chunks text directly from disk without loading the full dataset into memory.
    Supports byte-range splitting (train/val), multi-worker DataLoader sharding,
    and a configurable streaming shuffle buffer.
    """
    def __init__(
        self,
        file_path: Union[str, Path],
        tokenizer,
        seq_len: int,
        stride: Optional[int] = None,
        start_byte: int = 0,
        end_byte: Optional[int] = None,
        chunk_size: int = 64 * 1024,
        shuffle_buffer_size: int = 1000,
        infinite: bool = False,
    ):
        super().__init__()
        self.file_path = Path(file_path)
        if not self.file_path.is_file():
            raise FileNotFoundError(f"Dataset file not found at {self.file_path}")

        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.stride = stride if stride is not None else seq_len
        self.start_byte = max(0, start_byte)

        file_size = self.file_path.stat().st_size
        self.end_byte = file_size if end_byte is None else min(end_byte, file_size)
        self.chunk_size = chunk_size
        self.shuffle_buffer_size = shuffle_buffer_size
        self.infinite = infinite

    def _read_chunks(self, iter_start: int, iter_end: int) -> Iterator[str]:
        """Reads byte chunks from disk between iter_start and iter_end, avoiding cut words."""
        with open(self.file_path, "rb") as f:
            f.seek(iter_start)
            # If seeking into middle of file, discard partial line
            if iter_start > 0:
                f.readline()

            current_pos = f.tell()
            while current_pos < iter_end:
                read_amount = min(self.chunk_size, iter_end - current_pos)
                if read_amount <= 0:
                    break

                chunk_bytes = f.read(read_amount)
                if not chunk_bytes:
                    break

                current_pos = f.tell()
                # Read extra bytes until next word/line delimiter if not at iter_end
                if current_pos < iter_end:
                    extra = b""
                    while current_pos < iter_end:
                        byte = f.read(1)
                        if not byte:
                            break
                        extra += byte
                        current_pos = f.tell()
                        if byte in b" \t\r\n":
                            break
                    chunk_bytes = chunk_bytes + extra

                text = chunk_bytes.decode("utf-8", errors="ignore")
                if text:
                    yield text

    def _generate_samples(self, iter_start: int, iter_end: int) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        token_buffer = deque()

        for chunk_text in self._read_chunks(iter_start, iter_end):
            chunk_tokens = self.tokenizer.encode(chunk_text)
            token_buffer.extend(chunk_tokens)

            while len(token_buffer) >= self.seq_len + 1:
                x = [token_buffer[i] for i in range(self.seq_len)]
                y = [token_buffer[i + 1] for i in range(self.seq_len)]

                # Advance token buffer by stride
                for _ in range(min(self.stride, len(token_buffer))):
                    token_buffer.popleft()

                yield (
                    torch.tensor(x, dtype=torch.long),
                    torch.tensor(y, dtype=torch.long),
                )

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            iter_start = self.start_byte
            iter_end = self.end_byte
        else:
            total_bytes = self.end_byte - self.start_byte
            per_worker = int(math.ceil(total_bytes / float(worker_info.num_workers)))
            iter_start = self.start_byte + worker_info.id * per_worker
            iter_end = min(iter_start + per_worker, self.end_byte)

        def stream_generator():
            while True:
                if self.shuffle_buffer_size > 1:
                    shuffle_buf = []
                    for sample in self._generate_samples(iter_start, iter_end):
                        shuffle_buf.append(sample)
                        if len(shuffle_buf) >= self.shuffle_buffer_size:
                            idx = random.randint(0, len(shuffle_buf) - 1)
                            yield shuffle_buf.pop(idx)

                    random.shuffle(shuffle_buf)
                    for sample in shuffle_buf:
                        yield sample
                else:
                    for sample in self._generate_samples(iter_start, iter_end):
                        yield sample

                if not self.infinite:
                    break

        return stream_generator()

    @classmethod
    def create_train_val_datasets(
        cls,
        file_path: Union[str, Path],
        tokenizer,
        seq_len: int,
        val_split: float = 0.2,
        stride: Optional[int] = None,
        chunk_size: int = 64 * 1024,
        shuffle_buffer_size: int = 1000,
        infinite_train: bool = False,
    ) -> Tuple["StreamingLanguageModelDataset", "StreamingLanguageModelDataset"]:
        """
        Creates train and validation streaming datasets by sharding the file at a byte offset.
        """
        file_path = Path(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"File not found at {file_path}")

        file_size = file_path.stat().st_size
        split_byte = int(file_size * (1.0 - val_split))

        train_dataset = cls(
            file_path=file_path,
            tokenizer=tokenizer,
            seq_len=seq_len,
            stride=stride,
            start_byte=0,
            end_byte=split_byte,
            chunk_size=chunk_size,
            shuffle_buffer_size=shuffle_buffer_size,
            infinite=infinite_train,
        )

        val_dataset = cls(
            file_path=file_path,
            tokenizer=tokenizer,
            seq_len=seq_len,
            stride=stride,
            start_byte=split_byte,
            end_byte=file_size,
            chunk_size=chunk_size,
            shuffle_buffer_size=0,
            infinite=False,
        )

        return train_dataset, val_dataset
