from collections import Counter
import json
from pathlib import Path


class BPETokenizer:

    def __init__(self, vocab_size=256, unk_token="<UNK>", pad_token="<PAD>", bos_token="<BOS>", eos_token="<EOS>"):
        self.vocab_size = vocab_size
        self.unk_token = unk_token
        self.pad_token = pad_token
        self.bos_token = bos_token
        self.eos_token = eos_token

        self.merges = []
        self.stoi = {}
        self.itos = {}

    def _initialize_vocab(self, text):
        words = text.split()
        tokenized_words = []

        for word in words:
            tokens = list(word)

            # end of word marker
            tokens.append("</w>")

            tokenized_words.append(tokens)

        return tokenized_words

    def _get_pair_counts(self, tokenized_words):
        pair_counts = Counter()

        for tokens in tokenized_words:
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                pair_counts[pair] += 1

        return pair_counts

    def _merge_pair(self, tokenized_words, pair):
        first, second = pair
        merged_token = first + second
        new_words = []

        for tokens in tokenized_words:
            new_tokens = []
            i = 0

            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == first and tokens[i + 1] == second:
                    new_tokens.append(merged_token)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1

            new_words.append(new_tokens)

        return new_words

    def _build_vocab(self, tokenized_words):
        vocab = set()

        for tokens in tokenized_words:
            vocab.update(tokens)

        vocab.add(" ")

        # special tokens
        vocab.update([
            self.unk_token,
            self.pad_token,
            self.bos_token,
            self.eos_token
        ])

        return vocab

    def train(self, text):
        tokenized_words = self._initialize_vocab(text)
        vocab = self._build_vocab(tokenized_words)

        while len(vocab) < self.vocab_size:
            pair_counts = self._get_pair_counts(tokenized_words)

            # no more pairs available
            if not pair_counts:
                break

            best_pair, best_count = pair_counts.most_common(1)[0]

            # no pair occurring more than once
            if best_count < 2:
                break

            tokenized_words = self._merge_pair(tokenized_words, best_pair)
            merged_token = best_pair[0] + best_pair[1]

            self.merges.append(best_pair)
            vocab.add(merged_token)

        self.stoi = {token: idx for idx, token in enumerate(sorted(vocab))}
        self.itos = {idx: token for token, idx in self.stoi.items()}

    def _apply_merges(self, word):
        tokens = list(word)
        tokens.append("</w>")

        for pair in self.merges:
            tokens = self._merge_single_word(tokens, pair)

        return tokens

    def _merge_single_word(self, tokens, pair):
        first, second = pair
        merged_token = first + second
        new_tokens = []
        i = 0

        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == first and tokens[i + 1] == second:
                new_tokens.append(merged_token)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1

        return new_tokens

    def _encode_word(self, word):
        return self._apply_merges(word)

    def encode(self, text, add_bos=False, add_eos=False):
        tokens = []

        if add_bos:
            tokens.append(self.bos_token)

        words = text.split()

        for word in words:
            word_tokens = self._encode_word(word)
            tokens.extend(word_tokens)

            # explicit word boundary
            tokens.append(" ")

        # remove final space token
        if tokens and tokens[-1] == " ":
            tokens.pop()

        if add_eos:
            tokens.append(self.eos_token)

        # convert token strings -> ids
        ids = []

        for token in tokens:
            if token in self.stoi:
                ids.append(self.stoi[token])
            else:
                ids.append(self.stoi[self.unk_token])

        return ids

    def decode(self, ids, skip_special_tokens=True):
        tokens = []

        special_tokens = {
            self.unk_token,
            self.pad_token,
            self.bos_token,
            self.eos_token
        }

        for idx in ids:
            if idx not in self.itos:
                tokens.append(self.unk_token)
                continue

            token = self.itos[idx]

            if skip_special_tokens and token in special_tokens:
                continue

            tokens.append(token)

        text = "".join(tokens)

        # remove end-of-word markers
        text = text.replace("</w>", "")

        return text

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        vocab_data = {
            "stoi": self.stoi,
            "itos": {str(k): v for k, v in self.itos.items()}
        }

        with open(path / "vocab.json", "w", encoding="utf-8") as f:
            json.dump(vocab_data, f, ensure_ascii=False, indent=2)

        merge_data = [list(pair) for pair in self.merges]

        with open(path / "merges.json", "w", encoding="utf-8") as f:
            json.dump(merge_data, f, ensure_ascii=False, indent=2)

        config = {
            "vocab_size": self.vocab_size,
            "unk_token": self.unk_token,
            "pad_token": self.pad_token,
            "bos_token": self.bos_token,
            "eos_token": self.eos_token
        }

        with open(path / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        path = Path(path)

        with open(path / "config.json", "r", encoding="utf-8") as f:
            config = json.load(f)

        tokenizer = cls(
            vocab_size=config["vocab_size"],
            unk_token=config["unk_token"],
            pad_token=config["pad_token"],
            bos_token=config["bos_token"],
            eos_token=config["eos_token"]
        )

        with open(path / "vocab.json", "r", encoding="utf-8") as f:
            vocab_data = json.load(f)

        tokenizer.stoi = {
            token: int(idx)
            for token, idx in vocab_data["stoi"].items()
        }

        tokenizer.itos = {
            int(idx): token
            for idx, token in vocab_data["itos"].items()
        }

        with open(path / "merges.json", "r", encoding="utf-8") as f:
            merge_data = json.load(f)

        tokenizer.merges = [tuple(pair) for pair in merge_data]

        return tokenizer

    @property
    def vocab_size_actual(self):
        return len(self.stoi)

    @property
    def unk_token_id(self):
        return self.stoi[self.unk_token]

    @property
    def pad_token_id(self):
        return self.stoi[self.pad_token]

    @property
    def bos_token_id(self):
        return self.stoi[self.bos_token]

    @property
    def eos_token_id(self):
        return self.stoi[self.eos_token]
