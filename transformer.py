import torch
import torch.nn as nn

from attention import causal_mask
from transformer_block import TransformerBlock
from embeddings import GPTInputEmbedding

class GPT(nn.Module):

    def __init__(self,vocab_size, max_seq_len, d_model, num_heads, d_ff, num_layers):
        super().__init__()

        self.max_seq_len = max_seq_len

        # token + embedding
        self.embedding = GPTInputEmbedding(d_model = d_model, max_seq_len = max_seq_len ,vocab_size = vocab_size )

        # stack transformer blocks
        self.blocks = nn.ModuleList([TransformerBlock(
            d_model = d_model,
            num_heads = num_heads,
            d_ff = d_ff
            )
            for _ in range(num_layers)
        ])

        # final normalization layer
        self.final_norm = nn.LayerNorm(d_model)

        # logits/ model head
        self.model_head = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids, mask = None):

        if mask is None:
            seq_len = token_ids.size(1)
            mask = causal_mask(seq_len, device=token_ids.device)

        # token + embedding 
        x = self.embedding(token_ids)

        # transformer blocks
        attention_weights = []

        for block in self.blocks:
            x, weights = block(x, mask = mask)

            attention_weights.append(weights)

        # final normalization layer
        x = self.final_norm(x)

        # Predict model logits
        logits = self.model_head(x)

        return logits, attention_weights

    @torch.no_grad()
    def generate(self, token_ids, max_new_tokens, temperature=0.65, top_k=None, top_p=0.85):
        if token_ids.size(1) == 0:
            raise ValueError("token_ids must contain at least one token")
        if temperature <= 0:
            raise ValueError("temperature must be greater than 0")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if top_p is not None and not 0 < top_p <= 1:
            raise ValueError("top_p must be in the range (0, 1]")

        self.eval()

        for _ in range(max_new_tokens):

            # keep only the last recent context
            token_ids_cont = token_ids[:, -self.max_seq_len:]

            seq_len = token_ids_cont.size(1)

            # causal mask
            mask = causal_mask(seq_len, device=token_ids_cont.device)

            # forward pass
            logits, _ = self(token_ids_cont, mask=mask)

            # we only need the prediction for the final position
            next_token_logits = logits[:, -1, :]

            # temperature
            next_token_logits = next_token_logits / temperature

            # top k
            if top_k is not None:
                k = min(top_k, next_token_logits.size(-1))
                top_k_logits, _ = torch.topk(next_token_logits, k, dim=-1)
                next_token_logits = next_token_logits.masked_fill(
                    next_token_logits < top_k_logits[:, [-1]],
                    float("-inf")
                )
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(
                    next_token_logits,
                    dim=-1,
                    descending=True
                )
                cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False
                indices_to_remove = torch.zeros_like(sorted_indices_to_remove).scatter_(
                    dim=-1,
                    index=sorted_indices,
                    src=sorted_indices_to_remove
                )
                next_token_logits = next_token_logits.masked_fill(
                    indices_to_remove,
                    float("-inf")
                )

            next_token_probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(next_token_probs, num_samples=1)

            # append predicted token
            token_ids = torch.cat(
                [token_ids, next_token],
                dim=1
            )

        return token_ids
    
