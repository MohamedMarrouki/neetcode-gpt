import torch
import torch.nn as nn
import torch.nn.functional as F

# The GPT model is provided for you. It returns raw logits (not probabilities).
# You only need to implement the training loop below.

class Solution:
    def train(self, model: nn.Module, data: torch.Tensor, epochs: int, context_length: int, batch_size: int, lr: float) -> float:
        # Train the GPT model using AdamW and cross_entropy loss.
        # For each epoch: seed with torch.manual_seed(epoch),
        # sample batches from data, run forward/backward, update weights.
        # Return the final loss rounded to 4 decimals.
        model.train()

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr
        )

        for epoch in range(epochs):

            # 1. Set random seed
            torch.manual_seed(epoch)

            # 2. Sample random starting indices
            indices = torch.randint(
                0,
                len(data) - context_length,
                (batch_size,)
            )

            # 3. Build inputs and targets
            X = torch.stack([
                data[i : i + context_length]
                for i in indices
            ])

            Y = torch.stack([
                data[i + 1 : i + context_length + 1]
                for i in indices
            ])

            # 4. Forward pass
            logits = model(X)

            # 5. Reshape logits and targets
            B, T, C = logits.shape

            logits_flat = logits.reshape(B * T, C)
            targets_flat = Y.reshape(B * T)

            # 6. Compute loss
            loss = F.cross_entropy(
                logits_flat, targets_flat
            )

            # 7. Backpropagation and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        return round(loss.item(), 4)
