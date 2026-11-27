from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class JewelleryContrastiveLoss(nn.Module):
    """
    NT-Xent contrastive loss for jewellery image representation learning.

    Input:
        view1_embeddings: embeddings from the first augmented view.
        view2_embeddings: embeddings from the second augmented view.

    Both embedding tensors must have shape:
        (batch_size, embedding_dim)

    The two views of the same image are treated as positive pairs.
    Other images in the batch are treated as negative pairs.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()

        if temperature <= 0:
            raise ValueError("Temperature must be greater than zero.")

        self.temperature = temperature

    def forward(
        self,
        view1_embeddings: torch.Tensor,
        view2_embeddings: torch.Tensor,
    ) -> torch.Tensor:

        if view1_embeddings.ndim != 2:
            raise ValueError(
                "view1_embeddings must have shape " "(batch_size, embedding_dim)."
            )

        if view2_embeddings.ndim != 2:
            raise ValueError(
                "view2_embeddings must have shape " "(batch_size, embedding_dim)."
            )

        if view1_embeddings.shape != view2_embeddings.shape:
            raise ValueError("Both embedding tensors must have the same shape.")

        batch_size = view1_embeddings.shape[0]

        if batch_size < 2:
            raise ValueError("Contrastive loss requires a batch size of at least 2.")

        # Normalize embeddings to unit length.
        view1_embeddings = F.normalize(
            view1_embeddings,
            p=2,
            dim=1,
        )

        view2_embeddings = F.normalize(
            view2_embeddings,
            p=2,
            dim=1,
        )

        # Combine both views.
        embeddings = torch.cat(
            [
                view1_embeddings,
                view2_embeddings,
            ],
            dim=0,
        )

        # Calculate cosine similarity between all embeddings.
        similarity_matrix = torch.matmul(
            embeddings,
            embeddings.T,
        )

        # Apply temperature scaling.
        similarity_matrix = similarity_matrix / self.temperature

        # Remove self-similarity from the matrix.
        self_mask = torch.eye(
            2 * batch_size,
            device=embeddings.device,
            dtype=torch.bool,
        )

        similarity_matrix = similarity_matrix.masked_fill(
            self_mask,
            float("-inf"),
        )

        # Positive pairs:
        # view1[i] matches view2[i].
        labels = torch.cat(
            [
                torch.arange(
                    batch_size,
                    2 * batch_size,
                    device=embeddings.device,
                ),
                torch.arange(
                    batch_size,
                    device=embeddings.device,
                ),
            ],
            dim=0,
        )

        # Cross-entropy encourages each embedding to identify
        # its corresponding positive view.
        loss = F.cross_entropy(
            similarity_matrix,
            labels,
        )

        return loss


def calculate_loss(
    view1_embeddings: torch.Tensor,
    view2_embeddings: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Convenience function for calculating contrastive loss.
    """

    criterion = JewelleryContrastiveLoss(
        temperature=temperature,
    )

    return criterion(
        view1_embeddings,
        view2_embeddings,
    )


if __name__ == "__main__":

    print("=" * 60)
    print("TESTING JEWELLERY CONTRASTIVE LOSS")
    print("=" * 60)

    batch_size = 4
    embedding_dim = 512

    # Create sample embeddings.
    view1 = torch.randn(
        batch_size,
        embedding_dim,
        requires_grad=True,
    )

    view2 = torch.randn(
        batch_size,
        embedding_dim,
        requires_grad=True,
    )

    # Initialize loss.
    criterion = JewelleryContrastiveLoss(
        temperature=0.07,
    )

    # Calculate loss.
    loss = criterion(
        view1,
        view2,
    )

    print(f"View 1 shape: {view1.shape}")
    print(f"View 2 shape: {view2.shape}")
    print(f"Loss value: {loss.item():.6f}")

    # Test backpropagation.
    loss.backward()

    print(f"View 1 gradients: {view1.grad is not None}")
    print(f"View 2 gradients: {view2.grad is not None}")

    print()
    print("Loss test completed successfully.")
