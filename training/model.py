import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import Dinov2Model

from training.config import (
    MODEL_NAME,
    EMBEDDING_DIM,
    PROJECTION_DIM,
)

# ============================================================
# JEWELLERY DINOv2 MODEL
# ============================================================


class JewelleryDINOv2(nn.Module):

    def __init__(
        self,
        model_name=MODEL_NAME,
        projection_dim=PROJECTION_DIM,
        freeze_backbone=True,
    ):

        super().__init__()

        print()
        print("=" * 60)

        print("INITIALIZING JEWELLERY DINOv2")

        print("=" * 60)

        print("Model:", model_name)

        # ----------------------------------------------------
        # PRETRAINED DINOv2
        # ----------------------------------------------------

        self.backbone = Dinov2Model.from_pretrained(model_name)

        self.embedding_dim = self.backbone.config.hidden_size

        if self.embedding_dim != EMBEDDING_DIM:

            raise ValueError(
                f"Expected embedding dimension "
                f"{EMBEDDING_DIM}, but received "
                f"{self.embedding_dim}"
            )

        # ----------------------------------------------------
        # FREEZE BACKBONE
        # ----------------------------------------------------

        self.freeze_backbone = freeze_backbone

        if freeze_backbone:

            for parameter in self.backbone.parameters():

                parameter.requires_grad = False

        # ----------------------------------------------------
        # PROJECTION HEAD
        # ----------------------------------------------------

        self.projection = nn.Sequential(
            nn.Linear(
                self.embedding_dim,
                self.embedding_dim,
            ),
            nn.GELU(),
            nn.Linear(
                self.embedding_dim,
                projection_dim,
            ),
        )

        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        print(
            "Backbone embedding:",
            self.embedding_dim,
        )

        print(
            "Projection dimension:",
            projection_dim,
        )

        print(
            "Backbone frozen:",
            freeze_backbone,
        )

        print("=" * 60)

    # ========================================================
    # BACKBONE FEATURES
    # ========================================================

    def extract_features(
        self,
        pixel_values,
    ):

        if self.freeze_backbone:

            with torch.no_grad():

                outputs = self.backbone(pixel_values=pixel_values)

        else:

            outputs = self.backbone(pixel_values=pixel_values)

        # CLS token.
        features = outputs.last_hidden_state[:, 0]

        return features

    # ========================================================
    # EMBEDDINGS
    # ========================================================

    def forward(
        self,
        pixel_values,
    ):

        # Extract DINOv2 features.
        features = self.extract_features(pixel_values)

        # Project features.
        embeddings = self.projection(features)

        # Normalize embeddings.
        embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1,
        )

        return embeddings

    # ========================================================
    # FEATURE EXTRACTION WITHOUT PROJECTION
    # ========================================================

    def forward_features(
        self,
        pixel_values,
    ):

        features = self.extract_features(pixel_values)

        return F.normalize(
            features,
            p=2,
            dim=1,
        )


# ============================================================
# TEST MODEL
# ============================================================

if __name__ == "__main__":

    from training.config import DEVICE

    print()

    print("Loading pretrained DINOv2...")

    model = JewelleryDINOv2(freeze_backbone=True)

    model = model.to(DEVICE)

    model.eval()

    # Dummy image.
    dummy_image = torch.randn(
        1,
        3,
        224,
        224,
    ).to(DEVICE)

    print()

    print("Testing model...")

    with torch.no_grad():

        embeddings = model(dummy_image)

    print()

    print(
        "Input shape:",
        dummy_image.shape,
    )

    print(
        "Embedding shape:",
        embeddings.shape,
    )

    print(
        "Embedding norm:",
        embeddings.norm(
            p=2,
            dim=1,
        ),
    )

    print()

    print("Model test completed.")
