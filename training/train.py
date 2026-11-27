
import random
import time

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

from training.config import (
    DEVICE,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    NUM_WORKERS,
    SEED,
    CHECKPOINT_DIR,
    REPORT_DIR,
)

from training.dataset import JewelleryDataset

from training.model import JewelleryDINOv2

from training.loss import JewelleryVICRegLoss


# ============================================================
# RANDOM SEED
# ============================================================

def set_seed(seed=SEED):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    loss,
    path,
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": (
            optimizer.state_dict()
        ),

        "loss": loss,

        "model_name": "facebook/dinov2-base",

        "projection_dim": 512,

    }

    torch.save(
        checkpoint,
        path,
    )

    print(
        "Checkpoint saved:",
        path,
    )


# ============================================================
# TRAINING
# ============================================================

def train():

    set_seed()

    print()

    print("=" * 70)

    print("JEWELLERY SELF-SUPERVISED TRAINING")

    print("=" * 70)

    print("Device:", DEVICE)

    print("Batch size:", BATCH_SIZE)

    print("Epochs:", EPOCHS)

    print("Learning rate:", LEARNING_RATE)

    print()

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    dataset = JewelleryDataset(
        use_segmented=True
    )

    if len(dataset) == 0:

        raise RuntimeError(
            "Dataset is empty. Check Gold and Prototype folders."
        )

    loader = DataLoader(

        dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=NUM_WORKERS,

        drop_last=False,

        pin_memory=False,

    )

    print()

    print(
        "Training images:",
        len(dataset),
    )

    print(
        "Training batches:",
        len(loader),
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = JewelleryDINOv2(
        freeze_backbone=True
    )

    model = model.to(
        DEVICE
    )

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    trainable_parameters = [

        parameter

        for parameter in model.parameters()

        if parameter.requires_grad

    ]

    optimizer = torch.optim.AdamW(

        trainable_parameters,

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY,

    )

    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    criterion = JewelleryVICRegLoss()

    # --------------------------------------------------------
    # TRAINING HISTORY
    # --------------------------------------------------------

    history = []

    best_loss = float("inf")

    # --------------------------------------------------------
    # EPOCHS
    # --------------------------------------------------------

    for epoch in range(
        EPOCHS
    ):

        model.train()

        epoch_start = time.time()

        total_loss = 0.0

        total_invariance = 0.0

        total_variance = 0.0

        total_covariance = 0.0

        batch_count = 0

        print()

        print("=" * 70)

        print(
            f"EPOCH {epoch + 1}/{EPOCHS}"
        )

        print("=" * 70)

        # ----------------------------------------------------
        # BATCHES
        # ----------------------------------------------------

        for batch_index, batch in enumerate(
            loader,
            start=1,
        ):

            view1 = batch["view1"].to(
                DEVICE
            )

            view2 = batch["view2"].to(
                DEVICE
            )

            # Clear gradients.
            optimizer.zero_grad(
                set_to_none=True
            )

            # Forward pass.
            embeddings1 = model(
                view1
            )

            embeddings2 = model(
                view2
            )

            # Compute loss.
            loss_results = criterion(
                embeddings1,
                embeddings2,
            )

            loss = loss_results["loss"]

            # Backpropagation.
            loss.backward()

            # Update projection head.
            optimizer.step()

            # ------------------------------------------------
            # METRICS
            # ------------------------------------------------

            total_loss += loss.item()

            total_invariance += (
                loss_results["invariance"].item()
            )

            total_variance += (
                loss_results["variance"].item()
            )

            total_covariance += (
                loss_results["covariance"].item()
            )

            batch_count += 1

            # ------------------------------------------------
            # PROGRESS
            # ------------------------------------------------

            print(

                f"Epoch {epoch + 1}/{EPOCHS} | "

                f"Batch {batch_index}/{len(loader)} | "

                f"Loss: {loss.item():.6f} | "

                f"Invariance: "
                f"{loss_results['invariance'].item():.6f} | "

                f"Variance: "
                f"{loss_results['variance'].item():.6f} | "

                f"Covariance: "
                f"{loss_results['covariance'].item():.6f}"

            )

        # ----------------------------------------------------
        # EPOCH SUMMARY
        # ----------------------------------------------------

        if batch_count == 0:

            raise RuntimeError(
                "No training batches were processed."
            )

        average_loss = (
            total_loss / batch_count
        )

        average_invariance = (
            total_invariance / batch_count
        )

        average_variance = (
            total_variance / batch_count
        )

        average_covariance = (
            total_covariance / batch_count
        )

        epoch_duration = (
            time.time() - epoch_start
        )

        print()

        print(
            f"Epoch {epoch + 1} average loss: "
            f"{average_loss:.6f}"
        )

        print(
            f"Epoch duration: "
            f"{epoch_duration / 60:.2f} minutes"
        )

        # ----------------------------------------------------
        # HISTORY
        # ----------------------------------------------------

        history.append({

            "epoch": epoch + 1,

            "loss": average_loss,

            "invariance": average_invariance,

            "variance": average_variance,

            "covariance": average_covariance,

            "duration_seconds": epoch_duration,

        })

        # ----------------------------------------------------
        # SAVE LATEST CHECKPOINT
        # ----------------------------------------------------

        latest_path = (
            CHECKPOINT_DIR
            / "latest_unpaired.pt"
        )

        save_checkpoint(

            model=model,

            optimizer=optimizer,

            epoch=epoch + 1,

            loss=average_loss,

            path=latest_path,

        )

        # ----------------------------------------------------
        # SAVE BEST CHECKPOINT
        # ----------------------------------------------------

        if average_loss < best_loss:

            best_loss = average_loss

            best_path = (
                CHECKPOINT_DIR
                / "best_unpaired.pt"
            )

            save_checkpoint(

                model=model,

                optimizer=optimizer,

                epoch=epoch + 1,

                loss=average_loss,

                path=best_path,

            )

        # ----------------------------------------------------
        # SAVE HISTORY
        # ----------------------------------------------------

        history_path = (
            REPORT_DIR
            / "training_history.csv"
        )

        pd.DataFrame(
            history
        ).to_csv(
            history_path,
            index=False,
        )

        print()

        print(
            "Training history saved:",
            history_path,
        )

    # ========================================================
    # COMPLETE
    # ========================================================

    print()

    print("=" * 70)

    print("TRAINING COMPLETED")

    print("=" * 70)

    print(
        "Best training loss:",
        best_loss,
    )

    print(
        "Checkpoints:",
        CHECKPOINT_DIR,
    )

    print(
        "Training history:",
        REPORT_DIR / "training_history.csv",
    )

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    train()
