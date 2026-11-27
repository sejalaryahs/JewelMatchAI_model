import csv
import gc
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from training.config import (
    GOLD_DIR,
    PROTOTYPE_DIR,
    GOLD_SEGMENTED_DIR,
    PROTOTYPE_SEGMENTED_DIR,
    BATCH_SIZE,
    DEVICE as CONFIG_DEVICE,
    CHECKPOINT_DIR,
)

from training.model import JewelleryDINOv2
from training.augmentations import get_validation_transform

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = CHECKPOINT_DIR / "best_jewellery_model.pth"

# Keep evaluation reports inside the project on E drive.
OUTPUT_DIR = PROJECT_ROOT / "reports"

PRETRAINED_CSV = OUTPUT_DIR / "retrieval_pretrained_top5.csv"
TRAINED_CSV = OUTPUT_DIR / "retrieval_trained_top5.csv"
SUMMARY_CSV = OUTPUT_DIR / "retrieval_summary.csv"

TOP_K = 5

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(CONFIG_DEVICE)


# ============================================================
# DISPLAY CONFIGURATION
# ============================================================

print("\n" + "=" * 70)
print("JEWELLERY MODEL EVALUATION")
print("=" * 70)

print(f"Device: {DEVICE}")
print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"Output directory: {OUTPUT_DIR}")


# ============================================================
# SELECT IMAGE DIRECTORIES
# ============================================================


def get_image_directory(original_dir, segmented_dir):
    """
    Use segmented images when the segmented directory contains
    supported images.

    Otherwise, use the original images.
    """

    original_dir = Path(original_dir)
    segmented_dir = Path(segmented_dir)

    if segmented_dir.exists():

        segmented_images = [
            path
            for path in segmented_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        if segmented_images:

            print(f"Using segmented images: {segmented_dir}")

            return segmented_dir

    print(f"Using original images: {original_dir}")

    return original_dir


GOLD_IMAGE_DIR = get_image_directory(
    GOLD_DIR,
    GOLD_SEGMENTED_DIR,
)

PROTOTYPE_IMAGE_DIR = get_image_directory(
    PROTOTYPE_DIR,
    PROTOTYPE_SEGMENTED_DIR,
)


# ============================================================
# IMAGE COLLECTION
# ============================================================


def collect_images(directory):
    """
    Collect supported image files recursively.
    """

    directory = Path(directory)

    if not directory.exists():

        raise FileNotFoundError(f"Image directory not found:\n{directory}")

    images = sorted(
        [
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    )

    return images


# ============================================================
# DATASET
# ============================================================


class JewelleryEvaluationDataset(Dataset):
    """
    Deterministic dataset for evaluation.

    No random training augmentations are applied.
    """

    def __init__(
        self,
        image_paths,
        transform,
    ):

        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):

        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]

        try:

            with Image.open(image_path) as image:

                image = image.convert("RGB")

                image_tensor = self.transform(image)

            return image_tensor, str(image_path)

        except Exception as error:

            raise RuntimeError(
                f"Could not load image:\n" f"{image_path}\n" f"Error: {error}"
            ) from error


# ============================================================
# LOAD MODEL
# ============================================================


def load_model():
    """
    Load JewelleryDINOv2 and the trained checkpoint.
    """

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            f"Checkpoint not found:\n"
            f"{CHECKPOINT_PATH}\n\n"
            "Please confirm that training completed "
            "successfully and best_unpaired.pt exists."
        )

    print("\nLoading trained model...")

    # Correct class name from training/model.py.
    model = JewelleryDINOv2()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:

        raise KeyError("The checkpoint does not contain " "'model_state_dict'.")

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(DEVICE)

    model.eval()

    print("Model loaded successfully.")

    return model


# ============================================================
# EXTRACT EMBEDDINGS
# ============================================================


def extract_embeddings(
    model,
    image_paths,
    transform,
    method,
    batch_size,
):
    """
    Extract image embeddings.

    method:
        pretrained:
            Original DINOv2 CLS features.
            Dimension: 768.

        trained:
            Trained projection embeddings.
            Dimension: 512.
    """

    if not image_paths:

        raise ValueError("No images found for embedding extraction.")

    dataset = JewelleryEvaluationDataset(
        image_paths=image_paths,
        transform=transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    all_embeddings = []
    all_paths = []

    print(f"\nExtracting {method} embeddings " f"for {len(image_paths)} images...")

    with torch.no_grad():

        for batch_index, batch in enumerate(
            loader,
            start=1,
        ):

            images, paths = batch

            images = images.to(DEVICE)

            # ------------------------------------------------
            # PRETRAINED DINOv2 FEATURES
            # ------------------------------------------------

            if method == "pretrained":

                # This method returns a normalized
                # 768-dimensional tensor.
                #
                # Shape:
                # [batch_size, 768]

                embeddings = model.forward_features(images)

            # ------------------------------------------------
            # TRAINED PROJECTION FEATURES
            # ------------------------------------------------

            elif method == "trained":

                # This method applies the trained
                # projection layer.
                #
                # Shape:
                # [batch_size, 512]

                embeddings = model(images)

            else:

                raise ValueError("Method must be " "'pretrained' or 'trained'.")

            # The model methods already normalize
            # their returned embeddings.
            #
            # Normalize again safely to ensure
            # cosine similarity is consistent.

            embeddings = torch.nn.functional.normalize(
                embeddings,
                p=2,
                dim=1,
            )

            # Move embeddings to CPU.
            embeddings = embeddings.cpu()

            # Convert tensor to NumPy.
            embeddings = embeddings.numpy()

            all_embeddings.append(embeddings)

            all_paths.extend(paths)

            print(f"Batch {batch_index}/{len(loader)} " f"completed")

    all_embeddings = np.concatenate(
        all_embeddings,
        axis=0,
    )

    print(f"Embedding shape: {all_embeddings.shape}")

    return all_embeddings, all_paths


# ============================================================
# COSINE SIMILARITY
# ============================================================


def calculate_similarity(
    gold_embeddings,
    prototype_embeddings,
):
    """
    Calculate cosine similarity between every Gold
    image and every Prototype image.

    Input embeddings are normalized.

    Output:
        Similarity matrix with shape:

        [gold_image_count, prototype_image_count]
    """

    gold_embeddings = gold_embeddings.astype(np.float32)

    prototype_embeddings = prototype_embeddings.astype(np.float32)

    if gold_embeddings.ndim != 2:

        raise ValueError("Gold embeddings must be a 2D array.")

    if prototype_embeddings.ndim != 2:

        raise ValueError("Prototype embeddings must be a 2D array.")

    if gold_embeddings.shape[1] != prototype_embeddings.shape[1]:

        raise ValueError(
            "Embedding dimensions do not match.\n"
            f"Gold dimensions: "
            f"{gold_embeddings.shape[1]}\n"
            f"Prototype dimensions: "
            f"{prototype_embeddings.shape[1]}"
        )

    similarity_matrix = gold_embeddings @ prototype_embeddings.T

    return similarity_matrix


# ============================================================
# SAVE TOP-K RESULTS
# ============================================================


def save_top_k_results(
    similarity_matrix,
    gold_paths,
    prototype_paths,
    output_path,
    method,
):
    """
    Save the top K most similar Prototype images
    for each Gold image.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"\nSaving top-{TOP_K} results:\n" f"{output_path}")

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "method",
                "gold_image",
                "rank",
                "prototype_image",
                "cosine_similarity",
            ]
        )

        for gold_index, gold_path in enumerate(gold_paths):

            similarities = similarity_matrix[gold_index]

            top_indices = np.argsort(similarities)[::-1][:TOP_K]

            for rank, prototype_index in enumerate(
                top_indices,
                start=1,
            ):

                similarity_score = float(similarities[prototype_index])

                writer.writerow(
                    [
                        method,
                        gold_path,
                        rank,
                        prototype_paths[prototype_index],
                        round(
                            similarity_score,
                            6,
                        ),
                    ]
                )

    print("Results saved successfully.")


# ============================================================
# SUMMARY
# ============================================================


def save_summary(
    pretrained_similarity,
    trained_similarity,
    gold_paths,
    prototype_paths,
):
    """
    Save a comparison of pretrained and trained
    embedding similarity statistics.

    This is NOT matching accuracy.
    """

    pretrained_top1 = np.max(
        pretrained_similarity,
        axis=1,
    )

    trained_top1 = np.max(
        trained_similarity,
        axis=1,
    )

    pretrained_mean = np.mean(
        pretrained_similarity,
        axis=1,
    )

    trained_mean = np.mean(
        trained_similarity,
        axis=1,
    )

    pretrained_top1_mean = float(np.mean(pretrained_top1))

    trained_top1_mean = float(np.mean(trained_top1))

    pretrained_mean_similarity = float(np.mean(pretrained_mean))

    trained_mean_similarity = float(np.mean(trained_mean))

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        SUMMARY_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "method",
                "gold_image_count",
                "prototype_image_count",
                "mean_top1_similarity",
                "mean_all_similarity",
            ]
        )

        writer.writerow(
            [
                "pretrained",
                len(gold_paths),
                len(prototype_paths),
                round(
                    pretrained_top1_mean,
                    6,
                ),
                round(
                    pretrained_mean_similarity,
                    6,
                ),
            ]
        )

        writer.writerow(
            [
                "trained",
                len(gold_paths),
                len(prototype_paths),
                round(
                    trained_top1_mean,
                    6,
                ),
                round(
                    trained_mean_similarity,
                    6,
                ),
            ]
        )

    print("\n" + "=" * 70)
    print("SIMILARITY SUMMARY")
    print("=" * 70)

    print(f"Gold images: {len(gold_paths)}")

    print(f"Prototype images: {len(prototype_paths)}")

    print("\nPretrained DINOv2:")

    print(f"Mean top-1 similarity: " f"{pretrained_top1_mean:.6f}")

    print(f"Mean all-pairs similarity: " f"{pretrained_mean_similarity:.6f}")

    print("\nTrained projection:")

    print(f"Mean top-1 similarity: " f"{trained_top1_mean:.6f}")

    print(f"Mean all-pairs similarity: " f"{trained_mean_similarity:.6f}")

    print(f"\nSummary saved:\n{SUMMARY_CSV}")


# ============================================================
# MAIN
# ============================================================


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # COLLECT IMAGES
    # --------------------------------------------------------

    gold_paths = collect_images(GOLD_IMAGE_DIR)

    prototype_paths = collect_images(PROTOTYPE_IMAGE_DIR)

    print("\nDataset information")
    print("-" * 50)

    print(f"Gold images: {len(gold_paths)}")

    print(f"Prototype images: {len(prototype_paths)}")

    if not gold_paths:

        raise ValueError("No Gold images were found.")

    if not prototype_paths:

        raise ValueError("No Prototype images were found.")

    # --------------------------------------------------------
    # TRANSFORM
    # --------------------------------------------------------

    transform = get_validation_transform()

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # PRETRAINED DINOv2
    # --------------------------------------------------------

    pretrained_gold, pretrained_gold_paths = extract_embeddings(
        model=model,
        image_paths=gold_paths,
        transform=transform,
        method="pretrained",
        batch_size=BATCH_SIZE,
    )

    pretrained_prototype, pretrained_prototype_paths = extract_embeddings(
        model=model,
        image_paths=prototype_paths,
        transform=transform,
        method="pretrained",
        batch_size=BATCH_SIZE,
    )

    pretrained_similarity = calculate_similarity(
        pretrained_gold,
        pretrained_prototype,
    )

    save_top_k_results(
        similarity_matrix=pretrained_similarity,
        gold_paths=pretrained_gold_paths,
        prototype_paths=pretrained_prototype_paths,
        output_path=PRETRAINED_CSV,
        method="pretrained",
    )

    # --------------------------------------------------------
    # TRAINED PROJECTION
    # --------------------------------------------------------

    trained_gold, trained_gold_paths = extract_embeddings(
        model=model,
        image_paths=gold_paths,
        transform=transform,
        method="trained",
        batch_size=BATCH_SIZE,
    )

    trained_prototype, trained_prototype_paths = extract_embeddings(
        model=model,
        image_paths=prototype_paths,
        transform=transform,
        method="trained",
        batch_size=BATCH_SIZE,
    )

    trained_similarity = calculate_similarity(
        trained_gold,
        trained_prototype,
    )

    save_top_k_results(
        similarity_matrix=trained_similarity,
        gold_paths=trained_gold_paths,
        prototype_paths=trained_prototype_paths,
        output_path=TRAINED_CSV,
        method="trained",
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    save_summary(
        pretrained_similarity=pretrained_similarity,
        trained_similarity=trained_similarity,
        gold_paths=gold_paths,
        prototype_paths=prototype_paths,
    )

    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    del pretrained_gold
    del pretrained_prototype

    del trained_gold
    del trained_prototype

    del pretrained_similarity
    del trained_similarity

    del model

    gc.collect()

    if DEVICE.type == "cuda":

        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # COMPLETED
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)

    print("\nGenerated files:")

    print(f"1. {PRETRAINED_CSV}")
    print(f"2. {TRAINED_CSV}")
    print(f"3. {SUMMARY_CSV}")

    print(
        "\nImportant: These files show similarity rankings. "
        "They do not represent verified matching accuracy "
        "because Gold-to-Prototype ground-truth pairs "
        "have not been provided."
    )


if __name__ == "__main__":

    main()
