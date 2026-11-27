from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from training.config import (
    GOLD_SEGMENTED_DIR,
    PROTOTYPE_SEGMENTED_DIR,
    IMAGE_EXTENSIONS,
)

from training.augmentations import TwoViewTransform

# ============================================================
# DATASET
# ============================================================


class JewelleryDataset(Dataset):

    def __init__(
        self,
        transform=None,
    ):

        self.transform = transform if transform is not None else TwoViewTransform()

        self.samples = []

        self._load_samples()

    # ========================================================
    # FIND IMAGES
    # ========================================================

    @staticmethod
    def find_images(directory: Path) -> list[Path]:

        directory = Path(directory)

        if not directory.exists():

            return []

        images = []

        for path in directory.rglob("*"):

            if not path.is_file():

                continue

            if path.suffix.lower() not in IMAGE_EXTENSIONS:

                continue

            images.append(path)

        return sorted(images)

    # ========================================================
    # LOAD DATASET
    # ========================================================

    def _load_samples(self):

        # Load segmented gold images.
        gold_images = self.find_images(GOLD_SEGMENTED_DIR)

        # Load segmented prototype images.
        prototype_images = self.find_images(PROTOTYPE_SEGMENTED_DIR)

        # Both domains must contain images.
        if not gold_images:

            raise FileNotFoundError(
                "No segmented gold images found.\n"
                f"Directory: {GOLD_SEGMENTED_DIR}\n"
                "Run the dataset segmentation script first."
            )

        if not prototype_images:

            raise FileNotFoundError(
                "No segmented prototype images found.\n"
                f"Directory: {PROTOTYPE_SEGMENTED_DIR}\n"
                "Run the dataset segmentation script first."
            )

        # Add gold images.
        for path in gold_images:

            self.samples.append(
                {
                    "path": path,
                    "domain": 0,
                }
            )

        # Add prototype images.
        for path in prototype_images:

            self.samples.append(
                {
                    "path": path,
                    "domain": 1,
                }
            )

        # Display dataset information.
        print()

        print("=" * 60)

        print("JEWELLERY DATASET")

        print("=" * 60)

        print("Image source: Segmented")

        print(
            "Gold directory:",
            GOLD_SEGMENTED_DIR,
        )

        print(
            "Prototype directory:",
            PROTOTYPE_SEGMENTED_DIR,
        )

        print(
            "Gold images:",
            len(gold_images),
        )

        print(
            "Prototype images:",
            len(prototype_images),
        )

        print(
            "Total images:",
            len(self.samples),
        )

        print("=" * 60)

    # ========================================================
    # LENGTH
    # ========================================================

    def __len__(self):

        return len(self.samples)

    # ========================================================
    # GET ITEM
    # ========================================================

    def __getitem__(self, index):

        sample = self.samples[index]

        image_path = sample["path"]

        domain = sample["domain"]

        try:

            with Image.open(image_path) as image:

                # Apply EXIF orientation.
                image = ImageOps.exif_transpose(image)

                # Convert to RGB.
                image = image.convert("RGB")

                # Keep image independent of file handle.
                image = image.copy()

        except Exception as error:

            raise RuntimeError(f"Could not read image: {image_path}") from error

        # Generate two independently augmented views.
        view1, view2 = self.transform(image)

        return {
            "view1": view1,
            "view2": view2,
            "domain": torch.tensor(
                domain,
                dtype=torch.long,
            ),
            "path": str(image_path),
        }


# ============================================================
# TEST DATASET
# ============================================================

if __name__ == "__main__":

    print()
    print("Testing Jewellery Dataset")
    print("=" * 60)

    dataset = JewelleryDataset()

    print()

    print(
        "Dataset length:",
        len(dataset),
    )

    if len(dataset) > 0:

        sample = dataset[0]

        print()

        print(
            "First image:",
            sample["path"],
        )

        print(
            "View 1 shape:",
            sample["view1"].shape,
        )

        print(
            "View 2 shape:",
            sample["view2"].shape,
        )

        print(
            "View 1 dtype:",
            sample["view1"].dtype,
        )

        print(
            "View 2 dtype:",
            sample["view2"].dtype,
        )

        print(
            "Domain:",
            sample["domain"].item(),
        )

        print()

        print("Dataset test completed successfully.")

    else:

        print()

        print("ERROR: Dataset contains no images.")
