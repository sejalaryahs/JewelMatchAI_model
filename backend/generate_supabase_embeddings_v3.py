import gc
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from backend.config import IMAGE_SIZE
from backend.database.supabase import (
    supabase,
    SUPABASE_STORAGE_BUCKET,
)
from backend.model_loader import ModelLoader
from backend.segmentation import segment_jewellery
from training.augmentations import get_validation_transform

# ============================================================
# CONFIGURATION
# ============================================================

JEWELLERY_TABLE = "jewellery"
EMBEDDINGS_TABLE = "jewellery_embeddings_v3"

# IMPORTANT:
# Use this exact identifier in matching_service.py too.
MODEL_VERSION = "jewellery_model3_onnx_v1"

EMBEDDING_DIMENSION = 512

COLLECTIONS_TO_PROCESS = [
    "Gold",
    "Prototype",
]

PAGE_SIZE = 100


# ============================================================
# LOAD ONNX MODEL
# ============================================================


def load_model():

    print()
    print("=" * 60)
    print("LOADING JEWELLERY MODEL 3 - ONNX")
    print("=" * 60)

    model_loader = ModelLoader()

    # Load the ONNX Runtime session.
    model_loader.load_model()

    print()
    print("ONNX model loaded successfully.")
    print("Runtime: ONNX Runtime")
    print("Embedding dimension:", EMBEDDING_DIMENSION)

    return model_loader


# ============================================================
# LOAD VALIDATION TRANSFORM
# ============================================================


def load_transform():

    print()
    print("Loading validation transformation...")

    transform = get_validation_transform()

    print("Validation transformation loaded.")

    return transform


# ============================================================
# FETCH JEWELLERY RECORDS
# ============================================================


def fetch_jewellery_records():

    print()
    print("=" * 60)
    print("FETCHING JEWELLERY RECORDS")
    print("=" * 60)

    records = []
    start = 0

    while True:

        end = start + PAGE_SIZE - 1

        response = (
            supabase.table(JEWELLERY_TABLE)
            .select(
                "id,"
                "name,"
                "collection,"
                "type,"
                "image_path,"
                "image_url,"
                "design_code"
            )
            .in_(
                "collection",
                COLLECTIONS_TO_PROCESS,
            )
            .order("id")
            .range(start, end)
            .execute()
        )

        page_records = response.data or []

        if not page_records:
            break

        records.extend(page_records)

        print(f"Fetched {len(page_records)} records " f"(total: {len(records)})")

        if len(page_records) < PAGE_SIZE:
            break

        start += PAGE_SIZE

    gold_count = sum(1 for record in records if record.get("collection") == "Gold")

    prototype_count = sum(
        1 for record in records if record.get("collection") == "Prototype"
    )

    print()
    print("Total jewellery records:", len(records))
    print("Gold records:", gold_count)
    print("Prototype records:", prototype_count)

    return records


# ============================================================
# DOWNLOAD IMAGE FROM SUPABASE STORAGE
# ============================================================


def download_image(image_path):

    if not image_path:
        raise ValueError("Jewellery record does not contain image_path.")

    print("Downloading:", image_path)

    response = supabase.storage.from_(SUPABASE_STORAGE_BUCKET).download(image_path)

    if not response:
        raise ValueError(f"Empty image response: {image_path}")

    return response


# ============================================================
# PREPARE IMAGE
# ============================================================


def prepare_image(image_bytes):

    with tempfile.TemporaryDirectory(
        prefix="jewellery_embedding_onnx_"
    ) as temp_directory:

        temp_directory = Path(temp_directory)

        original_path = temp_directory / "original_image.jpg"

        segmented_path = temp_directory / "segmented_image.jpg"

        # Save downloaded image.
        with open(original_path, "wb") as file:
            file.write(image_bytes)

        # Apply EXIF orientation.
        with Image.open(original_path) as image:

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

            image.save(
                original_path,
                format="JPEG",
                quality=95,
            )

        # Segment jewellery.
        segment_jewellery(
            input_path=original_path,
            output_path=segmented_path,
        )

        if not segmented_path.exists():
            raise FileNotFoundError("Segmentation did not generate an output image.")

        # Load segmented image.
        with Image.open(segmented_path) as image:

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
            image = image.copy()

        expected_size = (
            IMAGE_SIZE,
            IMAGE_SIZE,
        )

        if image.size != expected_size:

            raise ValueError(
                f"Incorrect segmented image size: {image.size}. "
                f"Expected: {expected_size}."
            )

        return image


# ============================================================
# GENERATE EMBEDDING USING ONNX
# ============================================================


def generate_embedding(
    model_loader,
    image,
    transform,
):

    # Apply the same validation transform used during training.
    tensor = transform(image)

    expected_shape = (
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    if tuple(tensor.shape) != expected_shape:

        raise ValueError(f"Unexpected tensor shape: {tuple(tensor.shape)}")

    # Convert to NumPy for ONNX Runtime.
    input_array = tensor.unsqueeze(0).cpu().numpy().astype(np.float32)

    # Expected ONNX input:
    # (1, 3, 224, 224)

    if input_array.shape != (
        1,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
    ):

        raise ValueError(f"Incorrect ONNX input shape: {input_array.shape}")

    # ONNX inference.
    output = model_loader.get_embeddings(input_array)

    embedding = np.asarray(
        output,
        dtype=np.float32,
    ).reshape(-1)

    # Validate dimension.
    if embedding.shape != (EMBEDDING_DIMENSION,):

        raise ValueError(
            f"Incorrect embedding dimension: {embedding.shape}. "
            f"Expected: ({EMBEDDING_DIMENSION},)."
        )

    # Validate finite values.
    if not np.isfinite(embedding).all():

        raise ValueError("Embedding contains NaN or infinite values.")

    # L2 normalization.
    norm = np.linalg.norm(embedding)

    if norm <= 0:

        raise ValueError("Embedding norm is zero.")

    embedding = embedding / norm

    if not np.isclose(
        np.linalg.norm(embedding),
        1.0,
        atol=1e-5,
    ):

        raise ValueError("Embedding normalization failed.")

    return embedding.astype(np.float32)


# ============================================================
# SAVE EMBEDDING TO SUPABASE
# ============================================================


def save_embedding(
    jewellery_id,
    embedding,
):

    if embedding.shape != (EMBEDDING_DIMENSION,):

        raise ValueError("Cannot save embedding with incorrect dimension.")

    if not np.isfinite(embedding).all():

        raise ValueError("Cannot save invalid embedding.")

    payload = {
        "jewellery_id": str(jewellery_id),
        "embedding_model": MODEL_VERSION,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "embedding": embedding.tolist(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    response = (
        supabase.table(EMBEDDINGS_TABLE)
        .upsert(
            payload,
            on_conflict="jewellery_id",
        )
        .execute()
    )

    return response


# ============================================================
# PROCESS SINGLE JEWELLERY RECORD
# ============================================================


def process_record(
    record,
    model_loader,
    transform,
):

    jewellery_id = record.get("id")

    name = record.get("name", "Unnamed")

    collection = record.get(
        "collection",
        "Unknown",
    )

    image_path = record.get("image_path")

    print()
    print("-" * 60)

    print("Jewellery ID:", jewellery_id)
    print("Name:", name)
    print("Collection:", collection)
    print("Image path:", image_path)

    if not jewellery_id:
        raise ValueError("Jewellery record is missing its ID.")

    if not image_path:
        raise ValueError("Jewellery record is missing image_path.")

    # Download.
    image_bytes = download_image(image_path)

    # Segment and prepare.
    image = prepare_image(image_bytes)

    # Generate ONNX embedding.
    embedding = generate_embedding(
        model_loader=model_loader,
        image=image,
        transform=transform,
    )

    # Save.
    save_embedding(
        jewellery_id=jewellery_id,
        embedding=embedding,
    )

    print()
    print("Embedding saved successfully.")
    print("Model:", MODEL_VERSION)
    print("Dimension:", embedding.shape)

    print(
        "Embedding norm:",
        float(np.linalg.norm(embedding)),
    )

    return True


# ============================================================
# VERIFY SAVED EMBEDDING
# ============================================================


def verify_embedding(jewellery_id):

    print()
    print("Verifying saved embedding...")

    response = (
        supabase.table(EMBEDDINGS_TABLE)
        .select("jewellery_id," "embedding_model," "embedding_dimension," "embedding")
        .eq(
            "jewellery_id",
            str(jewellery_id),
        )
        .limit(1)
        .execute()
    )

    records = response.data or []

    if not records:
        raise ValueError("Embedding was not found in Supabase.")

    record = records[0]

    embedding = np.asarray(
        record["embedding"],
        dtype=np.float32,
    )

    print("Jewellery ID:", record["jewellery_id"])
    print("Saved model:", record["embedding_model"])
    print("Saved dimension:", record["embedding_dimension"])
    print("Retrieved shape:", embedding.shape)

    print(
        "Retrieved norm:",
        float(np.linalg.norm(embedding)),
    )

    if record["embedding_model"] != MODEL_VERSION:
        raise ValueError("Saved embedding has an unexpected model identifier.")

    if int(record["embedding_dimension"]) != EMBEDDING_DIMENSION:
        raise ValueError("Saved embedding has an incorrect dimension.")

    if embedding.shape != (EMBEDDING_DIMENSION,):
        raise ValueError("Saved embedding has incorrect shape.")

    if not np.isfinite(embedding).all():
        raise ValueError("Saved embedding contains invalid values.")

    if not np.isclose(
        np.linalg.norm(embedding),
        1.0,
        atol=1e-5,
    ):
        raise ValueError("Saved embedding is not normalized.")

    print("Verification successful.")

    return True


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print("=" * 70)
    print("MODEL 3 - ONNX SUPABASE EMBEDDING GENERATOR")
    print("=" * 70)

    # Load ONNX model once.
    model_loader = load_model()

    # Load preprocessing once.
    transform = load_transform()

    # Fetch Gold and Prototype records.
    records = fetch_jewellery_records()

    if not records:

        print("No Gold or Prototype records found.")
        return

    successful = 0
    failed = 0

    first_successful_id = None

    total = len(records)

    print()
    print("=" * 70)
    print("STARTING ONNX EMBEDDING GENERATION")
    print("=" * 70)

    for index, record in enumerate(
        records,
        start=1,
    ):

        print()
        print(f"Processing {index}/{total}")

        try:

            process_record(
                record=record,
                model_loader=model_loader,
                transform=transform,
            )

            successful += 1

            if first_successful_id is None:
                first_successful_id = record["id"]

        except Exception as error:

            failed += 1

            print()
            print(
                "ERROR processing record:",
                record.get("id"),
            )

            print("Error:", error)

        finally:

            gc.collect()

    # Summary.
    print()
    print("=" * 70)
    print("EMBEDDING GENERATION SUMMARY")
    print("=" * 70)

    print("Total records:", total)
    print("Successful:", successful)
    print("Failed:", failed)
    print("Model:", MODEL_VERSION)
    print("Embedding dimension:", EMBEDDING_DIMENSION)

    # Verify first successful record.
    if first_successful_id is not None:

        try:

            verify_embedding(first_successful_id)

        except Exception as error:

            print()
            print("Verification error:", error)

    print()
    print("=" * 70)
    print("PROCESS COMPLETED")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
