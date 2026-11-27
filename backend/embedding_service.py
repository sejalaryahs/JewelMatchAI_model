import gc
import logging
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from backend.config import IMAGE_SIZE, EMBEDDING_DIM
from backend.database.supabase import (
    supabase,
    get_storage_bucket,
)
from backend.model_loader import ModelLoader
from backend.segmentation import segment_jewellery
from training.augmentations import get_validation_transform

logger = logging.getLogger(__name__)

JEWELLERY_TABLE = "jewellery"
EMBEDDING_TABLE = "jewellery_embeddings_v3"

MODEL_VERSION = "jewellery_model3_onnx_v1"
EMBEDDING_DIMENSION = 512

SUPPORTED_COLLECTIONS = {"Gold", "Prototype"}


class JewelleryEmbeddingService:

    def __init__(self):

        logger.info("Initializing Embedding Service")

        self.client = supabase
        self.bucket = get_storage_bucket()

        self.model_loader = ModelLoader()
        self.model_loader.load_model()

        self.transform = get_validation_transform()

        logger.info("Embedding Service initialized")

    # -----------------------------------------------------
    # FETCH CURRENT JEWELLERY RECORD
    # -----------------------------------------------------

    def get_jewellery(self, jewellery_id):

        response = (
            self.client.table(JEWELLERY_TABLE)
            .select("*")
            .eq("id", str(jewellery_id))
            .limit(1)
            .execute()
        )

        records = response.data or []

        return records[0] if records else None

    # -----------------------------------------------------
    # CHECK WHETHER A VALID EMBEDDING ALREADY EXISTS
    # -----------------------------------------------------

    def has_valid_embedding(self, jewellery_id):

        response = (
            self.client.table(EMBEDDING_TABLE)
            .select("embedding_model, embedding_dimension, embedding")
            .eq("jewellery_id", str(jewellery_id))
            .eq("embedding_model", MODEL_VERSION)
            .eq("embedding_dimension", EMBEDDING_DIMENSION)
            .limit(1)
            .execute()
        )

        records = response.data or []

        if not records:
            return False

        embedding = records[0].get("embedding")

        try:

            if isinstance(embedding, str):
                import json

                embedding = json.loads(embedding)

            embedding = np.asarray(
                embedding,
                dtype=np.float32,
            ).reshape(-1)

            if embedding.shape != (EMBEDDING_DIMENSION,):
                return False

            if not np.all(np.isfinite(embedding)):
                return False

            norm = np.linalg.norm(embedding)

            return norm > 0 and abs(norm - 1.0) <= 1e-3

        except Exception:

            logger.exception(
                "Embedding validation failed for %s",
                jewellery_id,
            )

            return False

    # -----------------------------------------------------
    # DOWNLOAD IMAGE FROM SUPABASE STORAGE
    # -----------------------------------------------------

    def download_image(self, image_path):

        if not image_path:
            raise ValueError("Image path is missing")

        image_bytes = self.client.storage.from_(self.bucket).download(image_path)

        if not image_bytes:
            raise ValueError("Downloaded image is empty")

        return image_bytes

    # -----------------------------------------------------
    # PREPARE IMAGE
    # -----------------------------------------------------

    def prepare_image(self, image_bytes, temp_dir):

        original_path = Path(temp_dir) / "original.jpg"
        segmented_path = Path(temp_dir) / "segmented.jpg"

        from io import BytesIO

        with Image.open(BytesIO(image_bytes)) as image:

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

            image.save(
                original_path,
                format="JPEG",
                quality=95,
            )

        segment_jewellery(
            str(original_path),
            str(segmented_path),
        )

        with Image.open(segmented_path) as image:

            image = image.convert("RGB")

            if image.size != (IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(
                    f"Expected {IMAGE_SIZE}x{IMAGE_SIZE} image, "
                    f"received {image.size}"
                )

            tensor = self.transform(image)

        return tensor.unsqueeze(0).cpu().numpy().astype(np.float32)

    # -----------------------------------------------------
    # GENERATE EMBEDDING
    # -----------------------------------------------------

    def generate_embedding(self, pixel_values):

        embedding = self.model_loader.get_embeddings(pixel_values)

        embedding = np.asarray(
            embedding,
            dtype=np.float32,
        )

        if embedding.ndim == 2:

            if embedding.shape[0] != 1:
                raise ValueError("Expected one embedding")

            embedding = embedding[0]

        if embedding.shape != (EMBEDDING_DIMENSION,):
            raise ValueError(f"Incorrect embedding dimension: {embedding.shape}")

        if not np.all(np.isfinite(embedding)):
            raise ValueError("Embedding contains NaN or infinity")

        norm = float(np.linalg.norm(embedding))

        if norm <= 0:
            raise ValueError("Embedding norm is zero")

        embedding = embedding / norm

        if abs(float(np.linalg.norm(embedding)) - 1.0) > 1e-3:
            raise ValueError("Embedding normalization failed")

        return embedding.astype(np.float32)

    # -----------------------------------------------------
    # ATOMIC SAVE WITH SOURCE IMAGE CHECK
    # -----------------------------------------------------

    def save_embedding(
        self,
        jewellery_id,
        expected_image_path,
        embedding,
    ):

        response = self.client.rpc(
            "save_jewellery_embedding_if_current",
            {
                "p_jewellery_id": str(jewellery_id),
                "p_expected_image_path": expected_image_path,
                "p_embedding_model": MODEL_VERSION,
                "p_embedding_dimension": EMBEDDING_DIMENSION,
                "p_embedding": embedding.tolist(),
            },
        ).execute()

        result = response.data

        if isinstance(result, list) and result:
            result = result[0]

        if isinstance(result, dict):
            saved = result.get("saved")
        else:
            saved = result

        if saved is not True:
            raise RuntimeError(
                "Image changed during embedding generation. "
                "The generated embedding was not saved."
            )

        logger.info(
            "Embedding saved for jewellery %s",
            jewellery_id,
        )

    # -----------------------------------------------------
    # PROCESS ONE JOB
    # -----------------------------------------------------

    def process_job(self, job):

        jewellery_id = job.get("jewellery_id")

        if not jewellery_id:
            raise ValueError("Job has no jewellery_id")

        logger.info(
            "Processing jewellery %s",
            jewellery_id,
        )

        # Always retrieve the latest database record.
        jewellery = self.get_jewellery(jewellery_id)

        if not jewellery:
            raise ValueError(f"Jewellery record not found: {jewellery_id}")

        collection = jewellery.get("collection")

        if collection not in SUPPORTED_COLLECTIONS:
            logger.info(
                "Skipping unsupported collection: %s",
                collection,
            )

            return {"status": "skipped"}

        image_path = jewellery.get("image_path")

        if not image_path:
            raise ValueError("Jewellery image_path is empty")

        # Do not skip based only on the presence of an old
        # embedding. A changed image may need a new embedding.
        image_bytes = self.download_image(image_path)

        with tempfile.TemporaryDirectory() as temp_dir:

            pixel_values = self.prepare_image(
                image_bytes,
                temp_dir,
            )

            embedding = self.generate_embedding(pixel_values)

            # Atomic SQL check: image_path must still match
            # the image used to generate this embedding.
            self.save_embedding(
                jewellery_id=jewellery_id,
                expected_image_path=image_path,
                embedding=embedding,
            )

        del pixel_values
        del embedding

        gc.collect()

        return {"status": "completed"}
