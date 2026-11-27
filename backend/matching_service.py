
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from backend.config import EMBEDDING_DIM, IMAGE_SIZE
from backend.database.supabase import (
    supabase,
    get_public_image_url,
)
from backend.model_loader import ModelLoader
from backend.matcher import JewelleryMatcher
from backend.segmentation import segment_jewellery
from training.augmentations import get_validation_transform


logger = logging.getLogger(__name__)

JEWELLERY_TABLE = "jewellery"
EMBEDDING_TABLE = "jewellery_embeddings_v3"

EMBEDDING_MODEL = "jewellery_model3_onnx_v1"
EMBEDDING_DIMENSION = 512

TOP_K = 12
PAGE_SIZE = 500
BATCH_SIZE = 100

COLLECTIONS = ["Gold", "Prototype"]

# Gold query searches Prototype.
# Prototype query searches Gold.
SEARCH_TARGETS = {
    "gold": ["Prototype"],
    "prototype": ["Gold"],
    "all": ["Gold", "Prototype"],
}


class JewelleryMatchingService:

    def __init__(self):
        logger.info("Initializing Jewellery Matching Service")

        self.model_loader = ModelLoader()
        self.model_loader.load_model()

        self.transform = get_validation_transform()

        self.matcher = JewelleryMatcher(
            embedding_dim=EMBEDDING_DIMENSION,
            top_k=TOP_K,
        )

        self.client = supabase

        logger.info("Jewellery Matching Service initialized")

    # ---------------------------------------------------------
    # QUERY EMBEDDING
    # ---------------------------------------------------------

    def generate_embedding(self, image_path):

        with tempfile.TemporaryDirectory() as temp_dir:

            segmented_path = Path(temp_dir) / "segmented.jpg"

            segment_jewellery(
                str(image_path),
                str(segmented_path),
            )

            with Image.open(segmented_path) as image:
                image = ImageOps.exif_transpose(image)
                image = image.convert("RGB")

                if image.size != (IMAGE_SIZE, IMAGE_SIZE):
                    raise ValueError(
                        f"Expected image size {(IMAGE_SIZE, IMAGE_SIZE)}, "
                        f"received {image.size}"
                    )

                tensor = self.transform(image)

            pixel_values = (
                tensor.unsqueeze(0)
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            embedding = self.model_loader.get_embeddings(
                pixel_values
            )

            embedding = np.asarray(
                embedding,
                dtype=np.float32,
            )

            if embedding.ndim == 2:
                if embedding.shape[0] != 1:
                    raise ValueError(
                        "Expected one query embedding"
                    )
                embedding = embedding[0]

            if embedding.shape != (EMBEDDING_DIMENSION,):
                raise ValueError(
                    f"Invalid embedding shape: {embedding.shape}"
                )

            if not np.all(np.isfinite(embedding)):
                raise ValueError(
                    "Embedding contains invalid values"
                )

            norm = np.linalg.norm(embedding)

            if norm <= 0:
                raise ValueError("Embedding norm is zero")

            embedding = embedding / norm

            return embedding.astype(np.float32)

    # ---------------------------------------------------------
    # EMBEDDING PARSING
    # ---------------------------------------------------------

    @staticmethod
    def parse_embedding(value):

        if value is None:
            return None

        try:

            if isinstance(value, str):
                value = json.loads(value)

            embedding = np.asarray(
                value,
                dtype=np.float32,
            ).reshape(-1)

            if embedding.shape != (EMBEDDING_DIMENSION,):
                return None

            if not np.all(np.isfinite(embedding)):
                return None

            norm = np.linalg.norm(embedding)

            if norm <= 0:
                return None

            return embedding / norm

        except (ValueError, TypeError, json.JSONDecodeError):
            logger.warning("Could not parse an embedding")
            return None

    # ---------------------------------------------------------
    # FETCH EMBEDDINGS
    # ---------------------------------------------------------

    def fetch_embedding_records(self):

        records = []
        start = 0

        while True:

            response = (
                self.client
                .table(EMBEDDING_TABLE)
                .select(
                    "jewellery_id, embedding_model, "
                    "embedding_dimension, embedding"
                )
                .eq("embedding_model", EMBEDDING_MODEL)
                .eq("embedding_dimension", EMBEDDING_DIMENSION)
                .range(start, start + PAGE_SIZE - 1)
                .execute()
            )

            batch = response.data or []

            if not batch:
                break

            records.extend(batch)

            if len(batch) < PAGE_SIZE:
                break

            start += PAGE_SIZE

        return records

    # ---------------------------------------------------------
    # FETCH JEWELLERY DETAILS
    # ---------------------------------------------------------

    def fetch_jewellery_details(self, jewellery_ids):

        jewellery_records = []

        for start in range(0, len(jewellery_ids), BATCH_SIZE):

            batch_ids = jewellery_ids[
                start:start + BATCH_SIZE
            ]

            response = (
                self.client
                .table(JEWELLERY_TABLE)
                .select("*")
                .in_("id", batch_ids)
                .execute()
            )

            jewellery_records.extend(response.data or [])

        return jewellery_records

    # ---------------------------------------------------------
    # FETCH TARGET COLLECTION EMBEDDINGS
    # ---------------------------------------------------------

    def get_target_embeddings(self, target_collections):

        embedding_records = self.fetch_embedding_records()

        if not embedding_records:
            logger.warning("No embeddings found in Supabase")
            return []

        valid_records = []

        for record in embedding_records:

            embedding = self.parse_embedding(
                record.get("embedding")
            )

            if embedding is None:
                continue

            valid_records.append({
                "jewellery_id": record["jewellery_id"],
                "embedding": embedding,
            })

        jewellery_ids = [
            record["jewellery_id"]
            for record in valid_records
        ]

        if not jewellery_ids:
            return []

        jewellery_records = self.fetch_jewellery_details(
            jewellery_ids
        )

        jewellery_lookup = {
            str(item["id"]): item
            for item in jewellery_records
        }

        results = []

        for record in valid_records:

            jewellery = jewellery_lookup.get(
                str(record["jewellery_id"])
            )

            if not jewellery:
                continue

            collection = jewellery.get("collection")

            if collection not in target_collections:
                continue

            results.append({
                **jewellery,
                "embedding": record["embedding"],
            })

        return results

    # ---------------------------------------------------------
    # MATCHING
    # ---------------------------------------------------------

    def match_image(
        self,
        image_path,
        query_type="gold",
        top_k=TOP_K,
    ):

        query_type = str(query_type).strip().lower()

        if query_type not in SEARCH_TARGETS:
            raise ValueError(
                "query_type must be gold, prototype or all"
            )

        target_collections = SEARCH_TARGETS[query_type]

        logger.info(
            "Query type: %s | Target collections: %s",
            query_type,
            target_collections,
        )

        query_embedding = self.generate_embedding(
            image_path
        )

        target_records = self.get_target_embeddings(
            target_collections
        )

        if not target_records:
            return []

        embeddings = np.asarray(
            [
                item["embedding"]
                for item in target_records
            ],
            dtype=np.float32,
        )

        similarities = np.dot(
            embeddings,
            query_embedding,
        )

        ranked_indices = np.argsort(
            similarities
        )[::-1][:top_k]

        results = []

        for index in ranked_indices:

            item = target_records[int(index)]

            similarity = float(similarities[index])

            image_path_value = item.get("image_path")

            image_url = item.get("image_url")

            if not image_url and image_path_value:
                try:
                    image_url = get_public_image_url(
                        image_path_value
                    )
                except Exception:
                    logger.exception(
                        "Could not create image URL"
                    )

            results.append({
                "id": item.get("id"),
                "design_code": item.get("design_code"),
                "name": item.get("name"),
                "collection": item.get("collection"),
                "type": item.get("type"),
                "description": item.get("description"),
                "image_path": image_path_value,
                "image_url": image_url,
                "similarity": similarity,
                "similarity_percent": round(
                    similarity * 100,
                    2,
                ),
            })

        return results
