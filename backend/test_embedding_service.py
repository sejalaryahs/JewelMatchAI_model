import numpy as np

from backend.database.supabase import supabase
from backend.embedding_service import JewelleryEmbeddingService


def main():

    print("Starting embedding service test...")

    # Find one real jewellery record with an image.
    response = (
        supabase.table("jewellery")
        .select("id, name, collection, image_path")
        .in_("collection", ["Gold", "Prototype"])
        .not_.is_("image_path", "null")
        .limit(1)
        .execute()
    )

    records = response.data or []

    if not records:
        raise RuntimeError("No jewellery records with images were found.")

    record = records[0]

    print("\nSelected jewellery:")
    print("ID:", record["id"])
    print("Name:", record["name"])
    print("Collection:", record["collection"])
    print("Image path:", record["image_path"])

    # Load the model only once.
    service = JewelleryEmbeddingService()

    # Generate embedding without claiming a queue job.
    image_bytes = service.download_image(record["image_path"])

    import tempfile

    with tempfile.TemporaryDirectory(prefix="jewellery_test_") as temp_directory:

        image = service.prepare_image(
            image_bytes,
            temp_directory,
        )

        embedding = service.generate_embedding(image)

    print("\nEmbedding generated successfully.")

    print("Shape:", embedding.shape)
    print("Data type:", embedding.dtype)
    print("Finite values:", np.all(np.isfinite(embedding)))
    print("L2 norm:", float(np.linalg.norm(embedding)))

    # Save to the existing embedding table.
    service.save_embedding(
        record["id"],
        embedding,
    )

    # Verify that the embedding is stored correctly.
    is_valid = service.has_valid_embedding(record["id"])

    if not is_valid:
        raise RuntimeError("Embedding was saved but verification failed.")

    print("\nSUCCESS: Embedding saved and verified.")
    print("Jewellery ID:", record["id"])


if __name__ == "__main__":
    main()
