from backend.database.supabase import supabase


def main():
    response = (
        supabase.table("jewellery_embeddings_v3")
        .select("jewellery_id,embedding_model,embedding_dimension")
        .limit(10)
        .execute()
    )

    records = response.data or []
    print(f"Embedding records inspected: {len(records)}")

    for record in records:
        print(
            {
                "jewellery_id": record.get("jewellery_id"),
                "embedding_model": record.get("embedding_model"),
                "embedding_dimension": record.get("embedding_dimension"),
            }
        )


if __name__ == "__main__":
    main()
