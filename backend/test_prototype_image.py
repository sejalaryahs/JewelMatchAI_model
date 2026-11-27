import argparse

from backend.database.supabase import (
    SUPABASE_STORAGE_BUCKET,
    supabase,
)


def main():
    parser = argparse.ArgumentParser(description="Check a Supabase jewellery image.")
    parser.add_argument("jewellery_id")
    jewellery_id = parser.parse_args().jewellery_id

    response = (
        supabase.table("jewellery")
        .select("id,name,collection,image_path")
        .eq("id", jewellery_id)
        .limit(1)
        .execute()
    )
    records = response.data or []

    if not records:
        raise SystemExit("Jewellery record not found.")

    record = records[0]
    image_path = record.get("image_path")
    if not image_path:
        raise SystemExit("Jewellery record has no image_path.")

    image_bytes = (
        supabase.storage.from_(SUPABASE_STORAGE_BUCKET)
        .download(image_path)
    )
    print("Jewellery ID:", record.get("id"))
    print("Name:", record.get("name"))
    print("Collection:", record.get("collection"))
    print("Storage object:", image_path)
    print("Downloaded bytes:", len(image_bytes or b""))


if __name__ == "__main__":
    main()
