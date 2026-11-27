from backend.database.supabase import test_supabase_connection


def main():

    result = test_supabase_connection()
    print(result["message"])

    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":

    main()
