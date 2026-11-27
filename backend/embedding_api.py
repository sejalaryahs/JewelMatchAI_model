import logging
import threading

from flask import Flask, jsonify
from flask_cors import CORS

from backend.database.supabase import supabase
from backend.embedding_service import (
    JewelleryEmbeddingService,
    JEWELLERY_TABLE,
    MODEL_VERSION,
    EMBEDDING_DIMENSION,
    SUPPORTED_COLLECTIONS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger(__name__)

app = Flask(__name__)

CORS(app)

PORT = 5003
PAGE_SIZE = 500

service = None
service_lock = threading.Lock()

is_processing = False
processing_lock = threading.Lock()


# -----------------------------------------------------
# INITIALIZE EMBEDDING SERVICE
# -----------------------------------------------------


def initialize_service():

    global service

    if service is None:

        with service_lock:

            if service is None:

                logger.info("Loading Jewellery Embedding Service")

                service = JewelleryEmbeddingService()

                logger.info("Embedding Service initialized")

    return service


# -----------------------------------------------------
# AUTHENTICATION
# -----------------------------------------------------


def authenticate_request():

    from flask import request

    auth_header = request.headers.get("Authorization", "")

    if not auth_header.startswith("Bearer "):
        return False

    token = auth_header.split(" ", 1)[1].strip()

    if not token:
        return False

    try:

        response = supabase.auth.get_user(token)

        return getattr(response, "user", None) is not None

    except Exception:

        logger.warning("Authentication failed", exc_info=True)

        return False


# -----------------------------------------------------
# FETCH ALL JEWELLERY RECORDS
# -----------------------------------------------------


def fetch_jewellery_records():

    records = []
    offset = 0

    while True:

        response = (
            supabase.table(JEWELLERY_TABLE)
            .select("id, collection, image_path")
            .in_("collection", list(SUPPORTED_COLLECTIONS))
            .order("id")
            .range(offset, offset + PAGE_SIZE - 1)
            .execute()
        )

        batch = response.data or []

        records.extend(batch)

        if len(batch) < PAGE_SIZE:
            break

        offset += PAGE_SIZE

    return records


# -----------------------------------------------------
# HOME
# -----------------------------------------------------


@app.route("/", methods=["GET"])
def home():

    return jsonify(
        {
            "success": True,
            "service": "Jewellery Embedding API",
            "status": "running",
            "model": MODEL_VERSION,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "port": PORT,
            "database": "Supabase",
            "mode": "Manual generation",
        }
    )


# -----------------------------------------------------
# HEALTH
# -----------------------------------------------------


@app.route("/health", methods=["GET"])
def health():

    return jsonify(
        {
            "success": True,
            "status": "healthy",
            "service": "embedding-api",
        }
    )


# -----------------------------------------------------
# GENERATE MISSING EMBEDDINGS
# -----------------------------------------------------


@app.route(
    "/api/embeddings/generate-missing",
    methods=["POST"],
)
def generate_missing_embeddings():

    global is_processing

    from flask import request

    if not authenticate_request():

        return (
            jsonify(
                {
                    "success": False,
                    "message": "Authentication required. Please sign in again.",
                }
            ),
            401,
        )

    with processing_lock:

        if is_processing:

            return (
                jsonify(
                    {
                        "success": False,
                        "status": "processing",
                        "message": "Embedding generation is already running.",
                    }
                ),
                409,
            )

        is_processing = True

    try:

        logger.info("Starting manual embedding generation")

        embedding_service = initialize_service()

        records = fetch_jewellery_records()

        results = {
            "total_records": len(records),
            "already_present": 0,
            "generated": 0,
            "skipped": 0,
            "failed": 0,
            "errors": [],
        }

        for record in records:

            jewellery_id = str(record["id"])
            image_path = record.get("image_path")

            logger.info("Checking jewellery %s", jewellery_id)

            try:

                if not image_path:

                    results["skipped"] += 1

                    results["errors"].append(
                        {
                            "jewellery_id": jewellery_id,
                            "reason": "Image path is missing",
                        }
                    )

                    continue

                # Check existing Model 3 embedding.
                if embedding_service.has_valid_embedding(jewellery_id):

                    results["already_present"] += 1

                    logger.info(
                        "Valid embedding exists. Skipping %s",
                        jewellery_id,
                    )

                    continue

                # Generate only if missing or invalid.
                result = embedding_service.process_job(
                    {
                        "jewellery_id": jewellery_id,
                    }
                )

                if result.get("status") == "completed":

                    results["generated"] += 1

                else:

                    results["skipped"] += 1

            except Exception as error:

                logger.exception(
                    "Failed processing jewellery %s",
                    jewellery_id,
                )

                results["failed"] += 1

                results["errors"].append(
                    {
                        "jewellery_id": jewellery_id,
                        "reason": str(error),
                    }
                )

        results["success"] = results["failed"] == 0
        results["status"] = "completed"

        logger.info("Embedding generation completed")

        return jsonify(results), 200

    except Exception as error:

        logger.exception("Embedding API failed")

        return (
            jsonify(
                {
                    "success": False,
                    "status": "failed",
                    "message": str(error),
                }
            ),
            500,
        )

    finally:

        with processing_lock:
            is_processing = False


# -----------------------------------------------------
# START SERVER
# -----------------------------------------------------

if __name__ == "__main__":

    logger.info(
        "Starting Jewellery Embedding API on port %s",
        PORT,
    )

    app.run(
        host="0.0.0.0",
        port=PORT,
        debug=False,
        threaded=True,
    )
