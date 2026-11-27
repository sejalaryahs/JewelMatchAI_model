import logging
import os
import tempfile

from pathlib import Path

from flask import (
    Flask,
    jsonify,
    request,
)
from flask_cors import CORS
from PIL import Image, ImageOps

from backend.matching_service import JewelleryMatchingService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger(__name__)

app = Flask(__name__)

CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

TOP_K = 12

SUPPORTED_QUERY_TYPES = {
    "gold",
    "prototype",
    "all",
}

matching_service = None


def initialize_service():

    global matching_service

    if matching_service is None:
        logger.info("Loading Matching Service")
        matching_service = JewelleryMatchingService()

    return matching_service


@app.route("/", methods=["GET"])
def home():

    return jsonify(
        {
            "success": True,
            "service": "Jewellery Matching API",
            "status": "running",
            "model": "jewellery_model3_onnx_v1",
            "runtime": "ONNX Runtime",
            "embedding_dimension": 512,
            "top_k": TOP_K,
            "database": "Supabase",
            "supported_query_types": [
                "gold",
                "prototype",
                "all",
            ],
            "matching_directions": {
                "gold": "Gold query -> Prototype results",
                "prototype": "Prototype query -> Gold results",
                "all": "Gold and Prototype results",
            },
        }
    )


@app.route("/api/match", methods=["POST"])
def match_jewellery():

    try:

        if matching_service is None:
            initialize_service()

        if "image" not in request.files:
            return (
                jsonify(
                    {
                        "success": False,
                        "message": "No image was uploaded.",
                    }
                ),
                400,
            )

        uploaded_file = request.files["image"]

        if not uploaded_file or not uploaded_file.filename:
            return (
                jsonify(
                    {
                        "success": False,
                        "message": "Please select an image.",
                    }
                ),
                400,
            )

        query_type = (
            request.form.get(
                "query_type",
                "gold",
            )
            .strip()
            .lower()
        )

        if query_type not in SUPPORTED_QUERY_TYPES:
            return (
                jsonify(
                    {
                        "success": False,
                        "message": (
                            "Invalid query_type. " "Use gold, prototype or all."
                        ),
                    }
                ),
                400,
            )

        with tempfile.TemporaryDirectory() as temp_dir:

            image_path = Path(temp_dir) / "query.jpg"

            try:

                image = Image.open(uploaded_file.stream)

                image = ImageOps.exif_transpose(image)
                image = image.convert("RGB")

                image.save(
                    image_path,
                    format="JPEG",
                    quality=95,
                )

            except Exception as error:

                logger.exception("Invalid uploaded image")

                return (
                    jsonify(
                        {
                            "success": False,
                            "message": "The uploaded file is not a valid image.",
                            "error": str(error),
                        }
                    ),
                    400,
                )

            results = matching_service.match_image(
                image_path=str(image_path),
                query_type=query_type,
                top_k=TOP_K,
            )

        return (
            jsonify(
                {
                    "success": True,
                    "query_type": query_type,
                    "total_results": len(results),
                    "results": results,
                }
            ),
            200,
        )

    except ValueError as error:

        return (
            jsonify(
                {
                    "success": False,
                    "message": str(error),
                }
            ),
            400,
        )

    except Exception as error:

        logger.exception("Matching request failed")

        return (
            jsonify(
                {
                    "success": False,
                    "message": "An error occurred while matching jewellery.",
                    "error": str(error),
                }
            ),
            500,
        )


@app.errorhandler(413)
def file_too_large(error):

    return (
        jsonify(
            {
                "success": False,
                "message": "Image size exceeds the 10 MB limit.",
            }
        ),
        413,
    )


@app.route("/health", methods=["GET"])
def health():

    return (
        jsonify(
            {
                "success": True,
                "status": "healthy",
                "service": "matching-api",
            }
        ),
        200,
    )


if __name__ == "__main__":

    port = int(os.getenv("MATCHING_API_PORT", "5002"))

    initialize_service()

    logger.info(
        "Starting Jewellery Matching API on port %s",
        port,
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False,
    )
