import argparse
import logging
import os
import signal
import threading
import time

from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

from backend.database.supabase import supabase
from backend.embedding_service import JewelleryEmbeddingService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger(__name__)

JOB_TABLE = "jewellery_embedding_jobs"

POLL_INTERVAL = int(os.getenv("WORKER_POLL_INTERVAL", "10"))
MAX_ATTEMPTS = int(os.getenv("WORKER_MAX_ATTEMPTS", "5"))
STALE_LOCK_MINUTES = int(os.getenv("WORKER_STALE_LOCK_MINUTES", "60"))

RETRY_DELAYS = [60, 300, 900, 1800]

stop_event = threading.Event()


def utc_now():

    return datetime.now(timezone.utc).isoformat()


class JewelleryEmbeddingWorker:

    def __init__(self):

        self.client = supabase

        logger.info("Initializing Jewellery Embedding Worker")

        self.service = JewelleryEmbeddingService()

        logger.info("Worker initialized")

    # -----------------------------------------------------
    # CLAIM JOB
    # -----------------------------------------------------

    def claim_job(self):

        response = self.client.rpc("claim_jewellery_embedding_job").execute()

        jobs = response.data or []

        if not jobs:
            return None

        job = jobs[0]

        return {
            "id": job.get("job_id"),
            "jewellery_id": job.get("jewellery_id"),
            "name": job.get("name"),
            "collection": job.get("collection"),
            "type": job.get("jewellery_type"),
            "image_path": job.get("image_path"),
            "attempts": job.get("attempts", 1),
        }

    # -----------------------------------------------------
    # UPDATE JOB
    # -----------------------------------------------------

    def update_job(self, job_id, values):

        (
            self.client.table(JOB_TABLE)
            .update(values)
            .eq("id", job_id)
            .eq("status", "processing")
            .execute()
        )

    # -----------------------------------------------------
    # COMPLETE
    # -----------------------------------------------------

    def mark_completed(self, job):

        self.update_job(
            job["id"],
            {
                "status": "completed",
                "locked_at": None,
                "last_error": None,
                "updated_at": utc_now(),
            },
        )

        logger.info(
            "Completed jewellery %s",
            job["jewellery_id"],
        )

    # -----------------------------------------------------
    # FAILURE AND RETRY
    # -----------------------------------------------------

    def mark_failed(self, job, error):

        attempts = int(job.get("attempts", 1))

        if attempts >= MAX_ATTEMPTS:

            self.update_job(
                job["id"],
                {
                    "status": "failed",
                    "locked_at": None,
                    "last_error": str(error)[:2000],
                    "updated_at": utc_now(),
                },
            )

            logger.error(
                "Job permanently failed: %s",
                job["jewellery_id"],
            )

            return

        delay_index = min(
            attempts - 1,
            len(RETRY_DELAYS) - 1,
        )

        delay = RETRY_DELAYS[delay_index]

        available_at = (
            datetime.now(timezone.utc) + timedelta(seconds=delay)
        ).isoformat()

        self.update_job(
            job["id"],
            {
                "status": "pending",
                "locked_at": None,
                "available_at": available_at,
                "last_error": str(error)[:2000],
                "updated_at": utc_now(),
            },
        )

        logger.warning(
            "Job retry scheduled in %s seconds",
            delay,
        )

    # -----------------------------------------------------
    # RECOVER STALE JOBS
    # -----------------------------------------------------

    def recover_stale_jobs(self):

        cutoff = (
            datetime.now(timezone.utc) - timedelta(minutes=STALE_LOCK_MINUTES)
        ).isoformat()

        response = (
            self.client.table(JOB_TABLE)
            .select("id, attempts")
            .eq("status", "processing")
            .lt("locked_at", cutoff)
            .execute()
        )

        jobs = response.data or []

        for job in jobs:

            attempts = int(job.get("attempts", 0))

            if attempts >= MAX_ATTEMPTS:

                new_status = "failed"
                available_at = None

            else:

                new_status = "pending"
                available_at = utc_now()

            values = {
                "status": new_status,
                "locked_at": None,
                "last_error": "Recovered stale processing job",
                "updated_at": utc_now(),
            }

            if available_at:
                values["available_at"] = available_at

            (
                self.client.table(JOB_TABLE)
                .update(values)
                .eq("id", job["id"])
                .eq("status", "processing")
                .execute()
            )

            logger.warning(
                "Recovered stale job %s",
                job["id"],
            )

    # -----------------------------------------------------
    # PROCESS ONE JOB
    # -----------------------------------------------------

    def process_one_job(self):

        job = self.claim_job()

        if not job:
            return False

        logger.info(
            "Claimed job %s for jewellery %s",
            job["id"],
            job["jewellery_id"],
        )

        try:

            result = self.service.process_job(job)

            if result.get("status") == "skipped":

                self.update_job(
                    job["id"],
                    {
                        "status": "completed",
                        "locked_at": None,
                        "last_error": "Skipped: unsupported collection",
                        "updated_at": utc_now(),
                    },
                )

            else:

                self.mark_completed(job)

        except Exception as error:

            logger.exception(
                "Embedding job failed for %s",
                job["jewellery_id"],
            )

            try:
                self.mark_failed(job, error)
            except Exception:
                logger.exception("Could not update failed job status")

        return True

    # -----------------------------------------------------
    # RUN CONTINUOUSLY
    # -----------------------------------------------------

    def run(self):

        logger.info("Embedding Worker started")

        while not stop_event.is_set():

            try:

                self.recover_stale_jobs()

                processed = self.process_one_job()

                if not processed:
                    stop_event.wait(POLL_INTERVAL)

            except Exception:

                logger.exception("Worker loop error")

                stop_event.wait(POLL_INTERVAL)

        logger.info("Embedding Worker stopped")


def handle_shutdown(signum, frame):

    logger.info("Shutdown signal received")

    stop_event.set()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--once",
        action="store_true",
        help="Process one job and exit",
    )

    args = parser.parse_args()

    signal.signal(
        signal.SIGINT,
        handle_shutdown,
    )

    signal.signal(
        signal.SIGTERM,
        handle_shutdown,
    )

    worker = JewelleryEmbeddingWorker()

    if args.once:

        logger.info("Running worker once")

        worker.recover_stale_jobs()

        processed = worker.process_one_job()

        if not processed:
            logger.info("No pending jobs found")

        return

    worker.run()


if __name__ == "__main__":
    main()
