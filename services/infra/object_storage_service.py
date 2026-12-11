import os

from minio import Minio

from config.settings import settings


class ObjectStorageService:
    """MinIO wrapper for archiving downloaded circular PDFs. Currently
    unused by the ingestion pipelines (CircularRepository stores OBJECT_PATH
    but nothing calls upload_file() yet) — kept available for a future
    "archive raw PDFs off local disk" feature."""

    def __init__(self):
        self.client = Minio(
            os.environ.get("MINIO_ENDPOINT", "localhost:9000"),
            access_key=os.environ.get("MINIO_ACCESS_KEY", "minioadmin"),
            secret_key=os.environ.get("MINIO_SECRET_KEY", "minioadmin"),
            secure=os.environ.get("MINIO_SECURE", "false").lower() in ("1", "true", "yes"),
        )
        self.bucket_name = os.environ.get("MINIO_BUCKET", "circulars")
        self.create_bucket()

    def create_bucket(self):
        if not self.client.bucket_exists(self.bucket_name):
            self.client.make_bucket(self.bucket_name)
            print(f"Bucket Created : {self.bucket_name}")

    def upload_file(self, file_path):
        file_name = os.path.basename(file_path)
        object_path = f"documents/{file_name}"
        self.client.fput_object(self.bucket_name, object_path, file_path)
        print(f"Uploaded : {object_path}")
        return object_path
