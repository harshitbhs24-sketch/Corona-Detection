
import os
import io
from google.cloud import storage
from requests.adapters import HTTPAdapter

def get_storage_client(project_id):
    """Initializes GCP Storage Client with connection pooling."""
    client = storage.Client(project=project_id)
    adapter = HTTPAdapter(pool_connections=50, pool_maxsize=50)
    client._http.mount("https://", adapter)
    client._http.mount("http://", adapter)
    return client

def get_bucket(client, bucket_name, user_project=None):
    """Gets a bucket object."""
    return client.bucket(bucket_name, user_project=user_project)

def list_blobs(client, bucket_name, prefix, limit=None):
    """Returns an iterator for blobs."""
    return client.list_blobs(bucket_name, prefix=prefix, max_results=limit)

def download_blob_fast(bucket, blob_name):
    """
    Downloads a blob as bytes using a specific bucket object.
    Returns (blob_name, bytes) or (None, None) on failure.
    """
    try:
        # Filter extensions
        if not blob_name.lower().endswith(('.png', '.jpg', '.jpeg')): 
            return None, None
            
        b = bucket.blob(blob_name)
        img_bytes = b.download_as_bytes()
        return blob_name, img_bytes
    except Exception:
        return None, None
