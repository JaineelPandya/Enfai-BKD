import os


def backend_proxy_url(env_name: str) -> str | None:
    """Use direct routing unless this backend has an explicit proxy URL."""
    value = os.environ.get(env_name, "").strip()
    return value if value and value.casefold() != "direct" else None
