import logging
from urllib.parse import quote

import requests

from odp.config import config

logger = logging.getLogger(__name__)

# (connect, read) seconds; deleting must not hang a request when Nextcloud is down
DELETE_TIMEOUT = (5, 30)


def delete_folder_from_nextcloud(folder_name):
    """Best-effort delete of a submission's remote folder, including its contents.

    Failures (including an unreachable Nextcloud) are logged and ignored.
    """
    base_url = str(config.NEXTCLOUD.URL).rstrip('/')
    folder_parts = [p for p in config.NEXTCLOUD.FOLDER.replace('\\', '/').split('/') if p]
    encoded_path = '/'.join(quote(p) for p in [*folder_parts, str(folder_name)])
    folder_url = f"{base_url}/{encoded_path}/"
    auth = (config.NEXTCLOUD.USER, config.NEXTCLOUD.PASSWORD)

    try:
        requests.delete(folder_url, auth=auth, verify=True, timeout=DELETE_TIMEOUT)
    except requests.exceptions.RequestException as e:
        logger.error(f"Error deleting folder: {e}")
