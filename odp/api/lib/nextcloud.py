import logging

import requests

from odp.config import config

logger = logging.getLogger(__name__)

# Uploads are performed by the queuer (odp.queuer); see odp.queuer.repos for the root folder.
NEXTCLOUD_SUBMISSIONS_FOLDER = "ODP Data Submissions"
NEXTCLOUD_FOLDER = f"/UPLOAD/{NEXTCLOUD_SUBMISSIONS_FOLDER}/"

# (connect, read) seconds; deleting must not hang a request when Nextcloud is down
DELETE_TIMEOUT = (5, 30)


def delete_folder_from_nextcloud(folder_name):
    """Best-effort delete of a submission's remote folder, including its contents.

    Failures (including an unreachable Nextcloud) are logged and ignored.
    """
    folder_url = f"{config.NEXTCLOUD.URL}{NEXTCLOUD_FOLDER}{folder_name}/"
    auth = (config.NEXTCLOUD.USER, config.NEXTCLOUD.PASSWORD)

    try:
        requests.delete(folder_url, auth=auth, verify=True, timeout=DELETE_TIMEOUT)
    except requests.exceptions.RequestException as e:
        logger.error(f"Error deleting folder: {e}")
