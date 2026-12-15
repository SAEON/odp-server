import logging
import os
from typing import Optional

from odp.config import config
from odp.const.db import UploadTargetRepo
from odp.queuer.webdav import WebDAVClient

logger = logging.getLogger(__name__)


def get_client(repo: UploadTargetRepo) -> Optional[WebDAVClient]:
    """Return a WebDAV client for a target repository, or None if
    the repository is not configured (its jobs then stay pending)."""
    if repo == UploadTargetRepo.SAEON_REPO:
        return WebDAVClient(
            str(config.NEXTCLOUD.URL),
            config.NEXTCLOUD.USER,
            config.NEXTCLOUD.PASSWORD,
            root=config.NEXTCLOUD.FOLDER,
        )

    if repo == UploadTargetRepo.MIMS_REPO:
        url = os.environ.get('MIMS_NEXTCLOUD_URL')
        user = os.environ.get('MIMS_NEXTCLOUD_USER')
        password = os.environ.get('MIMS_NEXTCLOUD_PASSWORD')
        folder = os.environ.get('MIMS_NEXTCLOUD_FOLDER')
        if not (url and user and password and folder):
            return None
        return WebDAVClient(url, user, password, root=folder)

    return None
