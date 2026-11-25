import logging
import xml.etree.ElementTree as ET
from typing import BinaryIO, Optional
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

# status codes that mean "the server is down/unavailable" rather than "this request is wrong"
_OUTAGE_STATUSES = (502, 503, 504)

_PROPFIND_SIZE_BODY = (
    '<?xml version="1.0"?>'
    '<d:propfind xmlns:d="DAV:"><d:prop><d:getcontentlength/></d:prop></d:propfind>'
)


class WebDAVError(Exception):
    """The remote rejected a request; retrying may or may not help."""


class ConnectivityError(WebDAVError):
    """The remote is unreachable or unavailable. Not the file's fault."""


def split_path(path: str) -> list[str]:
    return [p for p in path.replace('\\', '/').split('/') if p]


class WebDAVClient:
    """Minimal WebDAV client for a Nextcloud-style endpoint."""

    def __init__(
            self,
            base_url: str,
            user: str,
            password: str,
            root: str = 'UPLOAD',
            session: Optional[requests.Session] = None,
            connect_timeout: float = 10,
            read_timeout: float = 600,
    ):
        self.base_url = base_url.rstrip('/')
        self.root = split_path(root)
        self.auth = (user, password)
        self.session = session or requests.Session()
        self.timeout = (connect_timeout, read_timeout)

    def url(self, path: str = '') -> str:
        """URL for a path beneath the repository's root folder."""
        parts = self.root + split_path(path)
        return '/'.join([self.base_url] + [quote(p) for p in parts])

    def _request(self, method: str, url: str, **kwargs) -> requests.Response:
        kwargs.setdefault('timeout', self.timeout)
        try:
            r = self.session.request(method, url, auth=self.auth, **kwargs)
        except (requests.ConnectionError, requests.Timeout) as e:
            raise ConnectivityError(f'{method} {url}: {e}') from e
        if r.status_code in _OUTAGE_STATUSES:
            raise ConnectivityError(f'{method} {url}: HTTP {r.status_code}')
        return r

    def healthy(self) -> bool:
        """Lightweight reachability/auth check of the WebDAV endpoint."""
        try:
            r = self._request('PROPFIND', self.base_url + '/', headers={'Depth': '0'}, timeout=(5, 15))
        except ConnectivityError as e:
            logger.warning(f'Health check failed: {e}')
            return False
        if r.status_code not in (200, 207):
            logger.warning(f'Health check failed: HTTP {r.status_code}')
            return False
        return True

    def ensure_folder(self, path: str) -> None:
        """Create a folder and any missing parents, one level at a time."""
        parts = split_path(path)
        for i in range(1, len(parts) + 1):
            url = self.url('/'.join(parts[:i]))
            r = self._request('MKCOL', url)
            if r.status_code not in (201, 405):  # 405: already exists
                raise WebDAVError(f'MKCOL {url}: HTTP {r.status_code}')

    def delete(self, path: str) -> None:
        url = self.url(path)
        r = self._request('DELETE', url)
        if r.status_code not in (200, 204, 404):
            raise WebDAVError(f'DELETE {url}: HTTP {r.status_code}')

    def upload(self, path: str, fileobj: BinaryIO, sha256: Optional[str] = None) -> None:
        url = self.url(path)
        headers = {'OC-Checksum': f'SHA256:{sha256}'} if sha256 else {}
        r = self._request('PUT', url, data=fileobj, headers=headers)
        if r.status_code not in (201, 204):
            raise WebDAVError(f'PUT {url}: HTTP {r.status_code}')

    def size(self, path: str) -> Optional[int]:
        """Size in bytes of a remote file, or None if it does not exist."""
        url = self.url(path)
        r = self._request('PROPFIND', url, headers={'Depth': '0', 'Content-Type': 'application/xml'},
                          data=_PROPFIND_SIZE_BODY)
        if r.status_code == 404:
            return None
        if r.status_code != 207:
            raise WebDAVError(f'PROPFIND {url}: HTTP {r.status_code}')
        try:
            node = ET.fromstring(r.content).find('.//{DAV:}getcontentlength')
            return int(node.text)
        except (ET.ParseError, AttributeError, TypeError, ValueError) as e:
            raise WebDAVError(f'PROPFIND {url}: no content length in response') from e
