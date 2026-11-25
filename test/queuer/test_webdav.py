import pytest
import requests

from odp.queuer.webdav import ConnectivityError, WebDAVClient, WebDAVError


class Resp:
    def __init__(self, status_code, content=b''):
        self.status_code = status_code
        self.content = content


class FakeSession:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(*responses):
    session = FakeSession(*responses)
    return WebDAVClient('https://nc.example/remote.php/dav/files/odp/', 'u', 'p', session=session), session


def test_url_quotes_and_prefixes_root():
    c, _ = client()
    assert c.url('ODP Data Submissions/12/a b.zip') == \
           'https://nc.example/remote.php/dav/files/odp/UPLOAD/ODP%20Data%20Submissions/12/a%20b.zip'


def test_ensure_folder_creates_each_level_and_tolerates_existing():
    c, s = client(Resp(405), Resp(201))
    c.ensure_folder('/ODP Data Submissions/12/')
    assert [m for m, _ in s.calls] == ['MKCOL'] * 2
    assert s.calls[-1][1].endswith('/UPLOAD/ODP%20Data%20Submissions/12')


def test_ensure_folder_raises_on_other_errors():
    c, _ = client(Resp(403))
    with pytest.raises(WebDAVError):
        c.ensure_folder('x')


@pytest.mark.parametrize('status', [502, 503, 504])
def test_outage_statuses_are_connectivity_errors(status):
    c, _ = client(Resp(status))
    with pytest.raises(ConnectivityError):
        c.ensure_folder('x')


def test_network_errors_are_connectivity_errors():
    c, _ = client(requests.ConnectionError('refused'))
    with pytest.raises(ConnectivityError):
        c.delete('x')


def test_healthy():
    assert client(Resp(207))[0].healthy() is True
    assert client(Resp(401))[0].healthy() is False
    assert client(Resp(503))[0].healthy() is False
    assert client(requests.Timeout('slow'))[0].healthy() is False


def test_delete_treats_missing_as_success():
    c, _ = client(Resp(404))
    c.delete('x')


def test_size():
    xml = b'<d:multistatus xmlns:d="DAV:"><d:response><d:propstat><d:prop><d:getcontentlength>42</d:getcontentlength></d:prop></d:propstat></d:response></d:multistatus>'
    assert client(Resp(207, xml))[0].size('f') == 42
    assert client(Resp(404))[0].size('f') is None
    with pytest.raises(WebDAVError):
        client(Resp(207, b'<nothing/>'))[0].size('f')


def test_upload_status_handling():
    c, _ = client(Resp(201), Resp(204), Resp(403))
    c.upload('f', b'x')
    c.upload('f', b'x', sha256='abc')
    with pytest.raises(WebDAVError):
        c.upload('f', b'x')
