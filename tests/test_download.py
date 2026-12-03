"""Zenodo API parsing (no network: requests.get is mocked)."""
from retprog.steps import s01_download


class FakeResp:
    def __init__(self, js):
        self._js = js

    def raise_for_status(self):
        pass

    def json(self):
        return self._js


def test_list_files_parses_zenodo_json(monkeypatch):
    js = {"files": [{"key": "OLIVES_Dataset_Labels.zip", "size": 6300000, "checksum": "md5:abc",
                     "links": {"self": "https://zenodo.org/api/records/7105232/files/OLIVES_Dataset_Labels.zip"}}]}
    monkeypatch.setattr(s01_download.requests, "get", lambda *a, **k: FakeResp(js))
    f = s01_download.list_files("7105232")[0]
    assert f["key"] == "OLIVES_Dataset_Labels.zip" and f["md5"] == "abc" and f["size"] == 6300000
    assert f["url"].endswith("/content")


def test_list_files_without_links(monkeypatch):
    js = {"files": {"entries": [{"key": "OLIVES.zip", "size": 1}]}}
    monkeypatch.setattr(s01_download.requests, "get", lambda *a, **k: FakeResp(js))
    f = s01_download.list_files("7105232")[0]
    assert "records/7105232/files/OLIVES.zip" in f["url"]
