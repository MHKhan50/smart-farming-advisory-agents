import json

from farmadvice import data


def test_listing_keeps_only_train_and_test_photos():
    tree = {"tree": [{"type": "blob", "path": "train/Apple leaf/a.jpg", "size": 3},
                     {"type": "blob", "path": "README.md", "size": 9},
                     {"type": "tree", "path": "train", "size": 0},
                     {"type": "blob", "path": "test/Corn rust leaf/b.JPG", "size": 4}]}
    files = data._listing(read=lambda u: json.dumps(tree))
    assert [f["path"] for f in files] == ["train/Apple leaf/a.jpg", "test/Corn rust leaf/b.JPG"]


def test_fetch_downloads_only_missing_and_retries(tmp_path):
    files = [{"path": "train/Apple leaf/a.jpg", "size": 3}, {"path": "test/Apple leaf/b.jpg", "size": 4}]
    have = tmp_path / "PlantDoc-Dataset" / "train" / "Apple leaf" / "a.jpg"
    have.parent.mkdir(parents=True)
    have.write_bytes(b"abc")
    calls = []

    def get(url, dest):
        calls.append(url)
        if len(calls) == 1:
            raise OSError("reset")              # first try drops; the next round fetches it
        dest.write_bytes(b"wxyz")

    p = data.fetch(str(tmp_path), get=get, listing=lambda: files)
    assert (p / "test/Apple leaf/b.jpg").read_bytes() == b"wxyz"
    assert len(calls) == 2 and all("b.jpg" in c and "Apple%20leaf" in c for c in calls)
    assert not list(p.rglob("*.part"))
