"""Dataset upload and preview through the Studio API."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autoxgb.api.server import create_app


@pytest.mark.parametrize(
    ("filename", "kind"),
    [
        ("data.csv", "csv"),
        ("DATA.CSV", "csv"),
        ("data.parquet", "parquet"),
        ("data.PARQUET", "parquet"),
        ("data.pq", "parquet"),
    ],
)
def test_dataset_preview_and_stats_use_first_100_rows(tmp_path, filename, kind):
    frame = pd.DataFrame({"value": range(101)})
    if kind == "parquet":
        pytest.importorskip("pyarrow")
        data = frame.to_parquet(index=False)
    else:
        data = frame.to_csv(index=False).encode()

    with TestClient(create_app(str(tmp_path))) as client:
        upload = client.post("/api/datasets", files={"file": (filename, data)})
        assert upload.status_code == 200
        assert upload.json()["rows"] == 101
        dataset_id = upload.json()["id"]
        detail = client.get(f"/api/datasets/{dataset_id}")
        assert detail.status_code == 200
        result = detail.json()
        analyzed = client.post(f"/api/datasets/{dataset_id}/analyze")
        assert analyzed.status_code == 200

    assert result["preview"] == [{"value": i} for i in range(100)]
    assert result["stats"]["value"]["count"] == 100
    assert result["stats"]["value"]["mean"] == 49.5


def test_dataset_upload_rejects_unsupported_extension(tmp_path):
    with TestClient(create_app(str(tmp_path))) as client:
        response = client.post("/api/datasets", files={"file": ("data.txt", b"value\n1\n")})
        assert response.status_code == 400
        assert response.json()["detail"] == "Only .csv, .parquet and .pq files are supported"
