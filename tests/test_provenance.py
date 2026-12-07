import hashlib
import json

from mid1.provenance import fingerprint_raw_input, write_preprocessing_manifest


def test_raw_fingerprint_hashes_edges_and_length(tmp_path) -> None:
    raw = tmp_path / "raw.csv"
    content = b"header\nrow1\nrow2\n"
    raw.write_bytes(content)
    fingerprint = fingerprint_raw_input(raw, row_count=2, round_id="r1")
    expected = hashlib.sha256(content + content + str(len(content)).encode("ascii")).hexdigest()
    assert fingerprint["edge_sha256"] == expected
    assert fingerprint["size_bytes"] == len(content)
    assert fingerprint["row_count"] == 2


def test_manifest_records_config_commit_and_inputs(tmp_path) -> None:
    raw = tmp_path / "raw.csv"
    raw.write_bytes(b"x\n1\n")
    destination = tmp_path / "manifest.json"
    write_preprocessing_manifest(
        [{"round_id": "r1", "path": raw, "row_count": 1}],
        config={"seed": 42},
        destination=destination,
    )
    manifest = json.loads(destination.read_text())
    assert manifest["config"] == {"seed": 42}
    assert manifest["raw_inputs"][0]["absolute_path"] == str(raw.resolve())
    assert manifest["raw_inputs"][0]["row_count"] == 1
