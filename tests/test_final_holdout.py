"""Mechanical final-evaluation guards; no real holdout or GPU access."""
import json
import pytest
from experiments.final_holdout import create, digest, verify_hashes, verify_frames, validate_trace


def test_create_only_and_hash_rejection(tmp_path):
    path=tmp_path/'record.json'
    create(path,{'frozen':True})
    with pytest.raises(FileExistsError):create(path,{'frozen':False})
    hashes={str(path):digest(path)}
    verify_hashes(hashes)
    path.write_text('{}')
    with pytest.raises(ValueError,match='hash mismatch'):verify_hashes(hashes)


def test_duplicate_missing_and_reordered_inputs():
    frames=[dict(image_id=i,group=str(i//2)) for i in range(4)]
    verify_frames(frames,4,2)
    rows=[dict(image_id=i,service_ms=2.) for i in range(4)]
    validate_trace(rows,frames)
    for invalid in [rows[:-1],list(reversed(rows)),rows+[rows[0]]]:
        with pytest.raises(ValueError):validate_trace(invalid,frames)
    with pytest.raises(ValueError):verify_frames(frames[:3]+frames[:1],4,2)
    with pytest.raises(ValueError):verify_frames(frames,4,3)
    rows[0]['service_ms']=float('nan')
    with pytest.raises(ValueError):validate_trace(rows,frames)
