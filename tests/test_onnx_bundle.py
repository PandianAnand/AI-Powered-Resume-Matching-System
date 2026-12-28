import json
import pytest
from production.onnx_backend import checked_bundle, digest

def test_bundle_identity_and_integrity(tmp_path):
    tokens=tmp_path/"embedding"
    tokens.mkdir()
    (tokens/"tokenizer.json").write_text("tokenizer")
    for mode in ("fp32","int8"):
        (tmp_path/f"embedding-{mode}.onnx").write_text(mode)
    files=["embedding/tokenizer.json","embedding-fp32.onnx","embedding-int8.onnx"]
    manifest={"format":1,"models":{"embedding":{"tokenizer_files":[files[0]],"max_length":256}},
              "sha256":{name:digest(tmp_path/name) for name in files}}
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    a=checked_bundle(tmp_path,"embedding","onnx_fp32")[-1]
    b=checked_bundle(tmp_path,"embedding","onnx_int8")[-1]
    assert a!=b
    assert a==checked_bundle(tmp_path,"embedding","onnx_fp32")[-1]
    (tmp_path/"embedding-int8.onnx").write_text("corrupt")
    with pytest.raises(ValueError,match="checksum"):
        checked_bundle(tmp_path,"embedding","onnx_int8")
    assert a==checked_bundle(tmp_path,"embedding","onnx_fp32")[-1]
