"""CPU-only ONNX adapters. No downloads or model export at service startup."""
import hashlib
import json
from pathlib import Path

BACKENDS = {"onnx_fp32":"fp32", "onnx_int8":"int8"}

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def checked_bundle(root, kind, backend):
    if kind not in ("embedding","reranking") or backend not in BACKENDS:
        raise ValueError("Invalid ONNX model selection")
    root=Path(root)
    spec=json.loads((root/"manifest.json").read_text())
    if spec.get("format")!=1:
        raise ValueError("Unsupported model manifest")
    info=spec["models"][kind]
    graph=f"{kind}-{BACKENDS[backend]}.onnx"
    token_dir=root/kind
    files={p.relative_to(root).as_posix() for p in token_dir.rglob("*") if p.is_file()}
    if not files or files!=set(info["tokenizer_files"]):
        raise ValueError("Tokenizer files do not match manifest")
    selected={graph,*files}
    for name in selected:
        if digest(root/name)!=spec["sha256"][name]:
            raise ValueError("Model bundle checksum mismatch: "+name)
    fingerprint=hashlib.sha256(json.dumps({"kind":kind,"backend":backend,"info":info,
        "hashes":{name:spec["sha256"][name] for name in selected}},sort_keys=True).encode()).hexdigest()
    return info,root/graph,token_dir,fingerprint

class OnnxModel:
    def __init__(self, root, kind, backend):
        import numpy as np
        import onnxruntime as ort
        from transformers import AutoTokenizer
        import os
        self.np=np
        self.kind=kind
        self.info,graph,tokens,self.fingerprint=checked_bundle(root,kind,backend)
        self.tokenizer=AutoTokenizer.from_pretrained(str(tokens),local_files_only=True)
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=int(os.getenv("ONNX_THREADS","2"))
        opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(graph),sess_options=opts,providers=["CPUExecutionProvider"])
        self.names=[x.name for x in self.session.get_inputs()]

    def _run(self, items):
        if self.kind=="embedding":
            enc=self.tokenizer([s.strip() for s in items],padding=True,truncation=True,
                               max_length=self.info["max_length"],return_tensors="np")
        else:
            enc=self.tokenizer([q.strip() for q,_ in items],[d.strip() for _,d in items],
                               padding=True,truncation=True,max_length=self.info["max_length"],return_tensors="np")
        feed={n:self.np.asarray(enc[n] if n in enc else self.np.zeros_like(enc["input_ids"]),dtype=self.np.int64)
              for n in self.names}
        out=self.session.run(["result"],feed)[0]
        if not self.np.isfinite(out).all():
            raise ValueError("Nonfinite inference output")
        if self.kind=="embedding" and out.shape!=(len(items),384):
            raise ValueError("Unexpected embedding shape")
        if self.kind=="reranking":
            out=out.reshape(-1)
            if len(out)!=len(items):
                raise ValueError("Unexpected reranking output shape")
            if self.info["activation"]=="sigmoid":
                out=1/(1+self.np.exp(-self.np.clip(out,-80,80)))
        return out

    def _batches(self,items,batch_size):
        return self.np.concatenate([self._run(items[i:i+batch_size]) for i in range(0,len(items),batch_size)],axis=0)

    def encode(self, sentences, normalize_embeddings=True, batch_size=32):
        if self.kind!="embedding" or not normalize_embeddings:
            raise ValueError("Only normalized embeddings are supported")
        single=isinstance(sentences,str)
        items=[sentences] if single else list(sentences)
        if not items:
            return self.np.empty((0,384),dtype=self.np.float32)
        result=self._batches(items,batch_size)
        return result[0] if single else result

    def predict(self,pairs,batch_size=16,show_progress_bar=False):
        if self.kind!="reranking":
            raise ValueError("Not a reranking model")
        items=list(pairs)
        if not items:
            return self.np.empty((0,),dtype=self.np.float32)
        return self._batches(items,batch_size)
