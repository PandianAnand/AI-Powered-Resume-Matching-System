"""Build-time export of the two existing models; outputs a verified local bundle."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from production.onnx_backend import digest
from production.retrieval import MODEL, RERANK_MODEL

def export(out):
    import numpy as np
    import torch
    import onnx
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from sentence_transformers import SentenceTransformer, CrossEncoder
    from production.onnx_backend import OnnxModel

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if out.exists():
        raise FileExistsError("Export destination must not already exist")
    out.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=".onnx-",dir=out.parent))
    try:
        st=SentenceTransformer(MODEL,device="cpu",model_kwargs={"attn_implementation":"eager"})
        ce=CrossEncoder(RERANK_MODEL,device="cpu",max_length=512)
        st.eval()
        ce.model.eval()

        class Embedding(torch.nn.Module):
            def __init__(self,model):
                super().__init__()
                self.model=model
            def forward(self,input_ids,attention_mask,token_type_ids):
                v=self.model({"input_ids":input_ids,"attention_mask":attention_mask,
                              "token_type_ids":token_type_ids})["sentence_embedding"]
                return torch.nn.functional.normalize(v,p=2,dim=1)

        class Pair(torch.nn.Module):
            def __init__(self,model):
                super().__init__()
                self.model=model
            def forward(self,input_ids,attention_mask,token_type_ids):
                return self.model(input_ids=input_ids,attention_mask=attention_mask,
                                  token_type_ids=token_type_ids,return_dict=False)[0].reshape(-1)

        texts=["Python developer", "  Machine learning with statistical models  ","CAD engineer"]
        pairs=[(texts[0],texts[1]),(texts[0],texts[0]),(texts[1],texts[2])]
        names=["input_ids","attention_mask","token_type_ids"]
        manifest={"format":1,"models":{},"sha256":{}}
        def export_one(kind,module,tokenizer,tokens,model_id,max_length,activation):
            module.eval()
            tokenizer.save_pretrained(staging/kind)
            sample=tuple(tokens[n] if n in tokens else torch.zeros_like(tokens["input_ids"]) for n in names)
            fp=staging/f"{kind}-fp32.onnx"
            q8=staging/f"{kind}-int8.onnx"
            with torch.no_grad():
                torch.onnx.export(module,sample,str(fp),input_names=names,output_names=["result"],
                    dynamic_axes={**{n:{0:"batch",1:"sequence"} for n in names},"result":{0:"batch"}},
                    opset_version=17,dynamo=False)
            onnx.checker.check_model(str(fp))
            quantize_dynamic(str(fp),str(q8),weight_type=QuantType.QInt8,per_channel=True,
                             op_types_to_quantize=["MatMul","Gemm"],extra_options={"MatMulConstBOnly":True})
            onnx.checker.check_model(str(q8))
            token_files=sorted(p.relative_to(staging).as_posix() for p in (staging/kind).rglob("*") if p.is_file())
            manifest["models"][kind]={"model":model_id,"max_length":int(max_length),
                                      "activation":activation,"tokenizer_files":token_files}
            for name in [fp.name,q8.name,*token_files]:
                manifest["sha256"][name]=digest(staging/name)

        token_pairs=ce.tokenizer([q.strip() for q,_ in pairs],[d.strip() for _,d in pairs],
                                 padding=True,truncation=True,max_length=512,return_tensors="pt")
        activation="sigmoid" if isinstance(ce.default_activation_function,torch.nn.Sigmoid) else "identity"
        export_one("embedding",Embedding(st),st.tokenizer,st.tokenize(texts),MODEL,st.max_seq_length,"normalized")
        export_one("reranking",Pair(ce.model),ce.tokenizer,token_pairs,RERANK_MODEL,512,activation)
        (staging/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True))
        e=OnnxModel(staging,"embedding","onnx_fp32")
        c=OnnxModel(staging,"reranking","onnx_fp32")
        np.testing.assert_allclose(e.encode(texts),st.encode(texts,normalize_embeddings=True),atol=2e-5,rtol=2e-4)
        np.testing.assert_allclose(c.predict(pairs),ce.predict(pairs,show_progress_bar=False),atol=2e-4,rtol=2e-4)
        # Verify that quantized graphs can execute with the saved tokenizers.
        assert OnnxModel(staging,"embedding","onnx_int8").encode(texts).shape==(3,384)
        assert OnnxModel(staging,"reranking","onnx_int8").predict(pairs).shape==(3,)
        staging.rename(out)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    export(p.parse_args().out)
