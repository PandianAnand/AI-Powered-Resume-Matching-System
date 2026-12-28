"""Isolated CPU experiment; no Azure traffic, no changes to the live model backend."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time

from production.data import generate, QUERIES, relevance
from production.step4 import EXTRA
from production.benchmark import metrics
from production.retrieval import MODEL, RERANK_MODEL, BM25, fuse
from experiments.batching import DynamicBatcher

def pct(values, p=.95):
    ordered = sorted(values)
    return ordered[max(0,math.ceil(len(ordered)*p)-1)]

def top(scores, k):
    return sorted(range(len(scores)),key=lambda i:(-float(scores[i]),i))[:k]

def measure(fn, inputs, batch_size, repeats=3):
    # Includes tokenization and CPU inference, excludes export, startup and network.
    fn(inputs[:batch_size])
    times=[]
    for _ in range(repeats):
        for i in range(0,len(inputs),batch_size):
            t=time.perf_counter()
            fn(inputs[i:i+batch_size])
            times.append(time.perf_counter()-t)
    return {"batch_size":batch_size,"items":len(inputs)*repeats,
            "p50_batch_ms":statistics.median(times)*1000,"p95_batch_ms":pct(times)*1000,
            "items_per_second":len(inputs)*repeats/sum(times)}

def batch_trial(fn, inputs, workers, size, wait):
    def submit(item):
        start=time.perf_counter()
        try:
            value=batcher.submit(item).result(timeout=30)
            if not all(math.isfinite(float(x)) for x in value):
                raise ValueError("nonfinite")
            return time.perf_counter()-start,None
        except Exception as exc:
            return time.perf_counter()-start,type(exc).__name__
    with DynamicBatcher(fn,max_batch=size,wait_ms=wait,capacity=128) as batcher:
        start=time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows=list(pool.map(submit,inputs))
        elapsed=time.perf_counter()-start
    good=[s for s,e in rows if not e]
    return {"workers":workers,"max_batch":size,"wait_ms":wait,"success":len(good),
            "total":len(rows),"p95_ms":pct(good)*1000 if good else None,
            "items_per_second":len(good)/elapsed,
            "mean_batch":statistics.mean(batcher.sizes) if batcher.sizes else 0,
            "errors":{e:sum(x==e for _,x in rows) for e in sorted({e for _,e in rows if e})}}

def run(out):
    import numpy as np
    import torch
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from sentence_transformers import SentenceTransformer, CrossEncoder
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    st=SentenceTransformer(MODEL,device="cpu",model_kwargs={"attn_implementation":"eager"})
    ce=CrossEncoder(RERANK_MODEL,device="cpu",max_length=512)
    st.eval()
    ce.model.eval()

    class Embedding(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model=model
        def forward(self,input_ids,attention_mask,token_type_ids):
            features={"input_ids":input_ids,"attention_mask":attention_mask,"token_type_ids":token_type_ids}
            result=self.model(features)["sentence_embedding"]
            return torch.nn.functional.normalize(result,p=2,dim=1)

    class Pair(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model=model
        def forward(self,input_ids,attention_mask,token_type_ids):
            return self.model(input_ids=input_ids,attention_mask=attention_mask,
                              token_type_ids=token_type_ids,return_dict=False)[0].reshape(-1)

    def tokenize(inputs,pair=False):
        if pair:
            return ce.tokenizer([q for q,_ in inputs],[d for _,d in inputs],
                                padding=True,truncation=True,max_length=512,return_tensors="pt")
        return st.tokenize(inputs)

    names=["input_ids","attention_mask","token_type_ids"]
    def make_backends(kind,module,sample,pair=False):
        module.eval()
        def inputs_for(items):
            tokens=tokenize(items,pair)
            return tuple(tokens[n] if n in tokens else torch.zeros_like(tokens["input_ids"]) for n in names)
        def baseline(items):
            with torch.inference_mode():
                return module(*inputs_for(items)).detach().cpu().numpy()
        fp=out/f"{kind}-fp32.onnx"
        q8=out/f"{kind}-int8.onnx"
        with torch.no_grad():
            torch.onnx.export(module,inputs_for(sample),str(fp),input_names=names,output_names=["result"],
                              dynamic_axes={**{n:{0:"batch",1:"sequence"} for n in names},
                                            "result":{0:"batch"}},opset_version=17,dynamo=False)
        onnx.checker.check_model(str(fp))
        quantize_dynamic(str(fp),str(q8),weight_type=QuantType.QInt8,per_channel=True,
                         op_types_to_quantize=["MatMul","Gemm"],extra_options={"MatMulConstBOnly":True})
        onnx.checker.check_model(str(q8))
        def session(path):
            opts=ort.SessionOptions()
            opts.intra_op_num_threads=2
            opts.inter_op_num_threads=1
            sess=ort.InferenceSession(str(path),sess_options=opts,providers=["CPUExecutionProvider"])
            active=[x.name for x in sess.get_inputs()]
            def infer(items):
                tokens=inputs_for(items)
                feed={n:v.numpy() for n,v in zip(names,tokens) if n in active}
                return sess.run(["result"],feed)[0]
            return infer
        return {"pytorch":baseline,"onnx_fp32":session(fp),"onnx_int8":session(q8)},{
            "onnx_fp32_bytes":fp.stat().st_size,"onnx_int8_bytes":q8.stat().st_size}

    records=generate()
    texts=[r["text"] for r in records]
    queries=QUERIES+EXTRA
    qtexts=[q for q,_,_ in queries]
    pairs=[(qtexts[i%len(qtexts)],texts[(i*37)%len(texts)]) for i in range(128)]
    # All methods process the same inputs and use a fixed two-thread CPU setting.
    embed,esz=make_backends("embedding",Embedding(st),texts[:2])
    rerank,rsz=make_backends("reranking",Pair(ce.model),pairs[:2],True)
    def encode(fn,items,batch=32):
        output=np.concatenate([fn(items[i:i+batch]) for i in range(0,len(items),batch)],axis=0)
        if not np.isfinite(output).all():
            raise ValueError("Non-finite output")
        return output

    # Confirm the export wrapper represents the existing model, not another architecture.
    np.testing.assert_allclose(embed["pytorch"](qtexts[:4]),
                               st.encode(qtexts[:4],normalize_embeddings=True),atol=2e-5,rtol=2e-4)
    # CrossEncoder applies a sigmoid by default for single-label logits; monotone ranking.
    logits=rerank["pytorch"](pairs[:4])
    original=np.asarray(ce.predict(pairs[:4],show_progress_bar=False)).reshape(-1)
    # Depending on the checkpoint activation, predict returns logits or sigmoid(logits).
    if not (np.allclose(logits,original,atol=1e-4) or
            np.allclose(1/(1+np.exp(-logits)),original,atol=1e-4)):
        raise ValueError("Cross-encoder wrapper parity failed")

    result={"commit":os.getenv("GITHUB_SHA","local"),"run_id":os.getenv("GITHUB_RUN_ID","local"),
            "platform":platform.platform(),"logical_cpus":os.cpu_count(),"threads":2,
            "torch":torch.__version__,"onnxruntime":ort.__version__,"sizes":{"embedding":esz,"reranking":rsz},
            "inference":{},"quality":{}}
    bm=BM25(texts)
    reference_embeddings=encode(embed["pytorch"],texts)
    reference_queries=encode(embed["pytorch"],qtexts)
    reference_logits=encode(rerank["pytorch"],pairs)
    for mode in embed:
        v=encode(embed[mode],texts)
        qv=encode(embed[mode],qtexts)
        pv=encode(rerank[mode],pairs)
        quality={"mean_document_cosine":float(np.mean(np.sum(v*reference_embeddings,axis=1))),
                 "min_query_cosine":float(np.min(np.sum(qv*reference_queries,axis=1))),
                 "mean_pair_logit_abs_error":float(np.mean(np.abs(pv-reference_logits)))}
        if mode=="onnx_fp32":
            np.testing.assert_allclose(qv,reference_queries,atol=2e-5,rtol=2e-4)
            np.testing.assert_allclose(pv,reference_logits,atol=2e-4,rtol=2e-4)
        for split,offset,subset in (("development",0,QUERIES),("additional",len(QUERIES),EXTRA)):
            rows=[]
            for j,(query,role,skills) in enumerate(subset):
                i=offset+j
                dense_scores=v@qv[i]
                dense=[(idx,float(dense_scores[idx])) for idx in top(dense_scores,50)]
                hybrid=fuse(bm.search(query,50),dense)[:50]
                ids=[idx for idx,_ in hybrid]
                scores=encode(rerank[mode],[(query,texts[idx]) for idx in ids],16)
                ordered=sorted(zip(ids,scores),key=lambda p:(-float(p[1]),p[0]))
                judgments={rec["id"]:relevance(rec,role,skills) for rec in records}
                rows.append({"semantic":metrics([idx for idx,_ in dense],judgments),
                             "reranked":metrics([idx for idx,_ in ordered],judgments)})
            quality[split]={m:{k:statistics.mean(row[m][k] for row in rows) for k in ("precision","recall","ndcg")}
                            for m in ("semantic","reranked")}
        result["quality"][mode]=quality
        result["inference"][mode]={
            "embedding":[measure(embed[mode],qtexts*4,b) for b in (1,8,16)],
            "reranking":[measure(rerank[mode],pairs,b) for b in (1,8,16)]}
        # Save intermediate measured results; no fabricated values if a later experiment fails.
        (out/"partial.json").write_text(json.dumps(result,indent=2))
    result["dynamic_batching"]=[batch_trial(embed["onnx_int8"],qtexts*4,w,b,wait)
                                for w in (1,8,32) for b,wait in ((1,0),(8,5))]
    return result

def render(data):
    lines=["## TalentSearch inference optimization lab","",
           f"Commit: `{data['commit']}` | Run: {data['run_id']} | CPU threads: {data['threads']} | logical CPUs: {data['logical_cpus']}",
           "Measured locally on a CPU runner; not Azure latency. No deployment changes.","",
           "### Model file sizes (ONNX graph files)","",
           "| Model | FP32 MiB | INT8 MiB | Reduction |","|---|---:|---:|---:|"]
    for m,v in data["sizes"].items():
        a,b=v["onnx_fp32_bytes"],v["onnx_int8_bytes"]
        lines.append(f"| {m} | {a/2**20:.2f} | {b/2**20:.2f} | {1-b/a:.1%} |")
    lines+=["","### Retrieval quality (additional 12 synthetic queries)","",
            "| Backend | Semantic P@10 | Semantic nDCG | Reranked P@10 | Reranked nDCG | Min query cosine vs PyTorch |",
            "|---|---:|---:|---:|---:|---:|"]
    for name,q in data["quality"].items():
        a,b=q["additional"]["semantic"],q["additional"]["reranked"]
        lines.append(f"| {name} | {a['precision']:.3f} | {a['ndcg']:.3f} | {b['precision']:.3f} | {b['ndcg']:.3f} | {q['min_query_cosine']:.5f} |")
    lines+=["","### Inference measurements (tokenization included)","",
            "| Backend | Stage | Batch | P95 batch ms | Items/sec |","|---|---|---:|---:|---:|"]
    for name,stages in data["inference"].items():
        for stage,rows in stages.items():
            for row in rows:
                lines.append(f"| {name} | {stage} | {row['batch_size']} | {row['p95_batch_ms']:.2f} | {row['items_per_second']:.2f} |")
    lines+=["","### Dynamic batching prototype (INT8 embeddings)","",
            "| Workers | Max batch | Wait ms | Success | Mean batch | P95 request ms | Items/sec |",
            "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in data["dynamic_batching"]:
        p=row["p95_ms"]
        lines.append(f"| {row['workers']} | {row['max_batch']} | {row['wait_ms']} | {row['success']}/{row['total']} | {row['mean_batch']:.2f} | {p if p is None else round(p,2)} | {row['items_per_second']:.2f} |")
    lines+=["","Limitations: synthetic rule-based judgments; exact NumPy cosine search (not Milvus) for controlled backend comparison; near-identical and duplicate profiles can change tie order; graph file sizes exclude runtime/tokenizer; INT8 is dynamic weight quantization of supported matrix operations, not fully integer execution; fixed two-thread setting; finite repeated workload, no network, no cache, no public load test. Batch prototype is not integrated into the API. FP32 numerical parity is checked before reporting; no quality or speedup target is assumed."]
    return "\n".join(lines)+"\n"

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("inference-results"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    result=run(args.out)
    (args.out/"results.json").write_text(json.dumps(result,indent=2))
    (args.out/"report.md").write_text(render(result))
    print(render(result))
