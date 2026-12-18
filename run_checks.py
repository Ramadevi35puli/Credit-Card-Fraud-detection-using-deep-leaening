"""Actual CPU checkpoint-reference and Flask API tests. ChatGPT-assisted.
Run from the project root: python -m tests.run_checks [--dataset PATH]
"""
import argparse
from pathlib import Path
import io
import json
import platform
import time
import hashlib
import numpy as np
import pandas as pd
import torch
from app import app, detector, ROOT, examples
from tests import reference

def reference_scores(rows):
    ck = torch.load(ROOT/"model/best_model.pth", map_location="cpu", weights_only=True)
    model = reference.MLP(len(ck["features"]), ck["model_config"]["hidden"], ck["model_config"]["dropout"]).cpu()
    model.load_state_dict(ck["model_state_dict"])
    x = torch.tensor(reference.transform(pd.DataFrame(rows), ck["preprocessor"]))
    return reference.predict_proba(model, x)

def parity(client, rows, names):
    ref = reference_scores(rows)
    result=[]
    for name,row,expected in zip(names, rows, ref):
        resp = client.post("/api/predict", json=row)
        assert resp.status_code == 200, resp.get_json()
        data=resp.get_json()
        delta=abs(float(expected)-data["score"])
        assert delta<1e-5, (name,delta)
        assert round(float(expected),3)==round(data["score"],3)
        assert data["prediction"]==int(float(expected)>=detector.threshold)
        assert data["confidence"]== (data["score"] if data["prediction"] else 1-data["score"])
        result.append({"input":name,"notebook_reference_score":float(expected),"flask_score":data["score"],
                       "absolute_difference":delta,"predicted_class":data["prediction"],"label":data["label"]})
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, help="Optional original CSV for additional validation-only parity.")
    args=parser.parse_args()
    client=app.test_client()
    rows=[e["transaction"] for e in examples]
    names=[e["name"] for e in examples]
    checks=[]
    def check(name,condition):
        assert condition, name
        checks.append({"test":name,"status":"PASS"})
    check("Home page loads",client.get("/").status_code==200)
    check("Health endpoint reports CPU readiness",client.get("/api/health").get_json()["device"]=="cpu")
    refs=parity(client,rows,names)
    check("Three synthetic inputs match notebook reference to 3 decimals",len(refs)==3)
    if args.dataset:
        df=pd.read_csv(args.dataset).drop_duplicates().sort_values("Time",kind="stable").reset_index(drop=True)
        train_cut, val_cut=int(len(df)*.70),int(len(df)*.85)
        val=df.iloc[train_cut:val_cut]
        # No held-out test scores. Pick 2 genuine and 1 fraud from the validation portion.
        selected=pd.concat([val[val.Class==0].iloc[[0,1]], val[val.Class==1].iloc[[0]]])
        dataset_rows=selected.drop(columns="Class").to_dict("records")
        valrefs=parity(client,dataset_rows,["Validation row "+str(i) for i in selected.index])
        check("Three original validation-only rows match notebook reference",len(valrefs)==3)
        # Confirm supplied preprocessing is derived from chronological training only.
        train=df.iloc[:train_cut]
        engineered=reference.engineer(train)
        check("Saved training means match original CSV",np.allclose(engineered.mean().to_numpy(), detector.prep["mean"], atol=1e-9))
        check("Saved training standard deviations match original CSV",np.allclose(engineered.std(ddof=0).to_numpy(), detector.prep["std"], atol=1e-9))
    else:
        valrefs=[]
    for name,payload in [("Empty transaction",{}),("Missing component",{k:v for k,v in rows[0].items() if k!="V28"}),
                         ("Non-numeric component",{**rows[0],"V1":"bad"}),("Non-finite component",{**rows[0],"V1":"NaN"}),
                         ("Negative amount",{**rows[0],"Amount":-1}),("Negative time",{**rows[0],"Time":-100})]:
        resp=client.post("/api/predict",json=payload)
        check(name+" returns HTTP 400 and message",resp.status_code==400 and bool(resp.get_json().get("error")))
    def upload(content,filename):
        return client.post("/api/batch",data={"file":(io.BytesIO(content),filename)},content_type="multipart/form-data")
    raw=(ROOT/"examples/sample_transactions.csv").read_bytes()
    batch=upload(raw,"examples.csv")
    result=batch.get_json()
    check("Valid CSV batch: 3 results",batch.status_code==200 and result["total"]==3)
    check("Batch agrees with single predictions",all(abs(r["score"]-p["flask_score"])<1e-5 and r["prediction"]==p["predicted_class"] for r,p in zip(result["results"],refs)))
    for name,content,filename in [("Wrong extension",raw,"wrong.txt"),("Wrong headers",b"Amount,Time\n1,2","missing.csv"),
                                 ("Empty file",b"","empty.csv"),("Header-only",raw.splitlines()[0]+b"\n","headers.csv"),
                                 ("Invalid UTF-8",b"\xff","bad.csv"),("Invalid row",raw.splitlines()[0]+b"\n1,2","short.csv")]:
        response=upload(content,filename)
        check(name+" returns HTTP 400 and message",response.status_code==400 and bool(response.get_json().get("error")))
    for _ in range(10): detector.predict([rows[0]])
    inference=[]
    for _ in range(100):
        _,ms=detector.predict([rows[0]])
        inference.append(ms)
    evidence={"environment":{"python":platform.python_version(),"torch":torch.__version__,"device":"CPU",
                             "platform":platform.platform(),"numpy":np.__version__,"pandas":pd.__version__},
              "checkpoint_sha256":hashlib.sha256((ROOT/"model/best_model.pth").read_bytes()).hexdigest(),
              "threshold":detector.threshold,"synthetic_examples_note":"Constructed off-dataset transactions, not verified real fraud or accuracy observations.",
              "synthetic_unseen_and_parity":refs,"validation_only_parity":valrefs,"test_checks":checks,
              "cpu_timing":{"method":"100 warm single predictions, includes validation, preprocessing and forward pass; excludes HTTP and rendering",
                            "median_ms":float(np.median(inference)),"mean_ms":float(np.mean(inference)),
                            "p95_ms":float(np.percentile(inference,95))}}
    (ROOT/"evidence/test_results.json").write_text(json.dumps(evidence,indent=2)+"\n")
    lines=["# Milestone 3: executed software tests","",
           "The original checkpoint is loaded on CPU; the reference implementation is copied from the supplied notebook.",
           f"Environment: Python {platform.python_version()}, PyTorch {torch.__version__}, CPU.", "",
           "## Synthetic (unseen) input parity", "",
           "| Input | Notebook reference | Flask | Difference | Output |","|---|---:|---:|---:|---|"]
    for r in refs: lines.append(f"| {r['input']} | {r['notebook_reference_score']:.6f} | {r['flask_score']:.6f} | {r['absolute_difference']:.2e} | {r['label']} |")
    lines.extend(["","Synthetic examples are independently constructed and have no verified labels; results demonstrate software behaviour only."])
    if valrefs:
        lines.extend(["","## Additional original validation-only parity","","| Input | Notebook reference | Flask | Difference | Output |","|---|---:|---:|---:|---|"])
        for r in valrefs: lines.append(f"| {r['input']} | {r['notebook_reference_score']:.6f} | {r['flask_score']:.6f} | {r['absolute_difference']:.2e} | {r['label']} |")
    lines.extend(["","## Checks",""]+[f"- PASS: {r['test']}" for r in checks])
    lines.extend(["","## CPU timing",f"100 warmed single predictions: median {np.median(inference):.3f} ms; mean {np.mean(inference):.3f} ms; p95 {np.percentile(inference,95):.3f} ms.",
                  "Measured in the execution environment, not the student's laptop; rerun locally for submission.",""])
    (ROOT/"evidence/test_results.md").write_text("\n".join(lines))
    print("\n".join(lines))

if __name__=="__main__":
    main()
