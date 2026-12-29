"""Run only on original trusted local environment. Exports no source candle rows or credentials."""
import sys,json,pathlib,os
import numpy as np
from tensorflow import keras
import joblib
import inference
src=pathlib.Path(sys.argv[1]).resolve()
dest=inference.ROOT/"private_models";dest.mkdir(exist_ok=True)
symbols=json.loads((src/"data/instruments.json").read_text())
keys={x["s"]:{"name":x["n"],"key":x["k"]} for x in symbols}
metadata={}
rng=np.random.default_rng(12)
for sym in inference.SYMBOLS:
 m=keras.models.load_model(src/"models"/f"{sym}_lstm.keras",compile=False)
 params=m.get_weights()
 assert len(params)==10
 scaler=joblib.load(src/"models"/f"{sym}_scaler.pkl")
 offset=float(scaler.min_[0]);scale=float(scaler.scale_[0])
 np.savez_compressed(dest/f"{sym}.npz",**{f"w{i}":v for i,v in enumerate(params)},offset=offset,scale=scale)
 w,_,_=inference.load(sym)
 x=rng.uniform(0,1.25,size=(100,60,1)).astype(np.float32)
 expected=m(x,training=False).numpy()
 actual=inference.predict_scaled(x,w)
 error=float(np.max(np.abs(expected-actual)))
 assert error<2e-5,(sym,error)
 import csv
 with (src/"data/processed"/f"{sym}.csv").open() as f: rows=list(csv.DictReader(f))
 raw=np.array([float(r["Close"]) for r in rows[-60:]],np.float64)
 win=(raw*scale+offset).astype(np.float32).reshape(1,60,1)
 out=[]
 for _ in range(60):
  v=float(m(win,training=False).numpy()[0,0]);out.append((v-offset)/scale)
  win=np.concatenate((win[:,1:,:],np.array([[[v]]],dtype=np.float32)),axis=1)
 pred=inference.recursive(sym,raw,60);delta=float(np.max(np.abs(np.array(pred)-np.array(out))))
 assert delta<0.1,(sym,delta)
 ev=json.loads((src/"reports/results"/f"{sym}_evaluation.json").read_text())
 metadata[sym]={**keys[sym],"comparison":{"lstm":ev["lstm"],"baseline":ev["baseline"],"test_count":ev["n_test"]},"last_data_date":rows[-1]["Date"],"max_scaled_difference":error,"max_60step_rupee_difference":delta}
 print(f"{sym}: 100 windows max scaled delta={error:.9f}; 60-step delta=₹{delta:.6f}",flush=True)
(dest/"metadata.json").write_text(json.dumps(metadata,indent=2))
print("All five model exports matched Keras without copying any raw data",flush=True)
