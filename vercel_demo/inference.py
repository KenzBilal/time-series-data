"""TensorFlow-free inference of the original trained stacked Keras LSTM."""
from pathlib import Path
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parent
SYMBOLS=("RELIANCE","HDFCBANK","ICICIBANK","INFY","TCS")
def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))
def layer(seq,kernel,recurrent,bias,return_sequences):
    units=recurrent.shape[0]
    h=np.zeros((seq.shape[0],units),np.float32);c=np.zeros_like(h)
    outputs=[]
    for t in range(seq.shape[1]):
        z=seq[:,t,:]@kernel+h@recurrent+bias
        i,f,g,o=np.split(z,4,axis=1)
        c=sigmoid(f)*c+sigmoid(i)*np.tanh(g)
        h=sigmoid(o)*np.tanh(c)
        if return_sequences:outputs.append(h)
    return np.stack(outputs,axis=1) if return_sequences else h
@lru_cache(maxsize=5)
def load(symbol):
    if symbol not in SYMBOLS:raise ValueError("No trained model exists for this instrument")
    with np.load(ROOT/"private_models"/f"{symbol}.npz",allow_pickle=False) as f:
        w=[f[f"w{i}"].astype(np.float32) for i in range(10)]
        offset=float(f["offset"]);scale=float(f["scale"])
    expected=[(1,256),(64,256),(256,),(64,128),(32,128),(128,),(32,16),(16,),(16,1),(1,)]
    if any(a.shape!=b or not np.isfinite(a).all() for a,b in zip(w,expected)) or not np.isfinite([offset,scale]).all() or scale<=0:raise ValueError("Model artifact invalid")
    return w,offset,scale
def predict_scaled(x,w):
    x=np.asarray(x,np.float32)
    if x.ndim!=3 or x.shape[1:]!=(60,1) or not np.isfinite(x).all():raise ValueError("Expected finite 60-session windows")
    hidden=layer(x,*w[:3],True)
    hidden=layer(hidden,*w[3:6],False)
    return np.maximum(hidden@w[6]+w[7],0)@w[8]+w[9]
def recursive(symbol,closes,horizon):
    w,offset,scale=load(symbol)
    x=np.asarray(closes,np.float64)
    if len(x)<60 or not np.isfinite(x).all() or (x<=0).any():raise ValueError("Need at least 60 positive, finite closes")
    window=(x[-60:]*scale+offset).astype(np.float32).reshape(1,60,1)
    output=[]
    for _ in range(horizon):
        pred=float(predict_scaled(window,w)[0,0])
        value=(pred-offset)/scale
        if not np.isfinite(value) or value<=0:raise ValueError("Model produced an invalid price; forecast withheld")
        output.append(value)
        window=np.concatenate((window[:,1:,:],np.asarray([[[pred]]],np.float32)),axis=1)
    return output
