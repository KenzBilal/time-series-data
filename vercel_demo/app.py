"""Temporary private college inference service; no trades, no server-side storage."""
import os,hashlib,hmac,time,datetime,csv,io,json,logging
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo
import numpy as np
import requests
from flask import Flask,request,jsonify,render_template
import inference
ROOT=Path(__file__).resolve().parent
app=Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=350000,DEBUG=False)
EXPIRY=1798630200
META=json.loads((ROOT/"private_models/metadata.json").read_text())
def fail(msg,status=400):return jsonify(success=False,error=msg),status
@app.before_request
def gate():
    if time.time()>=EXPIRY:return fail("Academic demo expired at 5 PM IST.",410)
    expected=os.environ.get("DEMO_PASSWORD_HASH","")
    a=request.authorization
    if len(expected)!=64:return fail("Private deployment not configured.",503)
    good=a and a.type=="basic" and hmac.compare_digest((a.username or "").encode(),os.environ.get("DEMO_USERNAME","college").encode()) and hmac.compare_digest(hashlib.sha256((a.password or "").encode()).hexdigest(),expected)
    if not good:return "Private academic demonstration. Login required.",401,{"WWW-Authenticate":'Basic realm="Time Series Data", charset="UTF-8"'}
    if request.headers.get("Sec-Fetch-Site")=="cross-site" and request.path.startswith("/api/"):return fail("Cross-site API request rejected.",403)
    if request.path.startswith("/api/") and request.method=="POST" and request.headers.get("Origin"):
        if request.headers["Origin"] not in ("https://"+request.host,"http://"+request.host):return fail("Cross-origin request rejected.",403)
@app.after_request
def headers(r):
    r.headers["Cache-Control"]="no-store, private, max-age=0"
    r.headers["X-Content-Type-Options"]="nosniff"
    r.headers["Referrer-Policy"]="no-referrer"
    r.headers["X-Frame-Options"]="DENY"
    return r
@app.errorhandler(413)
def big(e):return fail("CSV or request too large.",413)
@app.errorhandler(500)
def err(e):return fail("Analysis could not be completed.",500)
@app.route("/")
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html",symbols=[{"ticker":s,"name":META[s]["name"]} for s in inference.SYMBOLS],token_configured=bool(os.environ.get("UPSTOX_ACCESS_TOKEN")))
@app.get("/api/status")
def status():
    return jsonify(success=True,engine="Original trained Keras LSTM; equivalent NumPy inference",models=list(inference.SYMBOLS),broker_configured=bool(os.environ.get("UPSTOX_ACCESS_TOKEN")),expires="2026-12-30T17:00:00+05:30")
def normalize(data):
    by={}
    for row in data:
        try:
            d=datetime.date.fromisoformat(str(row[0])[:10])
            nums=np.asarray(row[1:6],dtype=np.float64)
        except (ValueError,TypeError,IndexError):raise ValueError("Invalid candle row")
        if len(nums)!=5 or not np.isfinite(nums).all() or (nums[:4]<=0).any() or nums[4]<0 or nums[2]>min(nums[0],nums[3]) or nums[1]<max(nums[0],nums[3]):raise ValueError("Invalid OHLCV value")
        if d in by:raise ValueError("Duplicate candle session")
        by[d]=nums
    if len(by)<60 or len(by)>5000:raise ValueError("Expected 60 to 5,000 daily candles")
    return [(str(d),*by[d].tolist()) for d in sorted(by)]
def collect(symbol,token):
    if not token:return None,"Upstox token is not configured. Enter a private token or upload your own historical CSV.",409
    end=str(datetime.datetime.now(ZoneInfo("Asia/Kolkata")).date()-datetime.timedelta(days=1))
    key=quote(META[symbol]["key"],safe="")
    url=f"https://api.upstox.com/v3/historical-candle/{key}/days/1/{end}/2022-01-01"
    try:
        r=requests.get(url,headers={"Accept":"application/json","Authorization":"Bearer "+token},timeout=25,allow_redirects=False)
        if r.status_code in (401,403):return None,"Upstox token expired or not authorized. Refresh it in your private settings or use the CSV fallback.",409
        if r.status_code!=200:return None,f"Upstox historical data request failed (HTTP {r.status_code}).",502
        d=r.json()
        return normalize(d.get("data",{}).get("candles",[])),None,200
    except requests.RequestException:return None,"Upstox network request failed; no prices invented.",502
    except (ValueError,TypeError,AttributeError):return None,"Upstox returned invalid candle data.",502
def csv_data(text):
    if not isinstance(text,str) or len(text)>300000:raise ValueError("Invalid CSV size")
    c=csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    fields=["Date","Open","High","Low","Close","Volume"]
    if not c.fieldnames or not all(k in c.fieldnames for k in fields):raise ValueError("CSV requires Date, Open, High, Low, Close, Volume")
    return normalize([[row[k] for k in fields] for row in c])
def forecast_days(last,n):
    d=datetime.date.fromisoformat(last);out=[]
    while len(out)<n:
        d+=datetime.timedelta(days=1)
        if d.weekday()<5:out.append(str(d))
    return out
def indicators(closes):
    c=np.asarray(closes,np.float64)
    a20=float(c[-20:].mean());a50=float(c[-50:].mean())
    diff=np.diff(c);g=np.maximum(diff,0);l=np.maximum(-diff,0)
    ag=g[:14].mean();al=l[:14].mean()
    for a,b in zip(g[14:],l[14:]):ag=(13*ag+a)/14;al=(13*al+b)/14
    rsi=50.0 if ag==al==0 else (100.0 if al==0 else 100-100/(1+ag/al))
    trend="Above 50-session average" if a20>a50 else ("Below 50-session average" if a20<a50 else "Flat")
    return {"ma20":round(a20,2),"ma50":round(a50,2),"rsi":round(float(rsi),2),"trend":trend}
@app.post("/api/analyze")
def analyze():
    body=request.get_json(silent=True)
    if not isinstance(body,dict):return fail("Expected JSON")
    s=body.get("symbol");h=body.get("horizon")
    if s not in inference.SYMBOLS or type(h)!=int or h not in (7,30,60):return fail("Choose a supported model and forecast horizon")
    try:
        if body.get("source")=="csv":
            rows=csv_data(body.get("csv",""));source="Your uploaded historical CSV"
        else:
            token=body.get("token") or os.environ.get("UPSTOX_ACCESS_TOKEN","")
            if not isinstance(token,str) or len(token)>8192 or "\n" in token or "\r" in token:return fail("Invalid token")
            rows,error,code=collect(s,token)
            if error:return fail(error,code)
            source="Live request to Upstox historical candles"
        closes=[r[4] for r in rows]
        pred=inference.recursive(s,closes,h)
        dates=forecast_days(rows[-1][0],h)
        meta=META[s]["comparison"]
        return jsonify(success=True,symbol=s,name=META[s]["name"],source=source,rows=len(rows),last_date=rows[-1][0],last_close=round(closes[-1],2),history=[{"date":r[0],"close":round(r[4],2)} for r in rows[-120:]],forecast=[{"date":d,"price":round(p,2)} for d,p in zip(dates,pred)],change_pct=round((pred[-1]/closes[-1]-1)*100,2),indicators=indicators(closes),evaluation=meta,dates_note="Forecast dates approximate weekdays; NSE holidays are not removed.",model_note="Original trained LSTM. The saved one-step testing results were worse than a simple last-close baseline. Research only; not validated for trading.")
    except (ValueError,TypeError,OSError,KeyError) as exc:
        return fail(str(exc) if isinstance(exc,ValueError) and len(str(exc))<160 else "Data/model validation failed.",422)
if __name__=="__main__":
    app.run("127.0.0.1",18771,debug=False)
