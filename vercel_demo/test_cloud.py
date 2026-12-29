import base64,datetime,hashlib,io,csv,os
import numpy as np
import pytest
from unittest.mock import patch
import app,inference
@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DEMO_PASSWORD_HASH",hashlib.sha256(b"test-secret").hexdigest())
    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN","")
    return app.app.test_client()
AUTH={"Authorization":"Basic "+base64.b64encode(b"college:test-secret").decode()}
def data(n=90,invalid=False):
    f=io.StringIO();w=csv.writer(f);w.writerow(["Date","Open","High","Low","Close","Volume"])
    for i in range(n):
        x=1000+i
        w.writerow([str(datetime.date(2025,1,1)+datetime.timedelta(days=i)),x,x+2,x-2,x+1,-1 if invalid and i==0 else 100])
    return f.getvalue()
@pytest.mark.parametrize("route",["/","/dashboard","/api/status","/static/style.css","/private_models/RELIANCE.npz"])
def test_gate(client,route):
    assert client.get(route).status_code==401
def test_expired(client):
    with patch.object(app.time,"time",return_value=app.EXPIRY+1):
        assert client.get("/",headers=AUTH).status_code==410
def test_config_absent(client,monkeypatch):
    monkeypatch.delenv("DEMO_PASSWORD_HASH")
    assert client.get("/").status_code==503
def test_private_weights_not_a_public_route(client):
    assert client.get("/private_models/RELIANCE.npz",headers=AUTH).status_code==404
@pytest.mark.parametrize("sym",inference.SYMBOLS)
def test_real_model(client,sym):
    response=client.post("/api/analyze",headers=AUTH,json={"symbol":sym,"source":"csv","csv":data(),"horizon":7})
    assert response.status_code==200 and len(response.json["forecast"])==7
def test_bad_rows(client):
    assert client.post("/api/analyze",headers=AUTH,json={"symbol":"RELIANCE","source":"csv","csv":data(invalid=True),"horizon":7}).status_code==422
def test_bad_horizon(client):
    assert client.post("/api/analyze",headers=AUTH,json={"symbol":"RELIANCE","source":"csv","csv":data(),"horizon":999}).status_code==400
def test_broker_without_token(client):
    assert client.post("/api/analyze",headers=AUTH,json={"symbol":"RELIANCE","source":"broker","horizon":7}).status_code==409
def test_cross_site(client):
    assert client.post("/api/analyze",headers={**AUTH,"Sec-Fetch-Site":"cross-site"},json={}).status_code==403
def test_broker_rejects_bad_symbol(client):
    assert client.post("/api/analyze",headers=AUTH,json={"symbol":"../../x","source":"broker","horizon":7}).status_code==400

def test_configurable_username(client, monkeypatch):
    monkeypatch.setenv("DEMO_USERNAME","collage")
    assert client.get("/dashboard",headers=AUTH).status_code==401
    auth={"Authorization":"Basic "+base64.b64encode(b"collage:test-secret").decode()}
    assert client.get("/dashboard",headers=auth).status_code==200
