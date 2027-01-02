"""Beyond Sentiment — customer feedback intelligence.
Place in ui/beyond_sentiment.py. Uses the existing frozen DarijaBERT model.
Launch with create_app(inference); no predictions are fabricated.
"""
from __future__ import annotations
import csv
import io
import math
import threading
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

LABELS = ("anger", "disgust", "fear", "joy", "sadness", "surprise")
MAX_ROWS = 200
MAX_TEXT = 3000
ROOT = Path(__file__).resolve().parents[1]

class TextInput(BaseModel):
    text: str = Field(max_length=MAX_TEXT)

class BatchInput(BaseModel):
    csv_text: str = Field(max_length=2_000_000)
    column: str = Field(default="text", max_length=100)

def predict_labels(inference, text):
    result = inference.predict(text, seed=42)
    values = list(result["probabilities"])
    if len(values) != len(LABELS):
        raise ValueError("Invalid output length")
    out = []
    for label, value in zip(LABELS, values):
        p, threshold = float(value), float(result["thresholds"][label])
        if not (math.isfinite(p) and math.isfinite(threshold) and 0 <= p <= 1 and 0 <= threshold <= 1):
            raise ValueError("Invalid model output")
        if p >= threshold:
            out.append(label)
    return out

def parse_csv(value, column):
    try:
        value = value.removeprefix("\ufeff")
        try:
            dialect = csv.Sniffer().sniff(value[:4096], delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(io.StringIO(value), dialect=dialect)
        names = reader.fieldnames or []
        if column not in names:
            raise ValueError("Column not found. Available columns: " + ", ".join(names[:20]))
        rows = []
        for i, row in enumerate(reader, 1):
            text = (row.get(column) or "").strip()
            if not text:
                continue
            if len(text) > MAX_TEXT:
                raise ValueError(f"Row {i}: text exceeds {MAX_TEXT} characters.")
            rows.append((i, text))
            if len(rows) > MAX_ROWS:
                raise ValueError(f"Upload at most {MAX_ROWS} non-empty comments per batch.")
        if not rows:
            raise ValueError("No non-empty comments found.")
        return rows
    except csv.Error as exc:
        raise ValueError("Invalid CSV format.") from exc

def create_app(inference=None):
    if inference is None:
        from ui.app import DarijaBertInference, LABEL_ORDER
        if tuple(LABEL_ORDER) != LABELS:
            raise RuntimeError("Unexpected label order")
        inference = DarijaBertInference(str(ROOT / "outputs/darija_bert/final_experiment_v1"))
    app = FastAPI(title="Beyond Sentiment", docs_url=None, redoc_url=None, openapi_url=None)
    model_lock = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    def home():
        return HTMLResponse(PAGE, headers={"Cache-Control":"no-store"})

    @app.get("/api/health")
    def health():
        return {"status": "ready"}

    @app.post("/api/analyze")
    def analyze(body: TextInput):
        text = body.text.strip()
        if not text:
            raise HTTPException(400, "Enter a comment first.")
        try:
            with model_lock:
                labels = predict_labels(inference, text)
        except Exception as exc:
            print("Inference error:", type(exc).__name__)
            raise HTTPException(503, "Analysis unavailable. Please try again.") from exc
        return JSONResponse({"text": text, "emotions": labels}, headers={"Cache-Control":"no-store"})

    @app.post("/api/batch")
    def batch(body: BatchInput):
        try:
            rows = parse_csv(body.csv_text, body.column)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        try:
            with model_lock:
                results = [{"id": i, "text": text, "emotions": predict_labels(inference, text)} for i, text in rows]
        except Exception as exc:
            print("Batch inference error:", type(exc).__name__)
            raise HTTPException(503, "Batch analysis failed. Please try a smaller file.") from exc
        return JSONResponse({"rows": results}, headers={"Cache-Control":"no-store"})
    return app

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Beyond Sentiment · Customer intelligence</title>
<style>
:root{--ink:#153638;--muted:#697a7b;--line:#e0e9e7;--paper:#fff;--bg:#f4f8f7;--accent:#11695f;--nav:#123b3c;--light:#dff3ec}
*{box-sizing:border-box}body{margin:0;background:var(--bg);font-family:Inter,Arial,sans-serif;color:var(--ink);font-size:15px;line-height:1.5}button,input,textarea,select{font:inherit}button,a,input,textarea,select{outline-offset:4px}button{cursor:pointer;border:0}button:disabled{cursor:wait;opacity:.6}button:focus-visible,input:focus-visible,textarea:focus-visible,select:focus-visible{outline:2px solid #17a18d}a{color:var(--accent)}.shell{min-height:100vh;display:grid;grid-template-columns:240px minmax(0,1fr)}aside{background:var(--nav);color:#fff;padding:26px 18px;position:sticky;top:0;height:100vh;display:flex;flex-direction:column}.brand{display:flex;align-items:center;gap:11px;font-weight:700;font-size:18px;letter-spacing:-.45px;margin:0 0 50px 7px}.mark{height:38px;width:38px;display:grid;place-items:center;background:#bcecdf;border-radius:12px;color:#145e57;font-size:22px}.brand small{display:block;font-size:10px;color:#afcfca;font-weight:400;letter-spacing:.2px}.navlabel{font-size:10px;color:#a8c5c2;text-transform:uppercase;letter-spacing:1px;margin:0 10px 12px}.navbtn{background:transparent;color:#c9dedc;text-align:left;padding:12px;margin:3px 0;border-radius:9px;display:flex;align-items:center;gap:12px;min-height:45px}.navbtn.active,.navbtn:hover{background:#285654;color:white}.navbtn span:first-child{width:23px;font-size:18px}.asidebottom{margin-top:auto;border-top:1px solid #3d6261;padding:18px 7px;color:#b8d4d0;font-size:12px}.asidebottom b{color:#e9f8f3;display:block;margin-bottom:7px}main{min-width:0}.top{height:68px;background:#fff;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;padding:0 32px}.topname{font-size:13px;font-weight:600;color:#607675}.status{display:flex;align-items:center;gap:8px;font-size:12px;color:#466666}.dot{height:8px;width:8px;background:#36ad82;border-radius:50%}.wrap{padding:32px;max-width:1400px;margin:auto}.view[hidden]{display:none!important}.heading{display:flex;align-items:end;justify-content:space-between;gap:12px;margin:0 0 24px}.heading h1{font-size:32px;letter-spacing:-1.1px;line-height:1.15;margin:0 0 8px}.heading p{margin:0;color:var(--muted)}.hero{background:#164a48;color:white;border-radius:22px;overflow:hidden;position:relative;display:grid;grid-template-columns:1.25fr .8fr;gap:36px;padding:45px;min-height:330px;align-items:center}.hero h1{font-size:clamp(33px,4vw,54px);line-height:1.06;letter-spacing:-1.8px;margin:0 0 20px;font-weight:650}.hero p{max-width:570px;color:#cfebe7;font-size:17px;margin:0 0 26px}.hero .btn{background:#d8f5e9;color:#124d43}.hero .btn.secondary{background:transparent;color:white;border:1px solid #80b4a7}.hero-art{border:1px solid #639c95;border-radius:18px;background:#20605b;padding:24px;box-shadow:0 18px 35px #0d2e2c44;transform:rotate(-2deg)}.hero-art p{font-size:13px;color:#d7efe9;margin:0 0 14px}.hero-art h3{font-size:22px;margin:0 0 16px;line-height:1.2}.hero-message{background:#fff;color:var(--ink);padding:18px;border-radius:12px;font-size:17px;margin:12px 0}.hero-art .sub{font-size:11px;color:#d7efe9;margin:10px 0 0}.actions{display:flex;gap:10px;flex-wrap:wrap}.btn{background:var(--accent);color:white;border-radius:9px;padding:12px 18px;font-weight:650;display:inline-flex;gap:8px;align-items:center;justify-content:center;min-height:44px}.btn:hover{filter:brightness(.95)}.btn.secondary{background:white;color:var(--ink);border:1px solid #ccdcd8}.btn.small{padding:8px 12px;min-height:36px;font-size:13px}.sectiontitle{font-size:20px;margin:28px 0 15px;letter-spacing:-.35px}.grid{display:grid;gap:18px}.grid.three{grid-template-columns:repeat(3,minmax(0,1fr))}.grid.two{grid-template-columns:repeat(2,minmax(0,1fr))}.panel{background:var(--paper);border:1px solid var(--line);border-radius:16px;padding:23px;min-width:0;box-shadow:0 3px 12px #173b3210}.feature{background:white;text-align:left;min-height:185px;color:var(--ink);border:1px solid var(--line);border-radius:16px;padding:24px;transition:transform .15s,border-color .15s}.feature:hover{transform:translateY(-2px);border-color:#71b9a7}.feature .symbol{display:grid;place-items:center;background:var(--light);color:var(--accent);width:45px;height:45px;border-radius:11px;font-size:23px;margin-bottom:18px}.feature h3,.panel h2{font-size:19px;letter-spacing:-.4px;margin:0 0 8px}.feature p,.muted{color:var(--muted);margin:0;font-size:13px}.feature strong{display:block;margin-top:17px;color:var(--accent);font-size:13px}.notice{border-left:3px solid #9bbab4;background:#eef5f2;border-radius:3px 10px 10px 3px;padding:13px 16px;color:#4c6863;font-size:12px;margin-top:22px}.field{display:block;margin:18px 0 8px;color:#314d4b;font-weight:650;font-size:13px}textarea,input[type=text],input[type=search],select{width:100%;border:1px solid #cedddb;border-radius:10px;background:white;color:var(--ink);padding:12px}textarea{resize:vertical;min-height:190px;font-size:17px;line-height:1.7}.under{display:flex;justify-content:space-between;align-items:center;margin:8px 0 17px;font-size:12px;color:var(--muted)}.examples{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}.example{border:1px solid var(--line);background:#f8fbfa;color:#33554f;border-radius:8px;padding:7px 11px;font-size:13px}.example:hover{background:#e2f5ef}.empty{border:1px dashed #cfdfdc;border-radius:14px;padding:42px 16px;text-align:center;margin:20px 0;color:var(--muted);background:#fafcfb}.empty .symbol{display:block;font-size:34px;margin:0 0 10px;color:#84aaa2}.empty strong{color:var(--ink);display:block;font-size:17px;margin-bottom:7px}.emotions{display:flex;flex-wrap:wrap;gap:10px}.emotion{display:inline-flex;gap:8px;align-items:center;border-radius:8px;font-size:13px;font-weight:650;padding:7px 11px;white-space:nowrap}.emotion.big{padding:13px 16px;font-size:17px;min-width:145px;justify-content:center}.joy{background:#fff0cd;color:#855600}.anger{background:#fee5e3;color:#a23c33}.sadness{background:#e1edff;color:#2c61a3}.fear{background:#eee5fc;color:#65409e}.disgust{background:#e3f1d9;color:#4b731e}.surprise{background:#ffe9de;color:#b45323}.none{background:#edf1f0;color:#5e7270}.result-title{font-size:25px;line-height:1.15;letter-spacing:-.5px;margin:20px 0 12px}.result-text{font-size:14px;color:#5e7470;line-height:1.6;margin:12px 0 20px}.error{color:#9d2b25;background:#fce8e4;border-radius:8px;padding:12px;margin:12px 0;white-space:pre-wrap}.error:empty{display:none}.upload{border:2px dashed #bad1cb;border-radius:12px;background:#f8fcfa;padding:23px;text-align:center;cursor:pointer}.upload:hover{border-color:#4caa90}.upload input{max-width:100%;display:block;margin:15px auto 0}.filemeta{margin:12px 0 0;font-size:12px;color:var(--muted);overflow-wrap:anywhere}.metric{background:white;border:1px solid var(--line);border-radius:14px;padding:20px}.metric span{color:var(--muted);font-size:13px}.metric strong{display:block;font-size:33px;letter-spacing:-1px;line-height:1.2;margin-top:8px}.metric small{font-size:11px;color:var(--muted)}.dash-grid{grid-template-columns:1.2fr 1fr}.barrow{display:grid;grid-template-columns:83px minmax(0,1fr) 55px;gap:10px;align-items:center;margin:17px 0;font-size:13px}.track{height:13px;border-radius:10px;background:#edf2f1;overflow:hidden}.fill{height:100%;border-radius:10px}.barrow b{text-align:right}.tabletoolbar{display:grid;grid-template-columns:1fr 170px auto;align-items:end;gap:10px;margin:16px 0}.tablewrap{overflow:auto;border:1px solid var(--line);border-radius:10px}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:14px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}th{background:#f4f8f7;font-size:12px;color:#526964;white-space:nowrap}td:first-child{color:#78908a;width:50px}td:nth-child(2){min-width:180px;max-width:620px;overflow-wrap:anywhere}td:nth-child(3){min-width:190px}tbody tr:last-child td{border:0}.smalltext{font-size:12px;color:var(--muted);margin:10px 0 0}.sr{position:absolute;clip:rect(1px,1px,1px,1px)}footer{font-size:12px;color:#738783;margin:28px 0 0}.spinner{display:inline-block;width:15px;height:15px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;animation:spin 1s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}@media(max-width:1050px){.hero{padding:29px;grid-template-columns:1fr}.hero-art{display:none}.shell{grid-template-columns:205px minmax(0,1fr)}.wrap{padding:24px}.grid.three{gap:12px}.feature{padding:17px}}@media(max-width:760px){.shell{display:block}aside{position:static;height:auto;padding:16px;display:flex;flex-direction:row;flex-wrap:wrap;gap:5px}.brand{margin:0 0 10px;width:100%}.navlabel,.asidebottom{display:none}.navbtn{font-size:12px;flex:1;justify-content:center;padding:9px;gap:5px}.navbtn span:first-child{width:auto;font-size:14px}.top{padding:0 16px;height:49px}.wrap{padding:18px}.grid.three,.grid.two,.dash-grid{grid-template-columns:1fr}.hero{padding:23px;min-height:unset}.hero h1{font-size:35px}.heading h1{font-size:28px}.heading{align-items:start;flex-direction:column}.tabletoolbar{grid-template-columns:1fr}.metric strong{font-size:28px}.panel{padding:17px}.feature{min-height:unset}.status{font-size:11px}}
</style></head><body>
<div class="shell"><aside>
<div class="brand"><span class="mark" aria-hidden="true">◉</span><div>Beyond Sentiment<small>Customer intelligence</small></div></div>
<div class="navlabel">Workspace</div>
<button class="navbtn active" data-view="home"><span>⌂</span>Overview</button>
<button class="navbtn" data-view="analyze"><span>✳</span>Analyze text</button>
<button class="navbtn" data-view="batch"><span>▤</span>Batch analysis</button>
<button class="navbtn" data-view="dashboard"><span>▥</span>Insights</button>
<div class="asidebottom"><b>Moroccan Darija</b>Arabic script and Arabizi input<br>Research prototype · v1.0</div>
</aside><main><div class="top"><span class="topname" id="breadcrumb">Workspace / Overview</span><span class="status"><span class="dot"></span> Darija emotion analyzer</span></div>
<div class="wrap">
<section class="view" id="home">
<div class="hero"><div><h1>Understand what your customers really feel.</h1><p>Turn Moroccan Darija feedback into actionable emotional insights — one message or an entire dataset at a time.</p><div class="actions"><button class="btn" data-go="analyze">Analyze a message →</button><button class="btn secondary" data-go="batch">Import feedback</button></div></div>
<div class="hero-art"><p>Customer feedback</p><h3>There's more behind every message.</h3><div class="hero-message" dir="rtl">الخدمة زوينة ولكن تسنيت بزاف</div><p class="sub">Example input · Analyze it with the live model</p></div></div>
<h2 class="sectiontitle">Your workspace</h2><div class="grid three">
<button class="feature" data-go="analyze"><span class="symbol">✳</span><h3>Text analyzer</h3><p>Identify emotional signals in a review, comment or support message.</p><strong>Analyze text →</strong></button>
<button class="feature" data-go="batch"><span class="symbol">▤</span><h3>Batch analysis</h3><p>Import a CSV of customer feedback and classify up to 200 messages.</p><strong>Upload CSV →</strong></button>
<button class="feature" data-go="dashboard"><span class="symbol">▥</span><h3>Customer insights</h3><p>Discover emotion patterns, filter feedback and export results.</p><strong>Open insights →</strong></button>
</div><div class="notice">Emotion detection is an automated interpretation of text, not a determination of a person's feelings. Results may be incomplete or incorrect.</div>
</section>
<section class="view" id="analyze" hidden>
<div class="heading"><div><h1>Analyze a message</h1><p>Understand the emotional signals in Moroccan Darija feedback.</p></div></div>
<div class="grid two"><div class="panel"><h2>Customer message</h2><p class="muted">Paste a review, comment or support message.</p><label class="field" for="message">Text to analyze</label><textarea id="message" maxlength="3000" dir="auto" placeholder="كتب شي تعليق بالدارجة..."></textarea><div class="under"><span>Arabic or Arabizi</span><span id="charcount">0 / 3000</span></div><div class="actions"><button class="btn" id="analyzeBtn">Analyze emotions →</button><button class="btn secondary" id="clearBtn">Clear</button></div><div class="error" id="singleError" role="alert"></div><label class="field">Try a sample message</label><div class="examples">
<button class="example" data-example="فرحانة بزاف اليوم حيث نجحت">فرحانة بزاف اليوم حيث نجحت</button><button class="example" data-example="أنا خايفة وحزينة">أنا خايفة وحزينة</button><button class="example" data-example="ana ma3jbnich had service">ana ma3jbnich had service</button>
</div></div><div class="panel"><h2>Emotional profile</h2><p class="muted">The analysis can identify several emotions in one text.</p><div id="singleResult" aria-live="polite"><div class="empty"><span class="symbol">✳</span><strong>Ready when you are</strong>Submit a message to see its emotional profile.</div></div></div></div>
<div class="notice">Avoid entering confidential or personally identifiable information. The demo does not intentionally store messages on the server; input is processed for analysis.</div>
</section>
<section class="view" id="batch" hidden>
<div class="heading"><div><h1>Batch analysis</h1><p>Analyze your customer feedback at scale.</p></div><button class="btn secondary small" id="templateBtn">↓ CSV template</button></div>
<div class="grid two"><div class="panel"><h2>Upload feedback</h2><p class="muted">CSV in UTF-8 · Up to 200 non-empty messages · 2 MB maximum</p><label class="field" for="csvfile">Choose CSV file</label><div class="upload"><strong>Select your feedback dataset</strong><input type="file" id="csvfile" accept=".csv,text/csv"><div class="filemeta" id="fileMeta">No file selected</div></div><label class="field" for="column">Name of the text column</label><input id="column" type="text" value="text" maxlength="100"><div class="actions" style="margin-top:18px"><button class="btn" id="batchBtn">Analyze dataset →</button></div><div class="error" id="batchError" role="alert"></div><p class="smalltext">A successful import replaces the current dataset in this browser session. Blank rows are skipped.</p></div>
<div class="panel"><h2>Dataset status</h2><div id="batchState" aria-live="polite"><div class="empty"><span class="symbol">▤</span><strong>No dataset analyzed yet</strong>Upload a CSV and start analysis.</div></div><div class="notice">Use anonymized feedback. The dashboard is based on actual model predictions, not sample statistics.</div></div></div>
</section>
<section class="view" id="dashboard" hidden>
<div class="heading"><div><h1>Customer insights</h1><p>Explore the emotional patterns in your analyzed dataset.</p></div><button class="btn secondary small" data-go="batch">+ Import dataset</button></div>
<div id="noData" class="panel"><div class="empty"><span class="symbol">▥</span><strong>No analyzed feedback yet</strong>Import and analyze a CSV to populate your insights.</div><button class="btn" data-go="batch">Import feedback →</button></div>
<div id="dashboardData" hidden><div class="grid three" style="margin-bottom:18px"><div class="metric"><span>Comments analyzed</span><strong id="total">0</strong><small>Non-empty input rows</small></div><div class="metric"><span>With detected emotions</span><strong id="detected">0</strong><small>At least one modeled emotion</small></div><div class="metric"><span>Multiple emotions</span><strong id="multi">0</strong><small>Two or more detected labels</small></div></div>
<div class="grid dash-grid"><div class="panel"><h2>Emotion distribution</h2><p class="muted">Number of comments containing each emotion</p><div id="bars"></div><p class="smalltext">One comment may contribute to multiple emotion counts.</p></div><div class="panel"><h2>Feedback signals</h2><p class="muted">Browse comments for human review.</p><div id="signals"></div><p class="smalltext">Emotion labels are not satisfaction ratings; review the original text before making decisions.</p></div></div>
<div class="panel" style="margin-top:18px"><h2>Analyzed feedback</h2><div class="tabletoolbar"><div><label class="field" for="search">Search feedback</label><input type="search" id="search" placeholder="Search comments…"></div><div><label class="field" for="filter">Filter emotion</label><select id="filter"><option value="all">All feedback</option><option value="multi">Multiple emotions</option><option value="none">No emotion detected</option><option value="anger">Anger</option><option value="disgust">Disgust</option><option value="fear">Fear</option><option value="joy">Joy</option><option value="sadness">Sadness</option><option value="surprise">Surprise</option></select></div><button class="btn secondary" id="exportBtn">↓ Export CSV</button></div><div class="tablewrap"><table><thead><tr><th>Row</th><th>Customer feedback</th><th>Detected emotions</th></tr></thead><tbody id="tablebody"></tbody></table></div><p class="smalltext" id="tableCount"></p></div></div>
</section>
<footer>Beyond Sentiment · Moroccan Darija emotion intelligence · <a href="https://github.com/SoulaymaneBoulaich/Emotion-Detection-by-Darija" target="_blank" rel="noopener noreferrer">Project source</a></footer></div></main></div>
<script>
"use strict";
const $=id=>document.getElementById(id), names={anger:"Anger",disgust:"Disgust",fear:"Fear",joy:"Joy",sadness:"Sadness",surprise:"Surprise"}, arabic={anger:"الغضب",disgust:"الاشمئزاز",fear:"الخوف",joy:"الفرح",sadness:"الحزن",surprise:"المفاجأة"}, colors={anger:"#e87871",disgust:"#80a957",fear:"#9c82cc",joy:"#e5b64d",sadness:"#6e9ed9",surprise:"#e49b66"}, labels=Object.keys(names);
let data=[], filtered=[], busySingle=false,busyBatch=false;
function node(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e}
function show(view){document.querySelectorAll(".view").forEach(el=>el.hidden=el.id!==view);document.querySelectorAll(".navbtn").forEach(el=>{const active=el.dataset.view===view;el.classList.toggle("active",active);if(active)el.setAttribute("aria-current","page");else el.removeAttribute("aria-current")});$("breadcrumb").textContent="Workspace / "+({home:"Overview",analyze:"Analyze text",batch:"Batch analysis",dashboard:"Insights"}[view]);window.scrollTo(0,0);if(view==="dashboard")drawDashboard()}
document.querySelectorAll("[data-view],[data-go]").forEach(b=>b.addEventListener("click",()=>show(b.dataset.view||b.dataset.go)));
function chip(label,big=false){return node("span","emotion "+label+(big?" big":""),label==="none"?"No emotion detected":names[label]+(big?" · "+arabic[label]:""))}
function chipList(arr,big=false){const box=node("div","emotions");(arr.length?arr:["none"]).forEach(l=>box.append(chip(l,big)));return box}
function blank(title,desc){const box=node("div","empty");box.append(node("strong","",title),node("span","",desc));return box}
function loading(btn,on,txt){btn.disabled=on;btn.replaceChildren();if(on)btn.append(node("span","spinner"));btn.append(document.createTextNode(txt))}
async function api(path,body){const res=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});let json;try{json=await res.json()}catch{throw Error("Could not reach the analysis service. Please retry.")}if(!res.ok)throw Error(typeof json.detail==="string"?json.detail:"Invalid input or service unavailable.");return json}
$("message").addEventListener("input",()=>$("charcount").textContent=$("message").value.length+" / 3000");
document.querySelectorAll("[data-example]").forEach(b=>b.onclick=()=>{$("message").value=b.dataset.example;$("message").dispatchEvent(new Event("input"))});
$("clearBtn").onclick=()=>{if(busySingle)return;$("message").value="";$("message").dispatchEvent(new Event("input"));$("singleError").textContent="";$("singleResult").replaceChildren(blank("Ready when you are","Submit a message to see its emotional profile."))};
$("analyzeBtn").onclick=async()=>{if(busySingle)return;const text=$("message").value.trim();$("singleError").textContent="";if(!text){$("singleError").textContent="Enter a customer message first.";return}busySingle=true;loading($("analyzeBtn"),true,"Analyzing…");$("singleResult").replaceChildren(blank("Analyzing feedback","The emotion model is processing your text."));try{const result=await api("/api/analyze",{text});const arr=result.emotions;const title=arr.length===0?"No clear emotion detected":arr.length===1?"One emotion detected":"Multiple emotions detected";$("singleResult").replaceChildren(node("h3","result-title",title),chipList(arr,true),node("p","result-text",arr.length===0?"None of the six modeled emotion labels were detected. This does not mean the text is neutral.":"These emotional signals were identified by the model. Use the original message to interpret the context."));}catch(e){$("singleError").textContent=e.message;$("singleResult").replaceChildren(blank("Analysis unavailable","Please try again."))}finally{busySingle=false;loading($("analyzeBtn"),false,"Analyze emotions →")}};
$("csvfile").onchange=()=>{const f=$("csvfile").files[0];$("fileMeta").textContent=f?f.name+" · "+Math.ceil(f.size/1024)+" KB":"No file selected"};
function safeCSV(v){let s=String(v??"");if(/^\s*[=+\-@\t\r]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'}
function downloadCSV(name,contents){const a=document.createElement("a");const url=URL.createObjectURL(new Blob(["\ufeff",contents],{type:"text/csv;charset=utf-8"}));a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000)}
$("templateBtn").onclick=()=>downloadCSV("feedback_template.csv",["text",safeCSV("فرحانة بزاف الخدمة زوينة"),safeCSV("ana ma3jbnich had service")].join("\n"));
$("batchBtn").onclick=async()=>{if(busyBatch)return;const f=$("csvfile").files[0],column=$("column").value.trim();$("batchError").textContent="";if(!f||!column){$("batchError").textContent="Choose a CSV file and enter the text column name.";return}if(f.size>2000000){$("batchError").textContent="File is larger than 2 MB.";return}busyBatch=true;loading($("batchBtn"),true,"Analyzing dataset…");$("batchState").replaceChildren(blank("Processing feedback","Please keep this page open. Large datasets may take a few minutes."));try{const result=await api("/api/batch",{csv_text:await f.text(),column});data=result.rows;$("filter").value="all";$("search").value="";const button=node("button","btn","View customer insights →");button.onclick=()=>show("dashboard");$("batchState").replaceChildren(node("h3","result-title",data.length+" comments analyzed"),node("p","result-text","Your emotional insights are ready."),button);drawDashboard()}catch(e){$("batchError").textContent=e.message;$("batchState").replaceChildren(blank("Import not completed",data.length?"Your previous dataset is still available.":"Check your CSV and retry."))}finally{busyBatch=false;loading($("batchBtn"),false,"Analyze dataset →")}};
function drawDashboard(){$("noData").hidden=!!data.length;$("dashboardData").hidden=!data.length;if(!data.length)return;const count=label=>data.filter(r=>r.emotions.includes(label)).length;$("total").textContent=data.length;$("detected").textContent=data.filter(r=>r.emotions.length).length;$("multi").textContent=data.filter(r=>r.emotions.length>1).length;$("bars").replaceChildren();[...labels].sort((a,b)=>count(b)-count(a)).forEach(l=>{const n=count(l);const row=node("div","barrow");const t=node("div","track"),f=node("div","fill");f.style.width=(100*n/data.length)+"%";f.style.background=colors[l];t.append(f);row.append(node("span","",names[l]),t,node("b","",n));$("bars").append(row)});$("signals").replaceChildren();[["Anger or disgust",data.filter(r=>r.emotions.some(l=>l==="anger"||l==="disgust")).length,"anger"],["Joy",count("joy"),"joy"],["No emotion detected",data.filter(r=>!r.emotions.length).length,"none"]].forEach(([name,n,l])=>{const row=node("div","barrow");row.style.gridTemplateColumns="1fr auto";row.append(node("span","emotion "+l,name),node("b","",n));$("signals").append(row)});renderTable()}
function renderTable(){const q=$("search").value.trim().toLowerCase(),f=$("filter").value;filtered=data.filter(r=>(!q||r.text.toLowerCase().includes(q))&&(f==="all"||(f==="multi"?r.emotions.length>1:f==="none"?r.emotions.length===0:r.emotions.includes(f))));const body=$("tablebody");body.replaceChildren();filtered.forEach(r=>{const tr=node("tr"),text=node("td","",r.text),em=node("td");text.dir="auto";em.append(chipList(r.emotions));tr.append(node("td","",r.id),text,em);body.append(tr)});if(!filtered.length){const tr=node("tr"),td=node("td","","No comments match these filters.");td.colSpan=3;tr.append(td);body.append(tr)}$("tableCount").textContent=filtered.length+" of "+data.length+" comments · Export includes current filters.";$("exportBtn").disabled=!filtered.length}
$("search").oninput=renderTable;$("filter").onchange=renderTable;$("exportBtn").onclick=()=>downloadCSV("beyond_sentiment_results.csv",["row,text,emotions",...filtered.map(r=>[r.id,r.text,r.emotions.join("; ")||"No emotion detected"].map(safeCSV).join(","))].join("\n"));
</script></body></html>"""

def start_server(inference=None, port=7861):
    """Start a background server for a Colab notebook; stop using server.should_exit=True."""
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(create_app(inference), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server, thread

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(create_app(), host="0.0.0.0", port=7861)
