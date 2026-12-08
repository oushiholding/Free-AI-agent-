import os
import requests
from flask import Flask, request, jsonify, Response

app = Flask(__name__)

SYSTEM_PROMPT = os.environ.get(
    "AGENT_PROMPT",
    "You are a helpful, concise assistant for Oushi Holding LLC.",
)
ACCESS_KEY = os.environ.get("ACCESS_KEY", "")
ORDER = [p.strip() for p in os.environ.get("PROVIDER_ORDER", "gemini,groq,openrouter").split(",")]
TIMEOUT = 45


def call_gemini(messages):
    key = os.environ["GEMINI_API_KEY"].strip()
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in messages
    ]
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": key},
        json={"system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]}, "contents": contents},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def _openai_style(url, key, model, messages):
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {key.strip()}"},
        json={"model": model, "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def call_groq(messages):
    return _openai_style(
        "https://api.groq.com/openai/v1/chat/completions",
        os.environ["GROQ_API_KEY"],
        os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
        messages,
    )


def call_openrouter(messages):
    return _openai_style(
        "https://openrouter.ai/api/v1/chat/completions",
        os.environ["OPENROUTER_API_KEY"],
        os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
        messages,
    )


PROVIDERS = {
    "gemini": ("GEMINI_API_KEY", call_gemini),
    "groq": ("GROQ_API_KEY", call_groq),
    "openrouter": ("OPENROUTER_API_KEY", call_openrouter),
}


def ask(messages, only=None):
    errors = []
    for name in ([only] if only else ORDER):
        if name not in PROVIDERS:
            continue
        env, fn = PROVIDERS[name]
        if not os.environ.get(env):
            continue
        try:
            return name, fn(messages)
        except Exception as e:
            detail = getattr(getattr(e, "response", None), "text", "") or str(e)
            errors.append(f"{name}: {type(e).__name__} {detail[:300]}")
    if errors:
        raise RuntimeError("No provider answered. " + " | ".join(errors))
    raise RuntimeError("No API keys set.")


@app.get("/health")
def health():
    return {"ok": True, "providers": [n for n, (e, _) in PROVIDERS.items() if os.environ.get(e)]}


@app.post("/chat")
def chat():
    data = request.get_json(silent=True) or {}
    if ACCESS_KEY and data.get("key") != ACCESS_KEY:
        return jsonify(error="Unauthorized"), 401
    msg = (data.get("message") or "").strip()
    if not msg:
        return jsonify(error="Missing 'message'"), 400
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in (data.get("history") or [])[-20:]
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    try:
        provider, reply = ask(history + [{"role": "user", "content": msg}], data.get("provider"))
        return jsonify(reply=reply, provider=provider)
    except Exception as e:
        return jsonify(error=str(e)), 502


PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>AI Agent</title>
<style>body{font-family:system-ui;max-width:640px;margin:0 auto;padding:12px}
#log{min-height:50vh}.u{text-align:right;color:#06c}.a{margin:8px 0}
input,select,button{font-size:16px;padding:8px;margin:2px 0;width:100%;box-sizing:border-box}</style>
<div id=log></div>
<input id=key type=password placeholder="Access key (if set)">
<select id=prov><option value="">Auto (fallback)</option><option>gemini</option><option>groq</option><option>openrouter</option></select>
<input id=msg placeholder="Type a message"><button onclick=send()>Send</button>
<script>
let h=[];const log=document.getElementById('log');
function add(c,t){log.insertAdjacentHTML('beforeend','<div class='+c+'></div>');log.lastChild.textContent=t}
async function send(){const m=msg.value.trim();if(!m)return;msg.value='';add('u',m);
const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({message:m,history:h,key:key.value,provider:prov.value})});
const d=await r.json();const t=d.reply||('Error: '+d.error);add('a',t+(d.provider?' ['+d.provider+']':''));
if(d.reply){h.push({role:'user',content:m},{role:'assistant',content:d.reply})}}
msg.addEventListener('keydown',e=>{if(e.key==='Enter')send()})
</script>"""


@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")
