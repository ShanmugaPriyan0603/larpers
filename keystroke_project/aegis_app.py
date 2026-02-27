"""
aegis_app.py — Aegis Node: Enterprise Passive Health Telemetry Dashboard

Run with:
    streamlit run aegis_app.py

Features:
- Typing test UI: random words displayed, user types them, letters highlight
  green (correct) / red (incorrect) in real time.
- Flight-time metrics computed from actual user keystrokes (no random input).
- Live line chart of avg_flight_time_ms and sedentary_minutes.
- Risk prediction via aegis_model.pkl with exact medical advisories.
"""

import os
import json
import random
import time

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import streamlit.components.v1 as components

# ── page config ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Aegis Node", layout="wide")

# ── paths ───────────────────────────────────────────────────────────────────
_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_DIR, "aegis_model.pkl")

# ── load model ──────────────────────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model not found at `{MODEL_PATH}`.  "
        "Run `python train_model.py` first to generate aegis_model.pkl."
    )
    st.stop()

model = joblib.load(MODEL_PATH)

# ── header ──────────────────────────────────────────────────────────────────
st.title("Aegis Node: Enterprise Passive Health Telemetry")

# ── sidebar — hardcoded metrics from training run ───────────────────────────
st.sidebar.header("Model Metrics (from training)")
st.sidebar.metric("Accuracy Score", "0.89")
st.sidebar.subheader("Confusion Matrix")
st.sidebar.text(
    "            Pred 0  Pred 1  Pred 2\n"
    "Actual 0  [  66       1       0  ]\n"
    "Actual 1  [   2      55      10  ]\n"
    "Actual 2  [   0       9      57  ]"
)

# ── word list for typing test ───────────────────────────────────────────────
WORD_POOL = [
    "real", "ear", "earn", "arena", "lane", "lean", "area", "lie", "are",
    "rare", "near", "earlier", "nearer", "linen", "era", "eerie", "rain",
    "line", "liner", "alien", "rail", "nail", "reel", "keen", "knee",
    "lake", "kale", "ankle", "rank", "link", "ink", "risk", "silk",
    "skill", "kill", "ill", "still", "till", "fill", "hill", "mill",
    "will", "pill", "spill", "grill", "drill", "thrill", "chill",
    "the", "and", "for", "that", "with", "this", "from", "have",
    "been", "were", "said", "each", "which", "their", "time",
    "about", "would", "make", "like", "just", "over", "such",
]


def _generate_word_sequence(n: int = 15) -> str:
    """Return a string of n random words separated by spaces."""
    return " ".join(random.choices(WORD_POOL, k=n))


# ── session state initialisation ────────────────────────────────────────────
if "target_text" not in st.session_state:
    st.session_state.target_text = _generate_word_sequence()
if "history" not in st.session_state:
    st.session_state.history = pd.DataFrame({
        "avg_flight_time_ms": pd.Series(dtype="float64"),
        "flight_variance": pd.Series(dtype="float64"),
        "sedentary_minutes": pd.Series(dtype="int64"),
    })

target_text = st.session_state.target_text

# ── typing test HTML / JS component ────────────────────────────────────────
TYPING_HTML = r"""
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body, html { background: transparent; }
  #typing-area {
    font-family: 'Courier New', Consolas, monospace;
    font-size: 24px;
    line-height: 2;
    padding: 24px;
    background: #1a1d24;
    border-radius: 12px;
    color: #555;
    user-select: none;
    outline: none;
    min-height: 140px;
    letter-spacing: 2px;
    cursor: default;
    border: 2px solid transparent;
    transition: border-color 0.2s;
    word-wrap: break-word;
    overflow-wrap: break-word;
    white-space: pre-wrap;
    width: 100%;
    max-width: 100%;
    overflow: hidden;
  }
  #typing-area:focus { border-color: #4da6ff; }
  .c-ok   { color: #4caf50; }
  .c-err  { color: #ff5252; background: rgba(255,82,82,0.12); border-radius: 3px; }
  .c-cur  { border-bottom: 2.5px solid #4da6ff; color: #e0e0e0; }
  .c-wait { color: #555; }
  .c-done { opacity: 0.5; }
  #hud {
    display: flex; gap: 32px; padding: 10px 4px 14px; font-family: 'Segoe UI', sans-serif;
    font-size: 15px; color: #999;
  }
  #hud b { color: #4da6ff; margin-left: 4px; }
  #focus-hint {
    display: none; text-align: center; padding: 10px; color: #888;
    font-family: 'Segoe UI', sans-serif; font-size: 14px;
  }
  #typing-area:not(:focus) ~ #focus-hint { display: block; }
  #done-banner {
    display: none; text-align: center; padding: 16px; margin-top: 12px;
    background: #1b5e20; color: #fff; border-radius: 10px;
    font-family: 'Segoe UI', sans-serif; font-size: 18px; font-weight: 600;
  }
</style>

<div id="hud">
  Speed: <b id="h-wpm">0.0 wpm</b> |
  Accuracy: <b id="h-acc">100 %</b> |
  Avg Flight: <b id="h-ft">— ms</b> |
  Keys: <b id="h-n">0</b>
</div>
<div id="typing-area" tabindex="0"></div>
<div id="focus-hint">⬆️ Click the box above and start typing</div>
<div id="done-banner">✅ Typing complete — analysing results…</div>

<script>
(function(){
  const T = __TARGET_JSON__;
  const box = document.getElementById('typing-area');
  let pos = 0, ok = 0, tot = 0, t0 = null;
  let lastUp = null;
  let finished = false;
  const fts = [];
  let ticker = null;

  /* ── render characters ────────────────────────────────────── */
  function draw(){
    box.innerHTML = '';
    for(let i=0;i<T.length;i++){
      const s = document.createElement('span');
      s.textContent = T[i]===' ' ? '\u00B7' : T[i];
      s.className = 'c-wait';
      s.dataset.i = i;
      box.appendChild(s);
    }
    cur();
  }
  function cur(){
    box.querySelectorAll('span').forEach((s,i)=>{
      s.classList.toggle('c-cur', i===pos);
    });
  }
  function mark(i,cls){
    const s = box.querySelector('[data-i="'+i+'"]');
    if(s) s.className = cls;
  }

  function send(done){
    const s = stats();
    const el = performance.now() - (t0||performance.now());
    const wpm = el>0 ? parseFloat(((ok/5)/(el/60000)).toFixed(1)) : 0;
    const acc = tot>0 ? parseFloat(((ok/tot)*100).toFixed(1)) : 100;
    const msg = {
      avg_flight_time_ms: parseFloat(s.avg.toFixed(2)),
      flight_variance:    parseFloat(s.v.toFixed(2)),
      total_keys: tot, correct_keys: ok,
      accuracy_pct: acc, wpm: wpm,
      position: pos, target_length: T.length,
      done: !!done
    };
    window.parent.postMessage(
      {type:'streamlit:setComponentValue', value: JSON.stringify(msg)}, '*');
  }

  function complete(){
    finished = true;
    if(ticker) clearInterval(ticker);
    box.classList.add('c-done');
    document.getElementById('done-banner').style.display = 'block';
    document.getElementById('focus-hint').style.display = 'none';
    send(true);
  }

  /* ── keyboard handlers ─────────────────────────────────── */
  box.addEventListener('keydown', e=>{
    if(finished) { e.preventDefault(); return; }
    if(['Shift','Control','Alt','Meta','CapsLock','Tab','Escape'].includes(e.key)) return;
    e.preventDefault();
    if(pos>=T.length) return;
    if(!t0) t0 = performance.now();

    const now = performance.now();
    if(lastUp!==null){
      const ft = now - lastUp;
      if(ft>0 && ft<3000) fts.push(ft);
    }

    if(e.key==='Backspace'){
      if(pos>0){ pos--; mark(pos,'c-wait'); }
      cur(); return;
    }

    let ch = e.key===' ' ? ' ' : (e.key.length===1 ? e.key : null);
    if(ch===null) return;

    tot++;
    if(ch===T[pos]){ ok++; mark(pos,'c-ok'); } else { mark(pos,'c-err'); }
    pos++;
    cur();
    hud();

    /* if last character just typed → finish */
    if(pos >= T.length){ complete(); }
  });

  box.addEventListener('keyup', ()=>{ if(!finished) lastUp=performance.now(); });

  /* ── HUD update ────────────────────────────────────────── */
  function stats(){
    const r = fts.slice(-10);
    if(!r.length) return {avg:0, v:0};
    const m = r.reduce((a,b)=>a+b,0)/r.length;
    if(r.length<2) return {avg:m, v:0};
    return {avg:m, v:r.reduce((s,x)=>s+(x-m)**2,0)/(r.length-1)};
  }
  function hud(){
    const el = performance.now() - (t0||performance.now());
    const wpm = el>0 ? ((ok/5)/(el/60000)).toFixed(1) : '0.0';
    const acc = tot>0 ? ((ok/tot)*100).toFixed(0) : '100';
    const s = stats();
    document.getElementById('h-wpm').textContent = wpm+' wpm';
    document.getElementById('h-acc').textContent = acc+' %';
    document.getElementById('h-ft').textContent  = s.avg>0 ? s.avg.toFixed(1)+' ms' : '— ms';
    document.getElementById('h-n').textContent   = tot;
  }

  /* ── periodic send while typing (for live HUD on Python side) ── */
  ticker = setInterval(()=>{ if(tot>0 && !finished) send(false); }, 1000);

  /* ── boot ──────────────────────────────────────────────── */
  draw();
  setTimeout(()=>box.focus(), 300);
  document.addEventListener('click', ()=>{ if(!finished) box.focus(); });
})();
</script>
"""


def typing_component(target: str, height: int = 300):
    """Render the typing-test and return latest metrics JSON (or None)."""
    html = TYPING_HTML.replace("__TARGET_JSON__", json.dumps(target))
    return components.html(html, height=height, scrolling=False)


# ── render typing test ──────────────────────────────────────────────────────
st.subheader("⌨️ Type the words below")
raw = typing_component(target_text, height=340)

# ── parse result from component ─────────────────────────────────────────────
payload = None
if raw and isinstance(raw, str):
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        payload = None

is_done = payload.get("done", False) if payload else False

# ── while typing: just show a live HUD bar ──────────────────────────────────
if payload and payload.get("total_keys", 0) > 0 and not is_done:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Speed", f"{payload['wpm']} wpm")
    c2.metric("Accuracy", f"{payload['accuracy_pct']}%")
    c3.metric("Avg Flight", f"{payload['avg_flight_time_ms']:.1f} ms")
    c4.metric("Keys Typed", payload["total_keys"])
    # keep polling so we pick up the "done" message
    time.sleep(1)
    st.rerun()

# ── typing finished → show full analysis ────────────────────────────────────
elif is_done:
    st.divider()
    st.subheader("📊 Analysis Results")

    avg_ft = payload["avg_flight_time_ms"]
    fl_var = payload["flight_variance"]
    sed_min = min(int(payload["total_keys"] / 10 * 60), 300)

    # metrics row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Speed", f"{payload['wpm']} wpm")
    c2.metric("Accuracy", f"{payload['accuracy_pct']}%")
    c3.metric("Avg Flight Time", f"{avg_ft:.1f} ms")
    c4.metric("Total Keys", payload["total_keys"])

    # append to history
    new_row = pd.DataFrame([{
        "avg_flight_time_ms": avg_ft,
        "flight_variance": fl_var,
        "sedentary_minutes": sed_min,
    }])
    st.session_state.history = pd.concat(
        [st.session_state.history, new_row], ignore_index=True,
    )

    # chart
    st.subheader("Telemetry History")
    cdf = st.session_state.history[["avg_flight_time_ms", "sedentary_minutes"]].copy()
    cdf.columns = ["Avg Flight Time (ms)", "Sedentary Minutes"]
    st.line_chart(cdf)

    # prediction
    X_live = pd.DataFrame([{
        "avg_flight_time_ms": avg_ft,
        "flight_variance": fl_var,
        "sedentary_minutes": sed_min,
    }])
    prediction = int(model.predict(X_live)[0])

    st.subheader("Risk Prediction")
    st.metric("Predicted Label", prediction)

    # advisory
    if prediction == 0:
        st.success(
            "Status: Optimal. Baseline neuromotor and cardiovascular metrics detected."
        )
    elif prediction == 1:
        st.warning(
            "Warning: Moderate Risk. CDC guidelines indicate prolonged sedentary "
            "state (Pre-Diabetes marker). Advisory: Mandate a 15-minute physical "
            "screen break to regulate vascular pressure."
        )
    elif prediction == 2:
        st.error(
            "Critical Alert: High Risk. Compound neuromotor slowing (IEEE "
            "Parkinson's risk baseline) and severe immobility detected. Advisory: "
            "Halt high-focus tasks immediately. Recommend HR occupational health "
            "screening."
        )

    # new round button
    st.divider()
    if st.button("🔄 Start New Round", type="primary"):
        st.session_state.target_text = _generate_word_sequence()
        st.rerun()

# ── not started yet ─────────────────────────────────────────────────────────
else:
    st.info("Click the dark box above and start typing to begin keystroke capture.")
    st.caption("Results will appear once you finish typing all the words.")
