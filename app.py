import json, sys
from pathlib import Path
import joblib, pandas as pd, streamlit as st
import altair as alt
import streamlit.components.v1 as components

H = Path(__file__).parent
sys.path.insert(0, str(H))
from amr_core import (  # noqa: E402
    CAT, NUM, app_strict, load_model, pair_reliability, validate_inputs, verify_frozen_data,
)

st.set_page_config(page_title="AMR Resistance Predictor", page_icon="🧫", layout="wide")

# ---------------------------------------------------------------- design (CSS inside Python)
# ---------------------------------------------------------------- light / dark mode
if "dark" not in st.session_state:
    st.session_state["dark"] = False
DARK = bool(st.session_state["dark"])

def native_css(ink, head, muted, panel, field, line, accent, alert_bg):
    return f"""<style>
[data-testid="stMarkdownContainer"] > p, [data-testid="stMarkdownContainer"] > ul, [data-testid="stMarkdownContainer"] > ol,
[data-testid="stMarkdownContainer"] li, [data-testid="stMarkdownContainer"] > p strong, [data-testid="stMarkdownContainer"] > p em, [data-testid="stMarkdownContainer"] li strong{{color:{ink}!important}}
[data-testid="stMarkdownContainer"] > h1, [data-testid="stMarkdownContainer"] > h2, [data-testid="stMarkdownContainer"] > h3, [data-testid="stMarkdownContainer"] > h4,
[data-testid="stHeading"] h1, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3, [data-testid="stHeading"] h4{{color:{head}!important}}
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *, [data-testid="stRadio"] label, [data-testid="stRadio"] label *,
[data-testid="stToggle"] label, [data-testid="stToggle"] label *, [data-testid="stCheckbox"] label *{{color:{ink}!important}}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *{{color:{muted}!important}}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *{{color:{muted}!important}}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] *{{color:{head}!important}}
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] *{{color:{muted}!important}}
button[data-baseweb="tab"] p{{color:inherit!important}}
input, textarea{{color:{ink}!important;-webkit-text-fill-color:{ink}!important;background:{field}!important;caret-color:{ink}}}
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"], div[data-baseweb="select"]{{background:{field}!important;border:1px solid {line}!important;border-radius:10px!important}}
div[data-baseweb="select"] div{{background:transparent!important;border-color:transparent!important}}
div[data-baseweb="select"] *{{color:{ink}!important}}
[data-testid="stNumberInputContainer"] > div{{background:transparent!important}}
[data-testid="stSelectbox"] .react-aria-ComboBox > div{{background:{field}!important;border:1px solid {line}!important;border-radius:10px!important}}
[data-testid="stSelectbox"] .react-aria-ComboBox button{{background:transparent!important;color:{ink}!important}}
[data-testid="stSelectbox"] .react-aria-ComboBox svg{{fill:{ink}!important;color:{ink}!important}}
.react-aria-Popover, .react-aria-Popover > *, .react-aria-ListBox, [role="listbox"]{{background:{panel}!important;border-color:{line}!important}}
[role="option"], [role="option"] *{{color:{ink}!important;background:transparent!important}}
[role="option"]:hover, [role="option"][data-focused="true"], [role="option"][data-selected="true"]{{background:{accent}33!important}}
[data-testid="stTooltipIcon"] button{{background:transparent!important}}
[data-testid="stRadio"] label:has(input:not(:checked)) > div:first-child, [data-testid="stRadio"] label:has(input:not(:checked)) > div:first-child *{{background:{field}!important;border-color:{muted}!important}}
div[data-baseweb="select"] svg{{fill:{ink}!important}}
div[data-baseweb="popover"] > div, div[data-baseweb="popover"] ul, div[data-baseweb="menu"]{{background:{panel}!important}}
div[data-baseweb="popover"] li, div[data-baseweb="popover"] li *{{color:{ink}!important;background:transparent!important}}
div[data-baseweb="popover"] li:hover, div[data-baseweb="popover"] li[aria-selected="true"]{{background:{accent}33!important}}
[data-testid="stTooltipContent"], [data-testid="stTooltipContent"] *{{color:{ink}!important;background:{panel}!important}}
[data-testid="stNumberInput"] button:not([aria-label^="Help"]) svg{{fill:{ink}!important}}
[data-testid="stTooltipIcon"] svg{{fill:none!important}}
[data-testid="stTooltipIcon"], [data-testid="stTooltipIcon"] *{{color:{muted}!important}}
[data-testid="stAlert"]{{background:{alert_bg}!important;border:1px solid {line};border-left:5px solid {accent};border-radius:12px}}
[data-testid="stAlert"] *{{color:{ink}!important;background:transparent!important}}
[data-testid="stTable"] table{{width:100%;border-collapse:collapse;background:{panel};border-radius:12px;overflow:hidden}}
[data-testid="stTable"] th, [data-testid="stTable"] td{{color:{ink}!important;background:{panel}!important;border:1px solid {line}!important;padding:8px 12px!important;text-align:left}}
[data-testid="stTable"] th{{color:{head}!important;font-weight:700!important}}
[data-testid="stTable"]{{overflow-x:auto}}
</style>"""

def show_chart(ch):
    try:
        st.altair_chart(ch, width="stretch", theme=None)
    except TypeError:          # older Streamlit versions
        st.altair_chart(ch, use_container_width=True, theme=None)


BG_JS = r"""
(function(){
  if (window.__amrBg) return;
  var cv = document.createElement('canvas'); cv.id = 'amr-bg';
  cv.style.cssText = 'position:fixed;left:0;top:0;width:100vw;height:100vh;z-index:0;pointer-events:none;';
  document.body.appendChild(cv);
  var ctx = cv.getContext('2d');
  var W = 0, H = 0, dpr = 1, dark = false, on = true, raf = 0, last = 0, t0 = 0;
  var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var mouse = {x: -9999, y: -9999};
  var bugs = [], pills = [], dots = [], ripples = [];
  function rnd(a, b){ return a + Math.random() * (b - a); }
  function mkBug(){
    var rod = Math.random() < 0.6;
    return {x: rnd(0, W), y: rnd(0, H), vx: rnd(-.2, .2), vy: rnd(-.2, .2), a: rnd(0, 6.28), w: rnd(-.004, .004),
            len: rod ? rnd(22, 42) : 0, r: rod ? rnd(6, 9) : rnd(8, 13), rod: rod, res: Math.random() < .25,
            life: 1, dying: false, t: rnd(0, 100), flash: 0, fl: Math.random() < .5};
  }
  function mkPill(){ return {x: rnd(0, W), y: rnd(0, H), vx: rnd(-.12, .12), vy: rnd(-.12, .12), a: rnd(0, 6.28), w: rnd(-.003, .003), L: rnd(26, 38), r: rnd(7, 9)}; }
  function mkDot(){ return {x: rnd(0, W), y: rnd(0, H), vx: rnd(-.08, .08), vy: rnd(-.08, .08), r: rnd(1.2, 3)}; }
  function fill(arr, n, mk){ while (arr.length < n) arr.push(mk()); arr.length = n; }
  function resize(){
    dpr = Math.min(window.devicePixelRatio || 1, 2); W = window.innerWidth; H = window.innerHeight;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    var area = W * H;
    fill(bugs, Math.max(16, Math.min(44, Math.round(area / 50000))), mkBug);
    fill(pills, Math.max(4, Math.min(9, Math.round(area / 220000))), mkPill);
    fill(dots, Math.max(20, Math.min(60, Math.round(area / 30000))), mkDot);
    if (!on) draw();   // keep the frozen picture after a resize
  }
  function C(){
    return dark ? {bf: 'rgba(56,189,248,', bs: 'rgba(125,211,252,', pa: 'rgba(147,197,253,.20)', pb: 'rgba(56,189,248,.36)', pl: 'rgba(147,197,253,.5)', dot: 'rgba(147,197,253,.22)', rip: 'rgba(56,189,248,', sh: 'rgba(251,191,36,'}
                : {bf: 'rgba(37,99,235,',  bs: 'rgba(30,64,175,',   pa: 'rgba(30,64,175,.10)',  pb: 'rgba(37,99,235,.24)', pl: 'rgba(30,64,175,.38)',  dot: 'rgba(30,64,175,.16)', rip: 'rgba(37,99,235,',  sh: 'rgba(217,119,6,'};
  }
  function wrap(o, m){ if (o.x < -m) o.x = W + m; if (o.x > W + m) o.x = -m; if (o.y < -m) o.y = H + m; if (o.y > H + m) o.y = -m; }
  function capsule(L, r){ ctx.beginPath(); ctx.arc(L / 2, 0, r, -Math.PI / 2, Math.PI / 2); ctx.arc(-L / 2, 0, r, Math.PI / 2, -Math.PI / 2); ctx.closePath(); }
  function update(dt){
    var i, b, p, d, f, dx, dy, k;
    for (i = 0; i < bugs.length; i++){
      b = bugs[i]; b.t += dt;
      b.vx += rnd(-.012, .012) * dt; b.vy += rnd(-.012, .012) * dt;
      dx = b.x - mouse.x; dy = b.y - mouse.y; d = Math.sqrt(dx * dx + dy * dy);
      if (d < 150 && d > 1){ f = (1 - d / 150) * .05 * dt; b.vx += dx / d * f; b.vy += dy / d * f; }
      k = Math.sqrt(b.vx * b.vx + b.vy * b.vy); if (k > .55){ b.vx *= .55 / k; b.vy *= .55 / k; }
      b.vx *= .995; b.vy *= .995;
      b.x += b.vx * dt; b.y += b.vy * dt; b.a += b.w * dt + Math.sin(b.t * .02) * .0015 * dt; wrap(b, 60);
      if (b.flash > 0) b.flash = Math.max(0, b.flash - .02 * dt);
      if (b.dying){ b.life -= .018 * dt; if (b.life <= 0){ b.x = rnd(0, W); b.y = rnd(0, H); b.life = 0; b.dying = false; b.res = Math.random() < .25; } }
      else if (b.life < 1){ b.life = Math.min(1, b.life + .006 * dt); }
    }
    for (i = 0; i < pills.length; i++){ p = pills[i]; p.x += p.vx * dt; p.y += p.vy * dt; p.a += p.w * dt; wrap(p, 60); }
    for (i = 0; i < dots.length; i++){ p = dots[i]; p.x += p.vx * dt; p.y += p.vy * dt; wrap(p, 10); }
    for (i = ripples.length - 1; i >= 0; i--){
      var rp = ripples[i]; rp.r += 3.4 * dt;
      for (var j = 0; j < bugs.length; j++){
        b = bugs[j]; if (b.dying || b.life < .6) continue;
        dx = b.x - rp.x; dy = b.y - rp.y; d = Math.sqrt(dx * dx + dy * dy);
        if (!rp.hit[j] && Math.abs(d - rp.r) < 14){
          rp.hit[j] = 1;
          if (b.res){ b.flash = 1; if (d > 1){ b.vx += dx / d * .5; b.vy += dy / d * .5; } } else { b.dying = true; }
        }
      }
      if (rp.r > rp.max) ripples.splice(i, 1);
    }
  }
  function draw(){
    var c = C(), i, b, p, a;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = c.dot;
    for (i = 0; i < dots.length; i++){ p = dots[i]; ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, 6.283); ctx.fill(); }
    for (i = 0; i < pills.length; i++){
      p = pills[i]; ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(p.a);
      capsule(p.L, p.r); ctx.fillStyle = c.pa; ctx.fill();
      ctx.save(); capsule(p.L, p.r); ctx.clip(); ctx.fillStyle = c.pb; ctx.fillRect(0, -p.r, p.L / 2 + p.r, p.r * 2); ctx.restore();
      capsule(p.L, p.r); ctx.lineWidth = 1.2; ctx.strokeStyle = c.pl; ctx.stroke(); ctx.restore();
    }
    for (i = 0; i < bugs.length; i++){
      b = bugs[i]; a = b.life; if (a <= 0.02) continue;
      ctx.save(); ctx.translate(b.x, b.y); ctx.rotate(b.a); ctx.scale(.6 + .4 * a, .6 + .4 * a);
      if (b.fl && b.rod){
        ctx.beginPath(); ctx.moveTo(-b.len / 2 - b.r, 0);
        for (var s = 1; s <= 14; s++){ ctx.lineTo(-b.len / 2 - b.r - s * 2.2, Math.sin(s * .9 + b.t * .12) * 3.2); }
        ctx.lineWidth = 1.1; ctx.strokeStyle = c.bs + (.35 * a) + ')'; ctx.stroke();
      }
      if (b.rod) capsule(b.len, b.r); else { ctx.beginPath(); ctx.arc(0, 0, b.r, 0, 6.283); }
      ctx.fillStyle = c.bf + (.16 * a) + ')'; ctx.fill(); ctx.lineWidth = 1.4; ctx.strokeStyle = c.bs + (.55 * a) + ')'; ctx.stroke();
      ctx.beginPath(); if (b.rod) ctx.ellipse(0, 0, b.len * .28, b.r * .45, 0, 0, 6.283); else ctx.arc(0, 0, b.r * .42, 0, 6.283);
      ctx.fillStyle = c.bs + (.22 * a) + ')'; ctx.fill();
      if (b.res){
        ctx.beginPath(); if (b.rod) ctx.ellipse(0, 0, b.len / 2 + b.r + 6, b.r + 6, 0, 0, 6.283); else ctx.arc(0, 0, b.r + 6, 0, 6.283);
        ctx.setLineDash([3, 4]); ctx.lineWidth = 1.4 + b.flash * 1.6; ctx.strokeStyle = c.sh + ((.38 + .55 * b.flash) * a) + ')'; ctx.stroke(); ctx.setLineDash([]);
      }
      ctx.restore();
    }
    for (i = 0; i < ripples.length; i++){
      var rp = ripples[i], al = Math.max(0, 1 - rp.r / rp.max);
      ctx.beginPath(); ctx.arc(rp.x, rp.y, rp.r, 0, 6.283); ctx.lineWidth = 2; ctx.strokeStyle = c.rip + (.45 * al) + ')'; ctx.stroke();
      ctx.beginPath(); ctx.arc(rp.x, rp.y, rp.r * .72, 0, 6.283); ctx.lineWidth = 1; ctx.strokeStyle = c.rip + (.22 * al) + ')'; ctx.stroke();
    }
  }
  function frame(ts){
    raf = window.requestAnimationFrame(frame);
    if (document.hidden) return;
    var dt = last ? Math.min(3, (ts - last) / 16.7) : 1; last = ts;
    update(dt); draw(); api.frames++;
  }
  function start(){ if (!raf && !reduced){ last = 0; raf = window.requestAnimationFrame(frame); } if (reduced) draw(); }
  function stop(){ if (raf){ window.cancelAnimationFrame(raf); raf = 0; } }
  var api = {frames: 0, bugs: bugs, ripples: ripples,
    set: function(cfg){
      dark = !!cfg.dark; on = cfg.on !== false; cv.style.display = 'block';
      if (on) start(); else { stop(); draw(); }
      if (on && reduced) draw();
    }};
  window.__amrBg = api;
  resize(); window.addEventListener('resize', resize);
  document.addEventListener('mousemove', function(e){ mouse.x = e.clientX; mouse.y = e.clientY; }, {passive: true});
  document.addEventListener('mouseleave', function(){ mouse.x = -9999; mouse.y = -9999; });
  document.addEventListener('click', function(e){
    if (!on || reduced) return;
    var t = e.target;
    if (t && t.closest && t.closest('button, input, select, textarea, a, label, [role="tab"], [role="switch"], [data-baseweb], [data-testid="stToggle"], [data-testid="stTable"], svg, canvas')) return;
    ripples.push({x: e.clientX, y: e.clientY, r: 6, max: 230, hit: {}});
    if (ripples.length > 6) ripples.shift();
  });
})();
"""

def inject_background(dark, enabled):
    """Animated bacteria / antibiotic background drawn on a canvas BEHIND the page."""
    cfg = json.dumps({"dark": bool(dark), "on": bool(enabled)})
    html = (
        "<script>(function(){var P=window.parent;"
        "if(!P.__amrBg){var s=P.document.createElement('script');s.id='amr-bg-js';s.textContent=" + json.dumps(BG_JS) + ";P.document.head.appendChild(s);}"
        "if(P.__amrBg){P.__amrBg.set(" + cfg + ");}})();</script>")
    try:
        st.iframe(html, height=1)            # newer Streamlit
    except Exception:
        components.html(html, height=0)      # older Streamlit

def chart_cfg(ink, grid):
    return dict(labelColor=ink, titleColor=ink, gridColor=grid, domainColor=grid, tickColor=grid)

def hbar(series, color, ink, grid):
    d = (series * 100).rename("value").rename_axis("name").reset_index()   # shown as percentages
    ch = (alt.Chart(d).mark_bar(color=color, cornerRadiusEnd=4)
          .encode(x=alt.X("value:Q", title=None, axis=alt.Axis(labelExpr="datum.value + '%'")), y=alt.Y("name:N", sort=None, title=None),
                  tooltip=["name", alt.Tooltip("value:Q", format=".1f", title="Resistance rate (%)")])
          .properties(height=max(120, 30 * len(d))))
    ch = ch.configure(background="transparent").configure_view(strokeOpacity=0).configure_axis(**chart_cfg(ink, grid))
    show_chart(ch)

def yline(series, color, ink, grid):
    d = (series * 100).rename("value").rename_axis("year").reset_index()   # shown as percentages
    d["year"] = d["year"].astype(int).astype(str)
    ch = (alt.Chart(d).mark_line(color=color, point=alt.OverlayMarkDef(color=color), strokeWidth=3)
          .encode(x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("value:Q", title=None, axis=alt.Axis(labelExpr="datum.value + '%'")),
                  tooltip=["year", alt.Tooltip("value:Q", format=".1f", title="Resistance rate (%)")]).properties(height=300))
    ch = ch.configure(background="transparent").configure_view(strokeOpacity=0).configure_axis(**chart_cfg(ink, grid))
    show_chart(ch)

CSS_LIGHT = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Cairo:wght@400;600;700&display=swap');
:root{--navy:#0B2A5B;--navy2:#143A7A;--blue:#2563EB;--sky:#38BDF8;--ice:#E3EEFD;--muted:#5A6F94;--line:#C9DAF2;--ink:#0B2A5B}
html, body, [class*="css"], .stApp{font-family:'Inter','Cairo',sans-serif}
.stApp{background:radial-gradient(900px 420px at 100% 0%,rgba(56,189,248,.30),transparent 60%),radial-gradient(800px 420px at 0% 18%,rgba(37,99,235,.14),transparent 60%),linear-gradient(180deg,#D6E6FB 0%,#E4EEFC 45%,#EEF4FD 100%);background-attachment:fixed;color:var(--ink)}
[data-testid="stAppViewContainer"]{position:relative;z-index:1}
[data-testid="stElementContainer"]:has(iframe[title="st.iframe"]), [data-testid="stElementContainer"]:has(iframe[height="0"]){display:none}
.block-container{padding-top:3.6rem;max-width:1200px}
header[data-testid="stHeader"]{background:transparent}
h1,h2,h3,h4{color:var(--navy);letter-spacing:-.2px}
/* ---------- hero ---------- */
.hero{position:relative;overflow:hidden;display:flex;align-items:center;justify-content:space-between;gap:24px;
 background:radial-gradient(circle at 88% 15%,rgba(56,189,248,.40) 0%,rgba(56,189,248,0) 48%),linear-gradient(125deg,#0B2A5B 0%,#143A7A 55%,#1F58C2 100%);
 color:#fff;border-radius:22px;padding:32px 40px;margin-bottom:22px;box-shadow:0 14px 32px rgba(11,42,91,.28)}
.hero:before{content:"";position:absolute;inset:0;background-image:radial-gradient(rgba(255,255,255,.13) 1px,transparent 1px);background-size:22px 22px;opacity:.5;pointer-events:none}
.hero>*{position:relative}
.eyebrow{font-size:.74rem;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:#8FD8FF;margin-bottom:10px}
.hero h1{margin:0 0 8px 0;font-size:2.2rem;font-weight:800;color:#fff;padding:0;letter-spacing:-.5px}
.hero h1 em{font-style:normal;color:#8FD8FF}
.hero p{margin:0;font-size:1.02rem;opacity:.95;max-width:760px;line-height:1.6;color:#E3EEFF}
.pill{display:inline-block;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.35);color:#fff;border-radius:999px;padding:4px 14px;font-size:.8rem;font-weight:600;margin:16px 8px 0 0}
/* ---------- steps ---------- */
.step{font-weight:700;font-size:1.08rem;color:var(--navy);margin-bottom:6px}
.step span{display:inline-flex;align-items:center;justify-content:center;width:30px;height:30px;border-radius:10px;background:linear-gradient(135deg,var(--blue),var(--navy2));color:#fff;margin-right:12px;font-size:.95rem;font-weight:800;box-shadow:0 4px 10px rgba(37,99,235,.35)}
/* ---------- native widgets ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]{background:rgba(255,255,255,.86)!important;backdrop-filter:blur(7px);border:1px solid var(--line)!important;border-radius:16px;box-shadow:0 8px 22px rgba(11,42,91,.10)}
button[data-baseweb="tab"]{font-weight:600;color:var(--muted);padding:10px 18px}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--navy)}
div[data-baseweb="tab-list"]{border-bottom:1px solid var(--line)}
div[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--blue),var(--sky));height:3px;border-radius:3px}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,div[data-baseweb="base-input"]{background:#F3F8FF!important;border-color:var(--line)!important;border-radius:10px!important}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,var(--blue) 0%,var(--navy2) 100%);border:0;color:#fff;font-weight:700;border-radius:12px;padding:.7rem 1.9rem;box-shadow:0 8px 18px rgba(37,99,235,.32);transition:all .15s}
.stButton>button[kind="primary"]:hover{transform:translateY(-1px);box-shadow:0 12px 24px rgba(37,99,235,.42);color:#fff}
.stButton>button[kind="primary"]:disabled{background:#B8C4DD;box-shadow:none}
div[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-left:5px solid var(--blue);border-radius:14px;padding:14px 18px;box-shadow:0 6px 16px rgba(11,42,91,.08)}
div[data-testid="stMetricValue"]{color:var(--navy);font-weight:800}
div[data-testid="stAlert"]{border-radius:12px}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden}
/* ---------- result card ---------- */
.result{border-radius:18px;padding:26px 30px;margin-top:16px;border:2px solid;box-shadow:0 12px 28px rgba(11,42,91,.14)}
.res-r{background:#FDECEC;border-color:#D64545}
.res-s{background:#E6F6EE;border-color:#2E9E66}
.badge{display:inline-block;font-weight:700;letter-spacing:.5px;border-radius:999px;padding:5px 16px;color:#fff;font-size:.88rem}
.res-r .badge{background:#D64545}.res-s .badge{background:#2E9E66}
.pct{font-size:3.6rem;font-weight:800;line-height:1.1;margin:10px 0 2px 0;color:var(--navy)}
.pctlabel{color:var(--muted);font-size:.95rem}
.meter{position:relative;height:16px;border-radius:9px;margin:22px 0 6px 0;background:linear-gradient(90deg,#2E9E66 0%,#F2C14E 45%,#D64545 100%)}
.marker{position:absolute;top:-6px;width:6px;height:28px;border-radius:3px;background:var(--navy);box-shadow:0 0 0 2px #fff}
.tick{position:absolute;top:-4px;width:2px;height:24px;background:#fff;border-left:2px dashed var(--navy)}
.scale{display:flex;justify-content:space-between;font-size:.8rem;color:var(--muted)}
.explain{margin-top:14px;font-size:1.02rem;color:var(--navy)}
.rel{display:inline-block;border-radius:8px;padding:2px 10px;font-weight:600;font-size:.88rem}
.rel-h{background:#D7F0E2;color:#1B6B45}.rel-m{background:#FBEFC8;color:#8A6410}.rel-l{background:#F9D9D9;color:#9B2B2B}
.disc{background:#FFF8E6;border-left:5px solid #F2C14E;border-radius:10px;padding:12px 18px;margin-top:18px;font-size:.92rem;color:#5B4A12}
.demo{background:var(--ice);border-left:5px solid var(--blue);border-radius:10px;padding:12px 18px;margin-top:12px;font-size:.92rem;color:var(--navy2)}
.foot{margin-top:34px;padding-top:14px;border-top:1px solid var(--line);color:var(--muted);font-size:.82rem;text-align:center}
</style>"""
CSS_DARK = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Cairo:wght@400;600;700&display=swap');
:root{--bg:#061021;--panel:#0C1B3A;--panel2:#10244B;--line:#20407A;--ink:#E8EEFB;--muted:#9FB2D8;--blue:#3B82F6;--sky:#38BDF8;--navy2:#12306B}
html, body, [class*="css"], .stApp{font-family:'Inter','Cairo',sans-serif}
.stApp{background:radial-gradient(1100px 520px at 88% -8%,rgba(56,189,248,.16),transparent 60%),radial-gradient(900px 480px at -5% 8%,rgba(59,130,246,.18),transparent 60%),linear-gradient(180deg,#061021 0%,#081833 55%,#061021 100%);background-attachment:fixed;color:var(--ink)}
[data-testid="stAppViewContainer"]{position:relative;z-index:1}
[data-testid="stElementContainer"]:has(iframe[title="st.iframe"]), [data-testid="stElementContainer"]:has(iframe[height="0"]){display:none}
.block-container{padding-top:3.6rem;max-width:1200px}
header[data-testid="stHeader"]{background:transparent}
h1,h2,h3,h4{color:#fff;letter-spacing:-.2px}
p,li,label,span,div{color:inherit}
hr{border-color:var(--line)}
.hero{position:relative;overflow:hidden;display:flex;align-items:center;justify-content:space-between;gap:24px;
 background:radial-gradient(circle at 88% 15%,rgba(56,189,248,.38) 0%,rgba(56,189,248,0) 48%),linear-gradient(125deg,#0A1F44 0%,#10306B 55%,#1747A8 100%);
 color:#fff;border-radius:22px;padding:32px 40px;margin-bottom:22px;box-shadow:0 18px 44px rgba(0,0,0,.45),inset 0 0 0 1px rgba(255,255,255,.10)}
.hero:before{content:"";position:absolute;inset:0;background-image:radial-gradient(rgba(255,255,255,.12) 1px,transparent 1px);background-size:22px 22px;opacity:.5;pointer-events:none}
.hero>*{position:relative}
.eyebrow{font-size:.74rem;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:var(--sky);margin-bottom:10px}
.hero h1{margin:0 0 8px 0;font-size:2.2rem;font-weight:800;color:#fff;padding:0;letter-spacing:-.5px}
.hero h1 em{font-style:normal;color:var(--sky)}
.hero p{margin:0;font-size:1.02rem;opacity:.94;max-width:760px;line-height:1.6;color:#DCE7FB}
.pill{display:inline-block;background:rgba(56,189,248,.14);border:1px solid rgba(56,189,248,.5);color:#CDEBFF;border-radius:999px;padding:4px 14px;font-size:.8rem;font-weight:600;margin:16px 8px 0 0}
.step{font-weight:700;font-size:1.08rem;color:#fff;margin-bottom:6px}
.step span{display:inline-flex;align-items:center;justify-content:center;width:30px;height:30px;border-radius:10px;background:linear-gradient(135deg,var(--blue),var(--sky));color:#06142F;margin-right:12px;font-size:.95rem;font-weight:800;box-shadow:0 4px 14px rgba(56,189,248,.35)}
div[data-testid="stVerticalBlockBorderWrapper"]{background:linear-gradient(180deg,rgba(16,36,75,.82),rgba(12,27,58,.82));backdrop-filter:blur(7px);border:1px solid var(--line)!important;border-radius:16px;box-shadow:0 10px 28px rgba(0,0,0,.30)}
button[data-baseweb="tab"]{font-weight:600;color:var(--muted);padding:10px 18px}
button[data-baseweb="tab"][aria-selected="true"]{color:#fff}
div[data-baseweb="tab-list"]{border-bottom:1px solid var(--line)}
div[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--blue),var(--sky));height:3px;border-radius:3px}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,div[data-baseweb="base-input"]{background:#081631!important;border-color:var(--line)!important;border-radius:10px!important}
div[data-testid="stNumberInput"] button{background:#0C1B3A;border-color:var(--line)}
div[data-testid="stCaptionContainer"],.stCaption{color:var(--muted)!important}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,var(--blue) 0%,#1D4ED8 100%);border:0;color:#fff;font-weight:700;border-radius:12px;padding:.7rem 1.9rem;box-shadow:0 10px 24px rgba(59,130,246,.40);transition:all .15s}
.stButton>button[kind="primary"]:hover{transform:translateY(-1px);box-shadow:0 14px 30px rgba(56,189,248,.45);color:#fff}
.stButton>button[kind="primary"]:disabled{background:#2A3A5E;color:#7F90B5;box-shadow:none}
div[data-testid="stMetric"]{background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--line);border-left:5px solid var(--sky);border-radius:14px;padding:14px 18px;box-shadow:0 8px 22px rgba(0,0,0,.28)}
div[data-testid="stMetricValue"]{color:#fff;font-weight:800}
div[data-testid="stMetricLabel"]{color:var(--muted)}
div[data-testid="stAlert"]{border-radius:12px}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden}
table{color:var(--ink)}
.result{border-radius:18px;padding:26px 30px;margin-top:16px;border:2px solid;box-shadow:0 16px 40px rgba(0,0,0,.40)}
.res-r{background:linear-gradient(180deg,rgba(220,60,60,.20),rgba(220,60,60,.08));border-color:#F05252}
.res-s{background:linear-gradient(180deg,rgba(40,180,120,.20),rgba(40,180,120,.08));border-color:#34D399}
.badge{display:inline-block;font-weight:700;letter-spacing:.6px;border-radius:999px;padding:5px 16px;color:#fff;font-size:.88rem}
.res-r .badge{background:#E04646}.res-s .badge{background:#1FA971}
.pct{font-size:3.6rem;font-weight:800;line-height:1.1;margin:10px 0 2px 0;color:#fff}
.pctlabel{color:var(--muted);font-size:.95rem}
.meter{position:relative;height:16px;border-radius:9px;margin:22px 0 6px 0;background:linear-gradient(90deg,#2E9E66 0%,#F2C14E 45%,#D64545 100%)}
.marker{position:absolute;top:-6px;width:6px;height:28px;border-radius:3px;background:#fff;box-shadow:0 0 0 2px #061021}
.tick{position:absolute;top:-4px;width:2px;height:24px;background:#061021;border-left:2px dashed #fff}
.scale{display:flex;justify-content:space-between;font-size:.8rem;color:var(--muted)}
.explain{margin-top:14px;font-size:1.02rem;color:var(--ink)}
.rel{display:inline-block;border-radius:8px;padding:2px 10px;font-weight:600;font-size:.88rem}
.rel-h{background:rgba(52,211,153,.18);color:#6EE7B7}.rel-m{background:rgba(242,193,78,.18);color:#F6D77A}.rel-l{background:rgba(240,82,82,.20);color:#FCA5A5}
.disc{background:rgba(242,193,78,.10);border-left:5px solid #F2C14E;border-radius:10px;padding:12px 18px;margin-top:18px;font-size:.92rem;color:#F3E2AE}
.demo{background:rgba(56,189,248,.10);border-left:5px solid var(--sky);border-radius:10px;padding:12px 18px;margin-top:12px;font-size:.92rem;color:#C9EAFF}
.foot{margin-top:34px;padding-top:14px;border-top:1px solid var(--line);color:var(--muted);font-size:.82rem;text-align:center}
</style>"""
st.markdown(CSS_DARK if DARK else CSS_LIGHT, unsafe_allow_html=True)
if DARK:
    st.markdown(native_css("#E8EEFB", "#FFFFFF", "#9FB2D8", "#0C1B3A", "#081631", "#20407A", "#38BDF8", "#0F2A55"), unsafe_allow_html=True)
    INK, GRID = "#E8EEFB", "#1E3A72"
else:
    st.markdown(native_css("#0B2A5B", "#0B2A5B", "#5A6F94", "#FFFFFF", "#F3F8FF", "#C9DAF2", "#2563EB", "#EAF2FF"), unsafe_allow_html=True)
    INK, GRID = "#0B2A5B", "#D5E1F5"
BAR_COLOR, LINE_COLOR = ("#38BDF8", "#FF6B6B") if DARK else ("#2563EB", "#D64545")

if "bg" not in st.session_state:
    st.session_state["bg"] = True
_sp, _bgc, _tg = st.columns([4.2, 1.5, 1.2])
if st.session_state["bg"]:
    _sp.caption("💊 Tip: click on the background to drop an antibiotic. Dotted gold rings = resistant bacteria.")
_bgc.toggle("🦠 Live background", key="bg")
_tg.toggle("🌙 Dark mode", key="dark")
inject_background(DARK, st.session_state["bg"])


st.markdown("""<div class="hero"><div><div class="eyebrow">Antimicrobial resistance · Machine learning</div><h1>🧫 Antibiotic <em>Resistance</em> Predictor</h1>
<p>Estimate the chance that a bacterial isolate will resist an antibiotic, using the gene counts found in its genome. One model, 3 bacteria groups, 25 antibiotics.</p>
<span class="pill">Based on 250,000+ laboratory tests</span><span class="pill">Research decision support</span></div>
<svg width="124" height="124" viewBox="0 0 120 120" fill="none">
<circle cx="60" cy="60" r="54" fill="rgba(56,189,248,.10)" stroke="#38BDF8" stroke-width="2.5"/>
<circle cx="60" cy="60" r="42" stroke="rgba(255,255,255,.25)" stroke-width="1.5" stroke-dasharray="3 5"/>
<path d="M38 28 C70 44 50 76 82 92" stroke="#fff" stroke-width="3" stroke-linecap="round" opacity=".85"/>
<path d="M82 28 C50 44 70 76 38 92" stroke="#38BDF8" stroke-width="3" stroke-linecap="round"/>
<g stroke="rgba(255,255,255,.55)" stroke-width="2"><line x1="46" y1="38" x2="74" y2="38"/><line x1="52" y1="52" x2="68" y2="52"/><line x1="52" y1="68" x2="68" y2="68"/><line x1="46" y1="82" x2="74" y2="82"/></g>
<circle cx="38" cy="28" r="4.5" fill="#fff"/><circle cx="82" cy="28" r="4.5" fill="#38BDF8"/><circle cx="82" cy="92" r="4.5" fill="#fff"/><circle cx="38" cy="92" r="4.5" fill="#38BDF8"/></svg></div>""",
            unsafe_allow_html=True)

# ---------------------------------------------------------------- data / model
@st.cache_resource
def load():
    """Safety checks first: dataset checksum, then library versions, then the model."""
    verify_frozen_data(H / "data")
    return load_model(H, strict=app_strict())

@st.cache_data
def load_data():
    return pd.read_csv(H / "data" / "amr_frozen.csv.gz",
                       usecols=["target_acc", "taxgroup_name", "antibiotic", "year", "country", "y"] + NUM)

try:
    model, meta = load()
except RuntimeError as err:
    st.error(f"Cannot start safely: {err}")
    st.stop()
data = load_data()
thr, tm, rng = meta["threshold"], meta["test_metrics"], meta["gene_ranges"]

LABELS = {
    "number_amr_genes": ("Resistance genes (total)", "Genes in the bacteria's genome that can make it resist antibiotics."),
    "number_core_amr_genes": ("…of which core resistance genes", "The well-established resistance genes. A part of the total, so it can never be higher than the total."),
    "number_virulence_genes": ("Virulence genes", "Genes that help the bacteria cause disease."),
    "number_stress_genes": ("Stress-response genes", "Genes that help the bacteria survive disinfectants, heavy metals, heat or acid."),
}

def typical(sp, col):
    s = data.loc[data.taxgroup_name == sp, col]
    return int(s.quantile(.05)), int(s.median()), int(s.quantile(.95))

REL_CLASS = {"High": "rel-h", "Moderate": "rel-m", "Limited": "rel-l", "Not assessed": "rel-m"}

@st.cache_data
def level_profile(sp):
    """Low / Typical / High = 10th / 50th / 90th percentile of each gene count among isolates of this bacteria."""
    s = data.loc[data.taxgroup_name == sp, ["target_acc"] + NUM].drop_duplicates("target_acc")
    out = {}
    for name, q in (("Low", .10), ("Typical", .50), ("High", .90)):
        v = {c: int(round(s[c].quantile(q))) for c in NUM}
        v["number_core_amr_genes"] = min(v["number_core_amr_genes"], v["number_amr_genes"])
        out[name] = v
    return out

def scenario_table(sp, vals):
    """Same gene profile, every antibiotic of this bacteria: shows that the model tells antibiotics apart."""
    abx = meta["valid_combinations"][sp]
    X = pd.DataFrame([{**vals, "antibiotic": x, "taxgroup_name": sp} for x in abx])[NUM + CAT]
    pr = model.predict_proba(X)[:, 1]
    rows = [{"Antibiotic": x.capitalize(), "Probability of resistance": f"{p*100:.0f}%",
             "Model says": "Resistant" if p >= thr else "Susceptible",
             "Reliability": pair_reliability(meta, sp, x)["tier"], "_p": p} for x, p in zip(abx, pr)]
    return pd.DataFrame(rows).sort_values("_p", ascending=False).drop(columns="_p").reset_index(drop=True)

def result_card(p, ab, sp, rel_info):
    resistant = p >= thr
    cls, badge = ("res-r", "LIKELY RESISTANT") if resistant else ("res-s", "LIKELY SUSCEPTIBLE")
    rel = rel_info["tier"]; relcls = REL_CLASS[rel]
    if rel_info["auc"] is not None:
        rel_note = f" (test AUC {rel_info['auc']:.2f} on {rel_info['n_test']:,} test records of this exact pair)"
    else:
        rel_note = " (this exact pair has too few test records to be assessed)"
    rec_pair = (rel_info["record"] or {}).get("recall")
    warn = ""
    if rec_pair is not None and rec_pair < 0.60:
        warn = (f'<div class="explain"><b>⚠ Low sensitivity for this pair:</b> at the decision line the model catches only '
                f'{rec_pair * 100:.0f}% of the truly resistant isolates of <b>{sp}</b> + <b>{ab}</b> in our test data. '
                f'A "susceptible" answer here is weak evidence, so confirm with laboratory testing.</div>')
    if resistant:
        msg = (f"This isolate's gene profile looks like isolates that <b>did not respond to {ab}</b> in laboratory tests. "
               f"Treat {ab} as a doubtful choice until a laboratory susceptibility test confirms it.")
    else:
        msg = (f"This isolate's gene profile looks like isolates that <b>responded to {ab}</b> in laboratory tests. "
               f"This lowers the concern but does <b>not</b> rule out resistance.")
    pc = min(max(p, 0.0), 1.0) * 100
    return f"""<div class="result {cls}"><span class="badge">{badge}</span>
<div class="pct">{pc:.0f}%</div><div class="pctlabel">estimated probability of resistance to <b>{ab}</b> · in our data about {pc:.0f} of 100 isolates with a similar profile were resistant</div>
<div class="meter"><div class="tick" style="left:{thr*100:.1f}%"></div><div class="marker" style="left:calc({pc:.1f}% - 3px)"></div></div>
<div class="scale"><span>0% · susceptible</span><span>dashed line = decision line at {thr*100:.0f}%</span><span>100% · resistant</span></div>
<div class="explain">{msg}</div>{warn}
<div class="explain">Reliability of this prediction for {sp} + {ab}: <span class="rel {relcls}">{rel}</span>{rel_note}</div></div>"""

t1, t2, t3, t4 = st.tabs(["🔬 Predict", "📖 User guide", "📊 Explore the data", "ℹ️ About the model"])

# ================================================================= PREDICT
with t1:
    with st.container(border=True):
        st.markdown('<div class="step"><span>1</span>Choose the bacteria and the antibiotic</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        sp = c1.selectbox("Bacteria (species group)", sorted(meta["valid_combinations"]))
        ab = c2.selectbox("Antibiotic", meta["valid_combinations"][sp], format_func=lambda s: s.capitalize())

    with st.container(border=True):
        st.markdown('<div class="step"><span>2</span>Enter the 4 gene counts of the isolate</div>', unsafe_allow_html=True)
        mode = st.radio("Where do the numbers come from?",
                        ["Try an example isolate from the dataset", "I have the numbers (type them in)", "I don't know the numbers (pick a level)"], horizontal=True,
                        help="Not sure where to get the numbers? Open the 'User guide' tab.")
        start = {c: typical(sp, c)[1] for c in NUM}
        src_id, lab = "manual", None
        if mode.startswith("Try"):
            pool = data[(data.taxgroup_name == sp) & (data.antibiotic == ab)]
            acc = st.text_input("Look up an isolate by accession (optional) - for example PDT000838015.1", "")
            chosen = None
            if acc.strip():
                hit = pool[pool.target_acc == acc.strip()]
                if len(hit): chosen = hit.iloc[0]
                else: st.warning("This accession is not in the data for the selected bacteria and antibiotic. Showing typical values instead.")
            else:
                ids = pool.target_acc.drop_duplicates()
                ids = ids.sample(min(200, len(ids)), random_state=7).tolist()
                pick = st.selectbox("Pick an example isolate (random sample of 200)", ids)
                chosen = pool[pool.target_acc == pick].iloc[0]
            if chosen is not None:
                start = {c: int(chosen[c]) for c in NUM}; lab = int(chosen["y"]); src_id = str(chosen["target_acc"])
        scenario = mode.startswith("I don't")
        if scenario:
            level = st.radio("How many resistance genes does the isolate carry?", ["Low", "Typical", "High"], index=1, horizontal=True,
                             help="Low = like the 10% of isolates of this bacteria with the fewest genes, Typical = the median, High = like the 10% with the most.")
            start = level_profile(sp)[level]; src_id = f"level-{level}"
            st.caption("This is a **scenario**, not a real isolate: the numbers below are filled from the bacteria's typical Low / Typical / High profile. You can still edit them.")
        cols = st.columns(4); vals = {}
        for ui, c in zip(cols, NUM):
            top = max(rng[c][2] * 2, 50)
            vals[c] = ui.number_input(LABELS[c][0], min_value=0, max_value=top, value=min(start[c], top), step=1,
                                      key=f"{c}|{src_id}|{sp}", help=LABELS[c][1])
            lo, med, hi95 = typical(sp, c)
            ui.caption(f"Typical for this bacteria: {lo}-{hi95} (median {med})")

    problems = validate_inputs(vals, rng)
    bad = bool(problems)
    for msg_ in problems:
        st.error(f"Please correct the numbers: {msg_}.")
    go = st.button("Predict resistance", type="primary", disabled=bad)

    if go:
        row = pd.DataFrame([{**vals, "antibiotic": ab, "taxgroup_name": sp}])[NUM + CAT]
        p = float(model.predict_proba(row)[0, 1])
        st.markdown(result_card(p, ab, sp, pair_reliability(meta, sp, ab)), unsafe_allow_html=True)
        if lab is not None:
            st.markdown(f'<div class="demo"><b>Demo check:</b> the laboratory result recorded for this isolate is <b>{"RESISTANT" if lab else "SUSCEPTIBLE"}</b>. '
                        f'This isolate was part of the data used to build the model, so this is a demonstration, not a fair accuracy test.</div>', unsafe_allow_html=True)
        if any(vals[c] > rng[c][2] for c in NUM):
            st.warning("One of the numbers is higher than anything seen when the model was built. The prediction is less reliable.")
    if scenario and not bad:
        with st.container(border=True):
            st.markdown(f"**Same profile, every antibiotic for {sp}**")
            st.caption("The same gene counts give very different risks for different antibiotics: the model tells antibiotics apart, it does not just say 'strong' or 'weak' bacteria.")
            st.table(scenario_table(sp, vals))
    st.markdown('<div class="disc">⚠️ Research and teaching tool. It estimates a probability from gene counts and <b>never replaces laboratory susceptibility testing</b> or clinical judgement.</div>', unsafe_allow_html=True)

# ================================================================= GUIDE
with t2:
    lang = st.radio("Language / اللغة", ["English", "العربية"], horizontal=True)
    if lang == "English":
        st.markdown("""
### What does this tool do?
When bacteria cause an infection, the laboratory tests which antibiotics still work. That test takes days. This tool gives an **early estimate** of whether the bacteria will **resist** a chosen antibiotic, based on the **genes found in its genome**.

### The 4 numbers: what they are, in plain words
| Number | Plain meaning |
|---|---|
| **Resistance genes (total)** | How many genes were found that can make the bacteria resist antibiotics |
| **Core resistance genes** | How many of those are the well-established, most important ones (never more than the total) |
| **Virulence genes** | Genes that help the bacteria cause disease |
| **Stress-response genes** | Genes that help it survive disinfectants, metals, heat or acid |

### Where do I get these numbers?
You do **not** need to count anything by hand if you only want to explore the tool.
1. **Just exploring or learning:** choose *Try an example isolate from the dataset*. The numbers are filled in for you from real isolates, and the app shows the real laboratory result next to the prediction.
2. **You have a bacterial genome that was already analysed:** the numbers come from a *genome annotation* report listing the resistance, virulence and stress genes found. NCBI's free tool **AMRFinderPlus** produces this report, and **NCBI Pathogen Detection** lists the genes for public isolates. Count how many genes of each type are listed. **If you are not sure how to count, ask the person who ran the sequencing or the bioinformatics analysis.**
3. **You have no genome data at all:** this tool cannot be used for that isolate. It needs genome-based numbers.
4. **You don't know the numbers but want to understand the model:** choose *I don't know the numbers (pick a level)*. Pick Low, Typical or High and the app fills in typical values for that bacteria and shows how every antibiotic would score. It is a **scenario** to learn how the model behaves, not a result for a real isolate.

### How to use the Predict tab
1. Choose the bacteria group and the antibiotic.
2. Choose an example isolate **or** type the 4 numbers.
3. Press **Predict resistance**.

### How to read the result
- **Percentage:** the estimated probability of resistance. In our data, about that many isolates with a similar profile were resistant.
- **Colour:** red means *likely resistant* (above the decision line), green means *likely susceptible*.
- **Decision line:** it is placed so that the tool catches about 80% of the truly resistant isolates, because missing resistance is the more costly mistake.
- **Reliability:** *High / Moderate / Limited* tells you how well the model works for that antibiotic. Antibiotics such as amikacin, imipenem, ertapenem or piperacillin-tazobactam are *Limited*, because resistance to them is rare in the data.

### Important limits
- Most data come from the **USA and Canada** (patients, farm animals and food). Results may differ elsewhere.
- Only **3 bacteria groups** and **25 antibiotics** are covered.
- A "susceptible" answer does **not** prove the antibiotic will work. Always confirm with laboratory testing.

### Short glossary
**Resistant:** the antibiotic does not stop the bacteria. **Susceptible:** the antibiotic works. **Genome:** all the genetic material of the bacteria. **Isolate:** one bacterial sample grown in the laboratory.
""")
    else:
        st.markdown("""<div dir="rtl" style="text-align:right;line-height:1.9">
<h3>الأداة دي بتعمل إيه؟</h3>
<p>لما بكتيريا تسبب عدوى، المعمل بيختبر أي المضادات الحيوية لسه شغالة عليها، والاختبار بياخد أيام. الأداة دي بتدّي <b>تقدير مبدئي</b> إذا كانت البكتيريا هتقاوم مضاد معين، بناءً على <b>الجينات الموجودة في الجينوم بتاعها</b>.</p>
<h3>الأرقام الأربعة: يعني إيه كل واحد؟</h3>
<ul>
<li><b>جينات المقاومة (الإجمالي):</b> عدد الجينات اللي تخلّي البكتيريا تقاوم المضادات.</li>
<li><b>جينات المقاومة الأساسية (Core):</b> عدد الجينات الأهم والمعروفة كويس من الإجمالي دي. ومستحيل يزيد عن الإجمالي.</li>
<li><b>جينات الضراوة:</b> جينات بتساعد البكتيريا تسبب المرض.</li>
<li><b>جينات الإجهاد:</b> جينات بتساعدها تعيش في وجود المطهرات أو المعادن أو الحرارة أو الحموضة.</li>
</ul>
<h3>أجيب الأرقام دي منين؟</h3>
<p>لو بتجرّب الأداة بس، <b>مش محتاج تعدّ أي حاجة بإيدك.</b></p>
<ol>
<li><b>للتجربة والتعلّم:</b> اختار <i>Try an example isolate from the dataset</i>. الأرقام بتتملى لوحدها من عزلات حقيقية، والتطبيق بيعرض كمان النتيجة الحقيقية من المعمل جنب التوقع.</li>
<li><b>لو عندك جينوم بكتيريا اتحلل قبل كده:</b> الأرقام بتيجي من تقرير تحليل الجينوم اللي بيسرد جينات المقاومة والضراوة والإجهاد. أداة <b>AMRFinderPlus</b> المجانية من NCBI بتطلّع التقرير ده، وموقع <b>NCBI Pathogen Detection</b> بيعرض الجينات للعزلات العامة. عدّ عدد الجينات من كل نوع. <b>ولو مش متأكدة من طريقة العدّ، اسأل اللي عمل التسلسل الجيني أو التحليل.</b></li>
<li><b>لو معندكش بيانات جينوم خالص:</b> الأداة مش هتنفع للعزلة دي، لأنها محتاج أرقام من الجينوم.</li>
<li><b>لو مش عارف الأرقام وعايز تفهم الموديل:</b> اختار <i>I don't know the numbers (pick a level)</i> وبعدها Low أو Typical أو High. التطبيق بيملا أرقام نموذجية للبكتيريا دي وبيعرض نتيجة كل المضادات. ده <b>سيناريو</b> للفهم، مش نتيجة لعينة حقيقية.</li>
</ol>
<h3>إزاي أستخدم تاب Predict؟</h3>
<ol><li>اختار نوع البكتيريا والمضاد.</li><li>اختار عزلة نموذجية <b>أو</b> اكتب الأرقام الأربعة.</li><li>اضغط <b>Predict resistance</b>.</li></ol>
<h3>إزاي أقرا النتيجة؟</h3>
<ul>
<li><b>النسبة:</b> احتمال المقاومة. في بياناتنا، تقريباً بنفس النسبة دي من العزلات المشابهة كانت مقاومة.</li>
<li><b>اللون:</b> الأحمر = غالباً مقاومة (فوق الخط الفاصل)، والأخضر = غالباً حساسة.</li>
<li><b>الخط الفاصل:</b> متحدد عشان الأداة تلقط حوالي 80% من العزلات المقاومة فعلاً، لأن تفويت المقاومة أخطر من الإنذار الزيادة.</li>
<li><b>الموثوقية (High / Moderate / Limited):</b> بتقولك الموديل كويس قد إيه مع المضاد ده. مضادات زي amikacin وimipenem وertapenem وpiperacillin-tazobactam موثوقيتها <i>Limited</i> لأن مقاومتها نادرة في الداتا.</li>
</ul>
<h3>حدود مهمة</h3>
<ul>
<li>معظم البيانات من <b>أمريكا وكندا</b> (مرضى وحيوانات مزارع وأغذية)، فالنتايج ممكن تختلف في أماكن تانية.</li>
<li>الأداة بتغطي <b>3 مجموعات بكتيريا</b> و<b>25 مضاد</b> بس.</li>
<li>نتيجة "حساسة" <b>مش دليل</b> إن المضاد هيشتغل. لازم دايماً تتأكد بالاختبار المعملي.</li>
</ul>
<h3>مصطلحات سريعة</h3>
<p><b>Resistant (مقاومة):</b> المضاد مش بيوقّف البكتيريا. <b>Susceptible (حساسة):</b> المضاد شغّال. <b>الجينوم:</b> كل المادة الوراثية للبكتيريا. <b>العزلة (Isolate):</b> عينة بكتيريا واحدة اتزرعت في المعمل.</p>
</div>""", unsafe_allow_html=True)

# ================================================================= EXPLORE
with t3:
    sp2 = st.selectbox("Bacteria", sorted(data.taxgroup_name.unique()), key="sp2")
    s = data[data.taxgroup_name == sp2]
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            st.subheader("Resistance rate per antibiotic")
            st.caption("Share of laboratory tests that found resistance")
            hbar(s.groupby("antibiotic").y.mean().sort_values(), BAR_COLOR, INK, GRID)
    with b:
        with st.container(border=True):
            st.subheader("Resistance rate over the years")
            yr = s.dropna(subset=["year"]); yr = yr[yr.year >= 2010]
            yline(yr.groupby("year").y.mean(), LINE_COLOR, INK, GRID)
    with st.container(border=True):
        st.subheader("Top countries in the data")
        _ct = s.groupby("country").y.agg(tests="size", resistant_rate="mean").sort_values("tests", ascending=False).head(10)
        _ct["resistant_rate"] = (_ct["resistant_rate"] * 100).round(1).astype(str) + "%"
        st.table(_ct)

# ================================================================= ABOUT
with t4:
    st.write(f"**Model:** {meta['model']}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ROC-AUC (test)", tm["ROC_AUC"]); m2.metric("Average precision", tm["AP"], f"chance {tm['chance_AP']}", delta_color="off")
    m3.metric("Recall (resistant caught)", tm["recall"]); m4.metric("Precision", tm["precision"])
    with st.container(border=True):
        st.write("**Honest check: new studies and newer years** (harder than a random split)")
        _rob = pd.DataFrame(meta["robust_metrics"]).set_index(["Validation", "Variant"]).T
        _rob.columns = [" ".join(str(x) for x in c) for c in _rob.columns]
        st.table(_rob)
    with st.container(border=True):
        st.write("**Test metrics for every bacteria + antibiotic pair** (*Not Assessed* = too few test records or one class only)")
        _pm = pd.DataFrame(meta["pair_metrics_test"]).drop(columns=["FP", "FN", "brier"])
        _pm = _pm.sort_values(["status", "ROC_AUC"], ascending=[True, False])
        st.table(_pm.reset_index(drop=True))
    st.info(meta["scope_note"])
    st.caption(f"Data: {meta['data']['rows']:,} rows · frozen SHA-256 {meta['data']['frozen_sha256'][:16]}… · built with scikit-learn {meta['versions']['scikit-learn']}")

st.markdown('<div class="foot">Antibiotic Resistance Predictor · research and teaching tool · does not replace laboratory susceptibility testing</div>', unsafe_allow_html=True)
