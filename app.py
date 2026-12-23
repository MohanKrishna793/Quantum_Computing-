"""
Quantum Random Number Generator - Research Dashboard
====================================================
Quantum measurement-based randomness analysis using the Qiskit Aer simulator.

Pipeline:
    1 qubit -> Hadamard gate -> measurement -> n shots -> bit string
    -> 8-bit groups -> decimal numbers (0-255)
    -> Shannon entropy, chi-square test, Wald-Wolfowitz runs test

Run locally: streamlit run app.py
"""

import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from scipy.stats import chisquare, norm

# Page configuration
st.set_page_config(
    page_title="Quantum Random Number Generator",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Palette (also used by the Plotly charts)
CYAN = "#22d3ee"
BLUE = "#3b82f6"
PURPLE = "#8b5cf6"
INK = "#e6edf8"
MUTED = "#8fa3c0"

# Styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700&family=Manrope:wght@400;500;600;700&display=swap');

:root{
  --bg:#050a18; --panel:rgba(14,22,44,.62); --edge:rgba(96,165,250,.18);
  --ink:#e6edf8; --muted:#8fa3c0;
  --cyan:#22d3ee; --blue:#3b82f6; --purple:#8b5cf6;
  --ok:#34d399; --warn:#fbbf24; --neutral:#60a5fa;
}
html, body, [class*="css"], .stApp { font-family:'Manrope', system-ui, sans-serif; color:var(--ink); }
h1,h2,h3,h4,.qh,.qm-v { font-family:'Sora','Manrope',sans-serif; }

.stApp{
  background:
    radial-gradient(900px 500px at 12% -10%, rgba(59,130,246,.20), transparent 60%),
    radial-gradient(800px 480px at 95% 0%, rgba(139,92,246,.16), transparent 60%),
    radial-gradient(700px 500px at 50% 110%, rgba(34,211,238,.08), transparent 60%),
    var(--bg);
}
#MainMenu, footer, header[data-testid="stHeader"]{ visibility:hidden; height:0; }
.block-container{ max-width:1200px; padding-top:1.6rem; padding-bottom:3rem; }

.hero{
  display:flex; gap:1.4rem; align-items:center; justify-content:space-between; flex-wrap:wrap;
  padding:1.6rem 1.8rem; border-radius:20px;
  background:linear-gradient(135deg, rgba(20,32,64,.75), rgba(12,18,38,.65));
  border:1px solid var(--edge);
  box-shadow:0 0 0 1px rgba(34,211,238,.05), 0 20px 60px rgba(2,6,23,.55), inset 0 1px 0 rgba(255,255,255,.05);
  backdrop-filter:blur(16px);
}
.hero-l{ display:flex; gap:1.1rem; align-items:center; min-width:260px; flex:1 1 480px; }
.hero-title{ 
  margin:0; font-weight:700; letter-spacing:.04em; line-height:1.15;
  font-size:clamp(1.35rem, 2.6vw, 2.1rem);
  background:linear-gradient(90deg,#e6edf8 0%, #93c5fd 55%, #c4b5fd 100%);
  -webkit-background-clip:text; background-clip:text; color:transparent;
}
.hero-sub{ margin:.35rem 0 .6rem; color:var(--cyan); font-weight:600; font-size:1rem; }
.hero-desc{ margin:0; color:var(--muted); font-size:.93rem; line-height:1.6; max-width:62ch; }
.pill{
  display:inline-flex; align-items:center; gap:.55rem; padding:.45rem .9rem; border-radius:999px;
  font-size:.82rem; font-weight:600; border:1px solid var(--edge); background:rgba(8,14,30,.7);
}
.dot{ width:9px; height:9px; border-radius:50%; background:var(--ok); box-shadow:0 0 0 0 rgba(52,211,153,.6); animation:pulse 2.4s infinite; }
.dot.off{ background:#f87171; animation:none; }
@keyframes pulse{ 70%{ box-shadow:0 0 0 9px rgba(52,211,153,0);} 100%{ box-shadow:0 0 0 0 rgba(52,211,153,0);} }

.sec { margin:2.3rem 0 .9rem; }
.sec h2 { margin:0; font-size:1.25rem; font-weight:600; color:var(--ink); }
.sec p { margin:.25rem 0 0; color:var(--muted); font-size:.9rem; }

[data-testid="stVerticalBlockBorderWrapper"]{
  background:var(--panel); border:1px solid var(--edge) !important; border-radius:16px;
  backdrop-filter:blur(14px); box-shadow:0 10px 36px rgba(2,6,23,.45), inset 0 1px 0 rgba(255,255,255,.04);
}

.qgrid{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; }
.qm{
  position:relative; padding:1.1rem 1.15rem 1rem; border-radius:16px; overflow:hidden;
  background:var(--panel); border:1px solid var(--edge); backdrop-filter:blur(14px);
  box-shadow:0 10px 30px rgba(2,6,23,.4);
}
.qm::before{ content:""; position:absolute; left:0; top:0; bottom:0; width:3px; background:var(--accent,var(--neutral)); }
.qm.ok{ --accent:var(--ok);} .qm.warn{ --accent:var(--warn);} .qm.neutral{ --accent:var(--neutral);} .qm.violet{ --accent:var(--purple);} .qm.cyan{ --accent:var(--cyan);}
.qm-l{ color:var(--muted); font-size:.82rem; font-weight:600; }
.qm-v{ font-size:1.85rem; font-weight:600; margin:.3rem 0 .15rem; color:var(--ink); }
.qm-n{ font-size:.8rem; color:var(--muted); }

.ac{
  height:100%; padding:1.25rem 1.3rem; border-radius:16px;
  background:var(--panel); border:1px solid var(--edge); backdrop-filter:blur(14px);
  box-shadow:0 10px 30px rgba(2,6,23,.4);
}
.ac-top{ display:flex; justify-content:space-between; align-items:center; gap:.6rem; margin-bottom:.9rem; flex-wrap:wrap; }
.ac-top h3{ margin:0; font-size:1.02rem; font-weight:600; }
.badge{ font-size:.74rem; font-weight:700; padding:.25rem .65rem; border-radius:8px; border:1px solid; }
.badge.ok{ color:var(--ok); border-color:rgba(52,211,153,.4); background:rgba(52,211,153,.1);}
.badge.warn{ color:var(--warn); border-color:rgba(251,191,36,.4); background:rgba(251,191,36,.1);}
.badge.neutral{ color:var(--neutral); border-color:rgba(96,165,250,.4); background:rgba(96,165,250,.1);}
.row{ display:flex; justify-content:space-between; gap:1rem; padding:.5rem 0; border-bottom:1px dashed rgba(143,163,192,.18); font-size:.92rem; }
.row span:first-child{ color:var(--muted); }
.row span:last-child{ font-family:'Sora',sans-serif; font-weight:500; text-align:right; }
.interp{ margin-top:.95rem; font-size:.9rem; line-height:1.55; color:var(--ink); padding:.7rem .85rem; border-radius:10px; background:rgba(8,14,30,.55); border:1px solid rgba(96,165,250,.12); }
.bar{ height:6px; border-radius:6px; background:rgba(143,163,192,.18); margin-top:.9rem; overflow:hidden; }
.bar > i{ display:block; height:100%; background:linear-gradient(90deg,var(--cyan),var(--purple)); border-radius:6px; }

.tc{ height:100%; padding:1.1rem 1.2rem; border-radius:16px; background:var(--panel); border:1px solid var(--edge); backdrop-filter:blur(14px); }
.tc h4{ margin:0 0 .45rem; font-size:.98rem; font-weight:600; color:var(--cyan); }
.tc p{ margin:0; font-size:.9rem; line-height:1.62; color:var(--muted); }
.notice{ margin-top:14px; padding:1rem 1.2rem; border-radius:14px; background:rgba(251,191,36,.07); border:1px solid rgba(251,191,36,.35); font-size:.9rem; line-height:1.6; }
.empty{ padding:1.1rem 1.3rem; border-radius:14px; border:1px dashed var(--edge); color:var(--muted); font-size:.93rem; background:rgba(8,14,30,.4); }

.stButton > button, .stDownloadButton > button{
  border-radius:12px; font-weight:700; font-family:'Sora',sans-serif; padding:.75rem 1.4rem; width:100%;
  border:1px solid rgba(96,165,250,.35); transition:transform .15s ease, box-shadow .2s ease;
}
.stButton > button[kind="primary"]{
  color:#04101f; border:none;
  background:linear-gradient(90deg,#22d3ee,#3b82f6 55%,#8b5cf6);
  box-shadow:0 8px 28px rgba(59,130,246,.35);
}
.stButton > button[kind="primary"]:hover{ transform:translateY(-1px); box-shadow:0 12px 34px rgba(59,130,246,.5); }
.stDownloadButton > button{ background:rgba(14,22,44,.8); color:var(--ink); }
.stDownloadButton > button:hover{ border-color:var(--cyan); color:var(--cyan); }
[data-testid="stSelectbox"] label p, [data-testid="stExpander"] summary p{ color:var(--muted); font-weight:600; }
[data-testid="stExpander"]{ border:1px solid var(--edge); border-radius:14px; background:var(--panel); }

.foot{ margin-top:3rem; padding:1.2rem 0 .4rem; text-align:center; color:var(--muted); font-size:.85rem; border-top:1px solid var(--edge); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# Quantum generation functions
def build_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    return qc

def generate_random_bits(n: int) -> str:
    simulator = AerSimulator()
    result = simulator.run(build_circuit(), shots=n, memory=True).result()
    bits = "".join(result.get_memory())
    return bits[:n]

def calculate_entropy(bits: str) -> float:
    if len(bits) == 0:
        return 0.0
    p0 = bits.count("0") / len(bits)
    p1 = bits.count("1") / len(bits)
    entropy = 0.0
    for p in [p0, p1]:
        if p > 0:
            entropy -= p * np.log2(p)
    return entropy

def calculate_runs(bits: str):
    n0 = bits.count("0")
    n1 = bits.count("1")
    n = n0 + n1
    runs = (1 + sum(bits[i] != bits[i - 1] for i in range(1, len(bits)))) if n else 0
    if n0 == 0 or n1 == 0 or n < 3:
        return runs, float("nan"), float("nan"), float("nan")
    expected = 1 + (2 * n0 * n1) / n
    variance = (2 * n0 * n1 * (2 * n0 * n1 - n0 - n1)) / ((n**2) * (n - 1))
    if variance <= 0:
        return runs, expected, float("nan"), float("nan")
    z = (runs - expected) / np.sqrt(variance)
    p_value = 2 * norm.sf(abs(z))
    return runs, expected, z, p_value

def run_analysis(n_bits: int) -> dict:
    started = time.perf_counter()
    bits = generate_random_bits(n_bits)
    usable_bits = len(bits) // 8 * 8
    numbers = [int(bits[i:i + 8], 2) for i in range(0, usable_bits, 8)]
    entropy = calculate_entropy(bits)
    zeros, ones = bits.count("0"), bits.count("1")
    chi_stat, chi_p = chisquare([zeros, ones]) if (zeros + ones) > 0 else (float("nan"), float("nan"))
    runs, expected, z, runs_p = calculate_runs(bits)
    return {
        "requested_bits": n_bits,
        "bits": bits,
        "numbers": numbers,
        "entropy": entropy,
        "zeros": zeros,
        "ones": ones,
        "chi_stat": float(chi_stat),
        "chi_p": float(chi_p),
        "runs": runs,
        "expected": expected,
        "z": float(z),
        "runs_p": float(runs_p),
        "elapsed": time.perf_counter() - started,
    }

@st.cache_resource(show_spinner=False)
def simulator_available() -> bool:
    try:
        AerSimulator()
        return True
    except Exception:
        return False

# Presentation Helpers
def fmt(x, digits=5) -> str:
    try:
        if x is None or np.isnan(x):
            return "N/A"
    except TypeError:
        return str(x)
    return f"{x:.{digits}f}"

def entropy_view(h):
    if h > 0.99:
        return "ok", "Close to ideal", "The 0/1 distribution is very close to uniform."
    return "warn", "Needs investigation", "Entropy is below 0.99."

def pvalue_view(p, good, bad, good_text, bad_text):
    if p is None or np.isnan(p):
        return "neutral", "Not available", "This test is undefined for the current sample."
    if p > 0.05:
        return "ok", good, good_text
    return "warn", bad, bad_text

def section(title: str, sub: str = ""):
    sub_html = f"<p>{sub}</p>" if sub else ""
    st.markdown(f'<div class="sec"><h2>{title}</h2>{sub_html}</div>', unsafe_allow_html=True)

def metric_card(label, value, note, tone):
    return f'<div class="qm {tone}"><div class="qm-l">{label}</div><div class="qm-v">{value}</div><div class="qm-n">{note}</div></div>'

def analysis_card(title, tone, badge, rows, interp, extra=""):
    rows_html = "".join(f'<div class="row"><span>{k}</span><span>{v}</span></div>' for k, v in rows)
    return (
        f'<div class="ac"><div class="ac-top"><h3>{title}</h3><span class="badge {tone}">{badge}</span></div>'
        f'{rows_html}{extra}<div class="interp">{interp}</div></div>'
    )

def show_df(df, **kwargs):
    st.dataframe(df, use_container_width=True, **kwargs)

def show_plot(fig):
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

def style_fig(fig, title, x_title, y_title, height=340):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK, family="Sora, sans-serif"), x=0.0),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, family="Manrope, sans-serif"),
        xaxis=dict(title=x_title, gridcolor="rgba(143,163,192,.10)", zeroline=False),
        yaxis=dict(title=y_title, gridcolor="rgba(143,163,192,.14)", zeroline=False),
        showlegend=False,
        bargap=0.18,
    )
    return fig

# Dashboard Layout Setup
LOGO = (
    '<svg viewBox="0 0 48 48" width="56" height="56" aria-hidden="true">'
    '<defs><linearGradient id="qg" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#22d3ee"/><stop offset="1" stop-color="#8b5cf6"/></linearGradient></defs>'
    '<g fill="none" stroke="url(#qg)" stroke-width="1.6">'
    '<ellipse cx="24" cy="24" rx="20" ry="8"/>'
    '<ellipse cx="24" cy="24" rx="20" ry="8" transform="rotate(60 24 24)"/>'
    '<ellipse cx="24" cy="24" rx="20" ry="8" transform="rotate(120 24 24)"/></g>'
    '<circle cx="24" cy="24" r="3.4" fill="url(#qg)"/></svg>'
)

online = simulator_available()
status_html = (
    '<span class="pill"><span class="dot"></span>Qiskit Aer simulator online</span>'
    if online
    else '<span class="pill"><span class="dot off"></span>Simulator offline</span>'
)

st.markdown(
    f"""<div class="hero">
<div class="hero-l">{LOGO}<div>
<h1 class="hero-title">QUANTUM RANDOM NUMBER GENERATOR</h1>
<div class="hero-sub">Quantum Measurement-Based Randomness Analysis</div>
<p class="hero-desc">A single qubit is put into superposition with a Hadamard gate and measured thousands of times. 
All outcomes are tested against strict statistical standards.</p>
</div></div>
<div>{status_html}</div>
</div>""",
    unsafe_allow_html=True,
)

section("Generate", "Choose how many bits to measure, then run the circuit.")

if "result" not in st.session_state:
    st.session_state["result"] = None

with st.container(border=True):
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        num_bits = st.selectbox("Number of random bits", [1000, 2000, 5000, 10000], index=0)
        generate = st.button("Generate Random Numbers", type="primary", disabled=not online)
    with right:
        slot = st.container()

if generate:
    with st.status("Running quantum circuit...", expanded=True) as status:
        try:
            result = run_analysis(num_bits)
            st.session_state["result"] = result
            status.update(label="Generation complete", state="complete", expanded=False)
        except Exception as exc:
            st.session_state["result"] = None
            status.update(label="Generation failed", state="error", expanded=True)
            st.error(f"The simulation could not be completed: {exc}")

res = st.session_state["result"]

with slot:
    if res is None:
        st.markdown(
            '<div class="empty">No data yet. Select <b>Generate Random Numbers</b> to run the circuit and open the analysis.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="qgrid">'
            + metric_card("Total generated bits", f"{len(res['bits']):,}", f"Simulated in {res['elapsed']:.2f} s", "cyan")
            + metric_card("Total decimal numbers", f"{len(res['numbers']):,}", "8 bits per number", "violet")
            + metric_card("Status", "Completed", "Results ready", "ok")
            + "</div>",
            unsafe_allow_html=True,
        )

if res is not None:
    bits, numbers = res["bits"], res["numbers"]
    entropy, zeros, ones = res["entropy"], res["zeros"], res["ones"]
    chi_stat, chi_p = res["chi_stat"], res["chi_p"]
    runs, expected, z, runs_p = res["runs"], res["expected"], res["z"], res["runs_p"]

    e_tone, e_badge, e_text = entropy_view(entropy)
    c_tone, c_badge, c_text = pvalue_view(chi_p, "Passed", "Failed", "No significant imbalance detected.", "Potential imbalance detected.")
    r_tone, r_badge, r_text = pvalue_view(runs_p, "Passed", "Failed", "No pattern abnormalities detected.", "Pattern abnormalities detected.")

    section("Statistics Overview", "Headline results for the latest run.")
    st.markdown(
        '<div class="qgrid">'
        + metric_card("Shannon entropy", fmt(entropy), "Ideal value: 1.00000", e_tone)
        + metric_card("Chi-square p-value", fmt(chi_p), "Pass threshold: p > 0.05", c_tone)
        + metric_card("Runs test p-value", fmt(runs_p), "Pass threshold: p > 0.05", r_tone)
        + "</div>",
        unsafe_allow_html=True,
    )

    section("Visualisation", "Statistical visualization of the outputs.")
    with st.container(border=True):
        fig = go.Figure(go.Bar(
            x=["0", "1"], y=[zeros, ones], marker_color=[CYAN, PURPLE],
            text=[f"{zeros:,}", f"{ones:,}"], textposition="outside", textfont=dict(color=INK),
        ))
        style_fig(fig, "Quantum Bit Distribution", "Measured Bit Value", "Frequency")
        show_plot(fig)

    section("Generated Data", "The generated integers from the bitstream.")
    table = pd.DataFrame({
        "Index": np.arange(1, len(numbers) + 1),
        "Decimal": numbers,
        "Binary (8-bit)": [format(n, "08b") for n in numbers],
    })
    show_df(table.head(50))

    st.download_button(
        "Download CSV",
        pd.DataFrame({"Random Number": numbers}).to_csv(index=False),
        file_name="quantum_random_numbers.csv",
        mime="text/csv",
    )
"""
