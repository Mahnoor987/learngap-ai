"""Look and feel: one place for colours and styling. Call apply() once near the top of app.py."""
from __future__ import annotations

import streamlit as st

# Palette: soft canvas (60%), aubergine structure and type (30%), green and blue accents (10%).
NAVY = "#3F0E40"      # aubergine: sidebar, headings
DEEP = "#350D36"
HOVER = "#522653"
INDIGO = "#1264A3"    # link blue: links, focus, active tab
ACCENT = "#007A5A"    # green: primary buttons, progress
MINT = "#007A5A"
BG = "#F8F9FB"        # canvas
CARD = "#FCFCFD"      # surface
SUBTLE = "#EEF0F5"
LINE = "#DDE1EA"
TEXT = "#1D1C1D"
MUTED = "#5E5D60"
SIDE_TEXT = "#F4EDE4"
SIDE_MUTED = "#CFC3CF"

CSS = f"""
<style>
html, body, [class*="css"] {{ font-feature-settings: "cv02","cv03","cv04","cv11"; }}
.block-container {{ padding-top: 2.2rem; max-width: 1280px; }}

/* headings */
h1 {{ color: {NAVY}; font-weight: 750; letter-spacing: -0.02em; }}
h2, h3, h4 {{ color: {NAVY}; font-weight: 650; letter-spacing: -0.01em; }}

/* sidebar */
[data-testid="stSidebar"] {{ background: {NAVY}; border-right: none; }}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] div {{ color: {SIDE_TEXT}; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"], [data-testid="stSidebar"] small {{ color: {SIDE_MUTED}; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 8px 12px; border-radius: 10px; transition: background .15s; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: {HOVER}; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: {INDIGO}; font-weight: 650; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {{ color: #FFFFFF !important; }}
[data-testid="stSidebar"] [data-testid="stAlert"] {{ border-radius: 12px; }}
[data-testid="stSidebar"] [data-testid="stAlert"] * {{ color: {TEXT} !important; }}

[data-testid="stSidebar"] .stButton > button, [data-testid="stSidebar"] .stButton > button * {{ color: {NAVY} !important; }}

/* metric cards */
[data-testid="stMetric"] {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 16px; padding: 16px 20px;
  box-shadow: 0 1px 2px rgba(20,27,58,.04), 0 4px 14px rgba(20,27,58,.04); }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-weight: 600; font-size: .85rem; }}
[data-testid="stMetricValue"] {{ color: {NAVY}; font-weight: 750; }}

/* buttons */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
  border-radius: 10px; font-weight: 600; border: 1px solid {LINE}; background: {CARD}; color: {NAVY};
  transition: all .15s; box-shadow: 0 1px 1px rgba(20,27,58,.04); }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {INDIGO}; color: {INDIGO}; transform: translateY(-1px); }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
  background: {ACCENT}; color: #fff; border: none; box-shadow: 0 4px 12px rgba(0,122,90,.25); }}
.stButton > button[kind="primary"]:hover {{ color: #fff; background: #006B4F; }}

/* tabs */
[data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid {LINE}; }}
[data-baseweb="tab"] {{ border-radius: 10px 10px 0 0; padding: 8px 16px; font-weight: 600; color: {MUTED}; }}
[data-baseweb="tab"][aria-selected="true"] {{ color: {INDIGO}; }}
[data-baseweb="tab-highlight"] {{ background-color: {INDIGO}; height: 3px; border-radius: 3px; }}

/* containers */
[data-testid="stExpander"] {{ border: 1px solid {LINE}; border-radius: 14px; background: {CARD}; overflow: hidden; }}
[data-testid="stExpander"] summary {{ font-weight: 600; color: {NAVY}; }}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {{ border: 1px solid {LINE}; border-radius: 12px; overflow: hidden; }}
[data-testid="stAlert"] {{ border-radius: 12px; }}
[data-testid="stChatMessage"] {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; }}
input, textarea, [data-baseweb="select"] > div {{ border-radius: 10px !important; }}
[data-testid="stProgress"] > div > div > div {{ background-color: {ACCENT}; }}
hr {{ border-color: {LINE}; }}
#MainMenu, footer {{ visibility: hidden; }}
/* ---- polish ---- */
.stApp {{ background: {BG}; }}
[data-testid="stDecoration"], .stAppDeployButton, [data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stStatusWidget"] {{ display: none !important; }}
[data-testid="stToolbar"] {{ visibility: visible !important; }}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {{ display: flex !important; visibility: visible !important; z-index: 999990; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 4rem; }}

/* page title with a small accent bar */
h1 {{ font-size: 2.1rem; line-height: 1.15; padding-bottom: .5rem; }}
h1::after {{ content: ''; display: block; width: 44px; height: 4px; margin-top: 8px; border-radius: 4px; background: linear-gradient(90deg, {ACCENT}, {INDIGO}); }}
h4 {{ margin-top: 1.4rem; }}
[data-testid="stCaptionContainer"] {{ color: {MUTED}; font-size: .9rem; }}
a {{ color: {INDIGO}; text-decoration-color: rgba(18,100,163,.35); }}
a:hover {{ color: #0B4F82; }}

/* sidebar brand + nav */
.lg-brand {{ display: flex; align-items: center; gap: 12px; margin: 4px 0 2px; }}
.lg-brand h2 {{ margin: 0 !important; padding: 0 !important; color: {SIDE_TEXT} !important; }}
[data-testid="stSidebar"] h2 {{ font-size: 1.45rem; letter-spacing: -0.02em; margin-bottom: 0; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 8px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 11px 16px; width: 100%; box-sizing: border-box;
  background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.16); border-radius: 12px; cursor: pointer;
  transition: background .15s, border-color .15s, transform .15s; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ align-items: stretch !important; }}
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stRadio"] > div,
[data-testid="stSidebar"] [data-testid="stRadioGroup"], [data-testid="stSidebar"] [role="radiogroup"],
[data-testid="stSidebar"] [data-testid="stRadioOption"], [data-testid="stSidebar"] .st-key-page, [data-testid="stSidebar"] [data-testid="stElementContainer"] {{ width: 100% !important; max-width: 100% !important; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {{ display: none !important; }}   /* hide the round radio dot */
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: {HOVER}; border-color: rgba(255,255,255,.3); transform: translateX(2px); }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: {INDIGO}; border-color: {INDIGO};
  box-shadow: 0 4px 14px rgba(18,100,163,.35); }}
[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size: .98rem; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.16); }}
[data-testid="stSidebar"] [data-testid="stExpander"] {{ background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.16); }}
[data-testid="stSidebar"] [data-testid="stExpander"] summary, [data-testid="stSidebar"] [data-testid="stExpander"] summary * {{ color: {SIDE_TEXT} !important; }}
[data-testid="stSidebar"] [data-testid="stExpander"] .stButton > button {{ background: #fff; }}

/* metric cards: allow long labels to wrap, lift on hover */
[data-testid="stMetricLabel"] p {{ white-space: normal; line-height: 1.25; }}
[data-testid="stMetric"] {{ min-height: 112px; }}
[data-testid="stMetric"] {{ transition: box-shadow .15s, transform .15s; }}
[data-testid="stMetric"]:hover {{ box-shadow: 0 6px 20px rgba(20,27,58,.10); transform: translateY(-1px); }}

/* tabs as soft pills */
[data-baseweb="tab-list"] {{ border-bottom: none; background: {SUBTLE}; padding: 5px; border-radius: 14px; width: fit-content; }}
[data-baseweb="tab"] {{ border-radius: 10px; padding: 7px 16px; }}
[data-baseweb="tab"][aria-selected="true"] {{ background: #fff; box-shadow: 0 1px 4px rgba(20,27,58,.12); }}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{ display: none; }}

/* tables, expanders, forms */
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {{ box-shadow: 0 1px 2px rgba(20,27,58,.04), 0 6px 18px rgba(20,27,58,.05); background: {CARD}; }}
[data-testid="stExpander"] {{ box-shadow: 0 1px 2px rgba(20,27,58,.04); }}
[data-testid="stForm"] {{ border: 1px solid {LINE}; border-radius: 16px; background: {CARD}; padding: 18px 20px; }}
[data-testid="stAlert"] {{ border: 1px solid rgba(20,27,58,.06); }}
[data-testid="stToggle"] label, [data-testid="stCheckbox"] label {{ font-weight: 500; }}
input:focus, textarea:focus {{ box-shadow: 0 0 0 3px rgba(18,100,163,.2) !important; }}
::-webkit-scrollbar {{ width: 10px; height: 10px; }}
::-webkit-scrollbar-thumb {{ background: #C9CEE3; border-radius: 8px; }}
/* Drop-downs are for choosing, not typing: stop the text box inside a select from taking clicks and the caret */
[data-testid="stSelectbox"] [data-baseweb="select"] input {{ pointer-events: none !important; caret-color: transparent !important; }}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {{ cursor: pointer !important; }}

/* ---- first-run welcome ---- */
.st-key-welcome {{ background: linear-gradient(135deg, #F0E4F1 0%, #E7EEF9 100%); border: 1px solid {LINE}; border-radius: 22px; padding: 26px 30px; margin-bottom: 14px; }}
[class*="st-key-wcard_"] {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 18px; padding: 20px 20px 16px; min-height: 250px; }}
.w-num {{ width: 34px; height: 34px; border-radius: 50%; background: {NAVY}; color: #fff; display: flex; align-items: center; justify-content: center; font-weight: 700; margin-bottom: 10px; }}
.w-num.done {{ background: {ACCENT}; }}
.w-t {{ font-weight: 700; color: {TEXT}; font-size: 1.05rem; margin-bottom: 4px; }}
.w-s {{ color: {MUTED}; font-size: .9rem; margin-bottom: 12px; }}

/* ---- dashboard layout ---- */
.st-key-hero {{ background: linear-gradient(135deg, #F0E4F1 0%, #E7EEF9 100%); border: 1px solid {LINE}; border-radius: 22px; padding: 26px 30px; }}
.hero-hi {{ color: {MUTED}; font-size: .95rem; font-weight: 600; }}
.hero-h {{ color: {NAVY}; font-size: 1.9rem; font-weight: 750; letter-spacing: -0.02em; line-height: 1.15; margin: 4px 0 8px; }}
.hero-s {{ color: {MUTED}; font-size: .95rem; margin-bottom: 14px; max-width: 34em; }}
.ring {{ display: flex; justify-content: center; align-items: center; }}
.sec-h, .card-h {{ color: {NAVY}; font-weight: 700; font-size: 1.15rem; margin: 22px 0 8px; }}
.card-h {{ margin: 0 0 10px; }}
[class*="st-key-kpi_card_"], [class*="st-key-focus_"], .st-key-events, .st-key-quest {{
  background: {CARD}; border: 1px solid {LINE}; border-radius: 20px; padding: 16px 18px; box-shadow: 0 1px 2px rgba(20,27,58,.04), 0 6px 18px rgba(20,27,58,.05); }}
.st-key-events, .st-key-quest {{ margin-bottom: 16px; }}
.kpi-top {{ display: flex; justify-content: space-between; align-items: center; }}
.tile {{ width: 44px; height: 44px; border-radius: 12px; display: flex; align-items: center; justify-content: center; font-weight: 750; }}
.kpi-name {{ color: {MUTED}; font-weight: 600; font-size: .9rem; margin-top: 8px; min-height: 2.4em; line-height: 1.2; }}
.kpi-num {{ color: {NAVY}; font-weight: 750; font-size: 1.9rem; line-height: 1.1; }}
.kpi-num span {{ color: {MUTED}; font-size: .9rem; font-weight: 500; }}
.kpi-sub {{ color: {MUTED}; font-size: .8rem; margin: 4px 0 10px; }}
.f-min {{ display: inline-block; background: #E1EEF8; color: {INDIGO}; font-weight: 700; font-size: .78rem; padding: 2px 10px; border-radius: 999px; }}
.f-name {{ color: {TEXT}; font-weight: 650; margin: 8px 0 2px; line-height: 1.25; }}
.f-course {{ color: {MUTED}; font-size: .85rem; }}
.cal-m {{ font-weight: 700; color: {TEXT}; margin-bottom: 6px; }}
.cal {{ display: grid; grid-template-columns: repeat(7, 1fr); gap: 4px; margin-bottom: 12px; text-align: center; font-size: .8rem; }}
.cal i {{ font-style: normal; color: {MUTED}; font-size: .7rem; font-weight: 600; padding-bottom: 2px; }}
.cal span {{ padding: 5px 0; border-radius: 8px; color: {TEXT}; }}
.cal span.past {{ color: #A9A8AB; }}
.cal span.today {{ background: {NAVY}; color: #fff; font-weight: 700; }}
.cal span.exam {{ background: {ACCENT}; color: #fff; font-weight: 700; }}
.ev {{ display: flex; gap: 12px; align-items: center; padding: 8px 0; border-top: 1px solid {LINE}; }}
.ev-d {{ min-width: 64px; text-align: center; background: {SUBTLE}; color: {NAVY}; font-weight: 700; border-radius: 10px; padding: 8px 6px; font-size: .85rem; }}
.ev-n {{ color: {TEXT}; font-weight: 650; line-height: 1.2; }} .ev-s {{ font-size: .8rem; font-weight: 600; }}
.q-big {{ color: {NAVY}; font-size: 2rem; font-weight: 750; line-height: 1.1; }} .q-big span {{ color: {MUTED}; font-size: .9rem; font-weight: 500; }}
</style>
"""


RING_SVG = (
    '<svg width="38" height="38" viewBox="0 0 64 64" fill="none" aria-hidden="true">'
    '<circle cx="32" cy="32" r="20" stroke="#6B3F6C" stroke-width="7"/>'
    '<circle cx="32" cy="32" r="20" stroke="#2EB67D" stroke-width="7" stroke-linecap="round" '
    'stroke-dasharray="94 126" transform="rotate(-90 32 32)"/><circle cx="32" cy="32" r="4.5" fill="#F4EDE4"/></svg>')


def brand_html(name: str = "LearnGap AI") -> str:
    return f'<div class="lg-brand">{RING_SVG}<h2>{name}</h2></div>'


def icon():
    """The logo as a browser-tab icon (falls back to an emoji if the file is missing)."""
    try:
        from pathlib import Path

        from PIL import Image
        return Image.open(Path(__file__).parent / "assets" / "icon.png")
    except Exception:
        return "🎓"


def apply():
    st.markdown(CSS, unsafe_allow_html=True)
