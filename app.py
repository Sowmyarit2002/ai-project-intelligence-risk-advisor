import html
import re

import streamlit as st

from ingestion import extract_text
from chunking import split_text
from embedding import generate_embeddings
from vector_store import (
    store_chunks,
    search_chunks,
    append_chunks,
    get_chunk_count,
    list_document_names,
)

from scope_agent import extract_scope_and_deliverables
from risk_agent import detect_project_risks
from blocker_agent import identify_blockers_and_actions

from documentation_agent import generate_documentation
from health_score import calculate_project_health
from conversational_agent import answer_project_question


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Project Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# THEME (UI only)
# --------------------------------------------------
# Every colour used by the interface comes from this table, so the sidebar
# toggle switches the whole application at once.

THEMES = {
    "dark": {
        "scheme": "dark",
        "bg": "#0B1630",
        "sidebar": "#081225",
        "card": "#142442",
        "card-2": "#1B2F50",
        "line": "#243B62",
        "line-strong": "#35527F",
        "text": "#FFFFFF",
        "muted": "#B8C7DC",
        "heading": "#FFFFFF",
        "accent": "#4F8CFF",
        "accent-2": "#38BDF8",
        "accent-text": "#8DB4FF",
        "accent-soft": "rgba(79, 140, 255, 0.15)",
        "accent-line": "rgba(79, 140, 255, 0.45)",
        "on-accent": "#081225",
        "nav-active-bg": "#4F8CFF",
        "nav-active-text": "#081225",
        "success": "#2ECC71",
        "success-text": "#4FE08C",
        "success-soft": "rgba(46, 204, 113, 0.14)",
        "warning": "#F4B942",
        "warning-text": "#F8CB6B",
        "warning-soft": "rgba(244, 185, 66, 0.14)",
        "error": "#FF647C",
        "error-text": "#FF93A4",
        "error-soft": "rgba(255, 100, 124, 0.14)",
        "orange": "#FF8F4D",
        "track": "#243B62",
        "header": "rgba(11, 22, 48, 0.92)",
        "shadow": "0 12px 30px -18px rgba(0, 0, 0, 0.75)",
    },
    "light": {
        "scheme": "light",
        "bg": "#F4F7FB",
        "sidebar": "#FFFFFF",
        "card": "#FFFFFF",
        "card-2": "#F1F5FB",
        "line": "#E2E8F0",
        "line-strong": "#CBD5E1",
        "text": "#17243B",
        "muted": "#5B6A80",
        "heading": "#142B4A",
        "accent": "#2563EB",
        "accent-2": "#24466B",
        "accent-text": "#1D4FBF",
        "accent-soft": "rgba(37, 99, 235, 0.09)",
        "accent-line": "rgba(37, 99, 235, 0.35)",
        "on-accent": "#FFFFFF",
        "nav-active-bg": "#142B4A",
        "nav-active-text": "#FFFFFF",
        "success": "#16865D",
        "success-text": "#11704D",
        "success-soft": "rgba(22, 134, 93, 0.10)",
        "warning": "#D99A22",
        "warning-text": "#8A5D06",
        "warning-soft": "rgba(217, 154, 34, 0.13)",
        "error": "#DC5265",
        "error-text": "#B32F44",
        "error-soft": "rgba(220, 82, 101, 0.10)",
        "orange": "#D9701F",
        "track": "#E2E8F0",
        "header": "rgba(244, 247, 251, 0.92)",
        "shadow": "0 10px 26px -18px rgba(20, 43, 74, 0.35)",
    },
}

THEME_KEY = "ui_dark_mode"


def active_theme():
    """Colours of the theme currently chosen in the sidebar (dark by default)."""
    return THEMES["dark" if st.session_state.get(THEME_KEY, True) else "light"]


def theme_css_variables(theme):
    variables = "".join(
        f"--{name}:{value};"
        for name, value in theme.items()
        if name != "scheme"
    )
    return f"<style>:root{{color-scheme:{theme['scheme']};{variables}}}</style>"


# --------------------------------------------------
# STYLING
# --------------------------------------------------

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
    --radius: 16px;
    --radius-sm: 10px;
    --ease: cubic-bezier(.22, .8, .3, 1);
    --font-body: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
    --font-display: 'Plus Jakarta Sans', 'Inter', system-ui, sans-serif;
    --st-header-h: 3rem;     /* Streamlit header height */
    --navbar-h: 3.25rem;     /* pill navbar height */
    --section-gap: 2.6rem;   /* keep equal to .section-head margin-top */
}

/* ---------- Base ---------- */
html, body, .stApp {
    font-family: var(--font-body);
    color: var(--text);
    -webkit-font-smoothing: antialiased;
}

.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background-color: var(--bg); }

.stApp p, .stApp li, .stApp label,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp td, .stApp th, .stMarkdown, [data-testid="stMarkdownContainer"] {
    color: var(--text);
}

[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
.stApp small { color: var(--muted) !important; }

.stApp a { color: var(--accent-text); }

#MainMenu, footer, [data-testid="stDecoration"],
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"] {
    visibility: hidden;
}

/* The button that reopens a collapsed sidebar (and so the theme toggle)
   must stay visible. */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"], [data-testid="stSidebarCollapseButton"] button {
    visibility: visible !important;
    color: var(--heading) !important;
}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] *,
[data-testid="collapsedControl"] *, [data-testid="stSidebarCollapseButton"] * {
    color: var(--heading) !important;
}

header[data-testid="stHeader"] {
    height: var(--st-header-h);
    min-height: var(--st-header-h);
    background: var(--header);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
}

.block-container {
    padding-top: calc(var(--st-header-h) + .5rem);
    padding-bottom: 4rem;
    max-width: 1240px;
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 {
    font-family: var(--font-display);
    letter-spacing: -0.012em;
    color: var(--heading);
}
.stApp h3 { font-weight: 700; font-size: 1.18rem; }
.stApp h4 { font-weight: 700; font-size: 1rem; }

[data-testid="stMain"] h2 a, [data-testid="stMain"] h3 a, [data-testid="stMain"] h4 a { display: none; }

.stApp hr {
    border: none !important;
    height: 1px !important;
    background: var(--line) !important;
    margin: 1.2rem 0 !important;
}

.ic { flex: none; display: block; }

@keyframes growX { from { transform: scaleX(0); } to { transform: scaleX(1); } }

/* ---------- Top bar ---------- */
.topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: .6rem 1rem;
    padding: .6rem 1.1rem;
    margin-bottom: .9rem;
    border-radius: var(--radius-sm);
    background: var(--card);
    border: 1px solid var(--line);
}
.topbar .crumbs { display: flex; align-items: center; gap: .55rem; font-size: .85rem; }
.stApp .topbar .crumbs span { color: var(--muted); }
.stApp .topbar .crumbs b { color: var(--line-strong); font-weight: 500; }
.stApp .topbar .crumbs strong { color: var(--heading); font-weight: 600; }
.topbar .crumbs .ic { color: var(--accent-text); }
.topbar .status-row { display: flex; align-items: center; gap: .6rem; flex-wrap: wrap; }

.stApp .status-pill {
    display: inline-flex;
    align-items: center;
    gap: .45rem;
    padding: .22rem .7rem;
    border-radius: 999px;
    background: var(--success-soft);
    font-size: .73rem;
    font-weight: 600;
    color: var(--success-text);
    white-space: nowrap;
}
.status-pill i { width: 7px; height: 7px; border-radius: 50%; background: var(--success); }

/* ---------- Page header ---------- */
.page-head {
    position: relative;
    overflow: hidden;
    padding: 1.7rem 1.9rem;
    margin: 0 0 1rem;
    border-radius: var(--radius);
    background: var(--card);
    border: 1px solid var(--line);
    box-shadow: var(--shadow);
    scroll-margin-top: 90px;
}
.page-head::before {
    content: "";
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 4px;
    background: var(--accent);
}
.stApp .page-head .eyebrow {
    display: block;
    font-size: .74rem;
    font-weight: 700;
    letter-spacing: .1em;
    text-transform: uppercase;
    color: var(--accent-text);
    margin-bottom: .4rem;
}
.stApp .page-head h1 {
    margin: 0 0 .4rem;
    padding: 0;
    font-size: 2rem;
    line-height: 1.18;
    font-weight: 800;
    letter-spacing: -0.028em;
    color: var(--heading);
}
.stApp .page-head h1 em { font-style: normal; color: var(--accent-text); }
.stApp .page-head p { margin: 0; max-width: 680px; color: var(--muted); font-size: .98rem; line-height: 1.6; }

/* ---------- Overview / KPI cards ---------- */
.hero-health {
    display: flex;
    align-items: center;
    gap: 1.8rem;
    flex-wrap: wrap;
    padding: 1.4rem 1.7rem;
    margin-bottom: .9rem;
    border-radius: var(--radius);
    background: var(--card);
    border: 1px solid var(--accent-line);
    box-shadow: var(--shadow);
}
.ring {
    flex: none;
    width: 128px; height: 128px;
    border-radius: 50%;
    display: grid; place-items: center;
    background: conic-gradient(var(--clr) calc(var(--pct) * 1%), var(--track) 0);
}
.ring-inner {
    width: 102px; height: 102px;
    border-radius: 50%;
    background: var(--card);
    display: grid; place-items: center;
    text-align: center;
}
.stApp .ring-inner span {
    font-family: var(--font-display);
    font-size: 1.02rem;
    font-weight: 800;
    color: var(--heading);
    line-height: 1.1;
    white-space: nowrap;
}
.hero-body { flex: 1; min-width: 220px; }
.stApp .hero-body .hero-title {
    display: flex; align-items: center; gap: .55rem;
    font-size: .92rem; font-weight: 600; color: var(--muted);
}
.hero-body .hero-title .ic { color: var(--accent-text); }
.stApp .hero-body .hero-value {
    display: block;
    margin: .2rem 0 .45rem;
    font-family: var(--font-display);
    font-size: 2.5rem;
    font-weight: 800;
    line-height: 1.1;
    color: var(--heading);
}
.stApp .hero-body .hero-sub { display: block; font-size: .86rem; color: var(--muted); }

.ov-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: .9rem;
    margin-bottom: .6rem;
}
.ov-card {
    display: flex;
    flex-direction: column;
    padding: 1.1rem 1.15rem;
    border-radius: var(--radius);
    background: var(--card);
    border: 1px solid var(--line);
    box-shadow: var(--shadow);
    transition: border-color .2s var(--ease), transform .2s var(--ease);
}
.ov-card:hover { border-color: var(--accent-line); transform: translateY(-2px); }
.ov-card.wide { grid-column: span 2; }
.ov-top { display: flex; align-items: center; gap: .65rem; }
.ov-ico {
    flex: none;
    width: 34px; height: 34px;
    border-radius: 10px;
    display: grid; place-items: center;
    color: var(--accent-text);
    background: var(--accent-soft);
}
.ov-card.teal  .ov-ico { color: var(--success-text); background: var(--success-soft); }
.ov-card.rose  .ov-ico { color: var(--error-text);   background: var(--error-soft); }
.ov-card.amber .ov-ico { color: var(--warning-text); background: var(--warning-soft); }
.stApp .ov-label { font-size: .84rem; color: var(--muted); font-weight: 600; line-height: 1.3; }
.stApp .ov-value {
    margin: .75rem 0 .15rem;
    font-family: var(--font-display);
    font-size: 1.9rem;
    font-weight: 700;
    line-height: 1.1;
    color: var(--heading);
}
.stApp .ov-sub { font-size: .76rem; color: var(--muted); }

/* ---------- Section headings ---------- */
.section-head {
    display: flex;
    align-items: center;
    gap: .9rem;
    margin: var(--section-gap) 0 1.1rem;
    padding-bottom: .9rem;
    border-bottom: 1px solid var(--line);
    scroll-margin-top: 90px;
}
.section-head .icon {
    width: 44px; height: 44px;
    flex: none;
    border-radius: 12px;
    display: grid; place-items: center;
    color: var(--on-accent);
    background: var(--nav-active-bg);
}
.section-head .icon { color: var(--nav-active-text); }
.stApp .section-head h2 { margin: 0; padding: 0; font-size: 1.35rem; font-weight: 700; color: var(--heading); }
.stApp .section-head span.sub { display: block; color: var(--muted); font-size: .86rem; margin-top: .12rem; }

/* ---------- Cards ---------- */
.card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 1.1rem 1.25rem;
    margin-bottom: 1rem;
    box-shadow: var(--shadow);
}
.card-head { display: flex; align-items: center; justify-content: space-between; gap: .8rem; margin-bottom: .75rem; }
.card-title { display: flex; align-items: center; gap: .65rem; min-width: 0; }
.card-title .ov-ico { width: 32px; height: 32px; color: var(--accent-text); background: var(--accent-soft); }
.stApp .card h4 { margin: 0; padding: 0; font-size: .98rem; font-weight: 700; color: var(--heading); }
.stApp .card .card-sub { display: block; font-size: .76rem; color: var(--muted); }
.stApp .count {
    flex: none;
    min-width: 1.9rem;
    padding: .1rem .55rem;
    border-radius: 999px;
    text-align: center;
    font-size: .76rem;
    font-weight: 700;
    color: var(--accent-text);
    background: var(--accent-soft);
}
.card ul.rows { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: .5rem; }
.card ul.rows li {
    margin: 0;
    padding: .65rem .85rem;
    border-radius: var(--radius-sm);
    background: var(--card-2);
    border-left: 3px solid var(--accent);
    font-size: .9rem;
    line-height: 1.6;
    overflow-wrap: anywhere;
}
.stApp .card p.empty, .stApp p.empty {
    margin: 0;
    padding: .9rem;
    text-align: center;
    color: var(--muted);
    border: 1px dashed var(--line-strong);
    border-radius: var(--radius-sm);
    font-size: .88rem;
}
.stApp .card p { margin: 0; line-height: 1.65; }
.card.result { border-left: 4px solid var(--accent); }

.card.blockers  { border-top: 3px solid var(--error); }
.card.decisions { border-top: 3px solid var(--warning); }
.card.actions   { border-top: 3px solid var(--success); }
.card.blockers  ul.rows li { border-left-color: var(--error); }
.card.decisions ul.rows li { border-left-color: var(--warning); }
.card.actions   ul.rows li { border-left-color: var(--success); }
.card.blockers  .ov-ico, .card.blockers  .count { color: var(--error-text);   background: var(--error-soft); }
.card.decisions .ov-ico, .card.decisions .count { color: var(--warning-text); background: var(--warning-soft); }
.card.actions   .ov-ico, .card.actions   .count { color: var(--success-text); background: var(--success-soft); }

/* ---------- Group headings and item cards ---------- */
.group-head {
    display: flex;
    align-items: center;
    gap: .65rem;
    margin: .6rem 0 .75rem;
}
.group-head .ov-ico { color: var(--accent-text); background: var(--accent-soft); }
.stApp .group-head .group-title { font-family: var(--font-display); font-size: 1.05rem; font-weight: 700; color: var(--heading); }
.group-head.blockers  .ov-ico, .group-head.blockers  .count { color: var(--error-text);   background: var(--error-soft); }
.group-head.decisions .ov-ico, .group-head.decisions .count { color: var(--warning-text); background: var(--warning-soft); }
.group-head.actions   .ov-ico, .group-head.actions   .count { color: var(--success-text); background: var(--success-soft); }

.item-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(100%, 340px), 1fr));
    gap: .8rem;
    margin-bottom: 1.2rem;
}
.item-card {
    --tone: var(--accent);
    --tone-text: var(--accent-text);
    --tone-soft: var(--accent-soft);
    background: var(--card);
    border: 1px solid var(--line);
    border-left: 4px solid var(--tone);
    border-radius: var(--radius-sm);
    padding: .9rem 1.05rem;
    box-shadow: var(--shadow);
    min-width: 0;
}
.item-card.blockers  { --tone: var(--error);   --tone-text: var(--error-text);   --tone-soft: var(--error-soft); }
.item-card.decisions { --tone: var(--warning); --tone-text: var(--warning-text); --tone-soft: var(--warning-soft); }
.item-card.actions   { --tone: var(--success); --tone-text: var(--success-text); --tone-soft: var(--success-soft); }
.item-card.p-high    { --tone: var(--error);   --tone-text: var(--error-text);   --tone-soft: var(--error-soft); }
.item-card.p-medium  { --tone: var(--warning); --tone-text: var(--warning-text); --tone-soft: var(--warning-soft); }
.item-card.p-low     { --tone: var(--success); --tone-text: var(--success-text); --tone-soft: var(--success-soft); }

.item-top { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: .4rem; margin-bottom: .45rem; }
.stApp .item-id {
    font-size: .7rem;
    font-weight: 700;
    letter-spacing: .08em;
    text-transform: uppercase;
    color: var(--tone-text);
}
.stApp .badge {
    display: inline-block;
    padding: .14rem .6rem;
    border-radius: 999px;
    font-size: .72rem;
    font-weight: 700;
    color: var(--tone-text);
    background: var(--tone-soft);
}
.stApp .item-title { display: block; font-family: var(--font-display); font-weight: 700; font-size: .98rem; color: var(--heading); margin-bottom: .45rem; }
.item-body { font-size: .9rem; line-height: 1.6; color: var(--text); overflow-wrap: anywhere; }
.field { margin-top: .65rem; }
.stApp .field-label {
    display: block;
    font-size: .68rem;
    font-weight: 700;
    letter-spacing: .08em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: .15rem;
}
.field-value { font-size: .9rem; line-height: 1.6; color: var(--text); overflow-wrap: anywhere; }
.field.evidence .field-value { padding: .6rem .8rem; border-radius: 8px; background: var(--card-2); }
.meta-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(120px, 1fr));
    gap: 0 .8rem;
}

/* ---------- Pills ---------- */
.stApp .pill {
    display: inline-block;
    font-size: .73rem;
    font-weight: 600;
    padding: .18rem .65rem;
    margin: .55rem .35rem 0 0;
    border-radius: 999px;
    color: var(--accent-text);
    background: var(--accent-soft);
    border: 1px solid var(--accent-line);
}
.stApp .pill.source {
    color: var(--muted);
    background: var(--card-2);
    border-color: var(--line-strong);
}

/* ---------- Stat tiles ---------- */
.stat {
    display: flex;
    flex-direction: column;
    padding: .85rem 1.05rem;
    margin-bottom: .5rem;
    border-radius: var(--radius-sm);
    background: var(--card);
    border: 1px solid var(--line);
    box-shadow: var(--shadow);
}
.stat .value { font-family: var(--font-display); font-size: 1.6rem; font-weight: 700; line-height: 1.15; color: var(--heading); }
.stat .label { margin-top: .15rem; font-size: .78rem; font-weight: 500; color: var(--muted); }

/* ---------- Document ingestion ---------- */
.upload-help {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: .7rem 1.2rem;
    padding: .9rem 1.15rem;
    margin-bottom: .2rem;
    border-radius: var(--radius-sm);
    background: var(--card);
    border: 1px solid var(--line);
}
.upload-help .txt { display: flex; align-items: center; gap: .75rem; }
.upload-help .ov-ico { color: var(--accent-text); background: var(--accent-soft); }
.stApp .upload-help strong { display: block; font-size: .92rem; color: var(--heading); }
.stApp .upload-help small { display: block; font-size: .8rem; }
.formats { display: flex; gap: .4rem; flex-wrap: wrap; }
.stApp .formats span {
    padding: .2rem .65rem;
    border-radius: 7px;
    font-size: .72rem;
    font-weight: 700;
    color: var(--accent-text);
    background: var(--accent-soft);
}

.doc-card {
    display: flex;
    align-items: flex-start;
    gap: .8rem;
    padding: .9rem 1rem;
    border-radius: var(--radius-sm);
    background: var(--card);
    border: 1px solid var(--line);
    box-shadow: var(--shadow);
    min-width: 0;
}
.doc-card .ov-ico { color: var(--accent-text); background: var(--accent-soft); }
.doc-info { flex: 1; min-width: 0; }
.stApp .doc-name { display: block; font-weight: 700; font-size: .9rem; color: var(--heading); overflow-wrap: anywhere; }
.stApp .doc-meta { display: block; font-size: .76rem; color: var(--muted); margin: .15rem 0 .4rem; }
.stApp .badge.ok { color: var(--success-text); background: var(--success-soft); }

.file-head { display: flex; align-items: center; gap: .7rem; margin: 1rem 0 .4rem; }
.file-head .ov-ico { color: var(--accent-text); background: var(--accent-soft); }
.stApp .file-head span.name { font-family: var(--font-display); font-weight: 700; color: var(--heading); overflow-wrap: anywhere; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] > div { background: var(--sidebar); }
section[data-testid="stSidebar"] :is(p, span, label, li, h1, h2, h3, h4, h5) { color: var(--text); }

.side-brand { display: flex; align-items: center; gap: .75rem; padding: .1rem .2rem .4rem; }
.side-brand .mark {
    width: 42px; height: 42px;
    flex: none;
    border-radius: 12px;
    display: grid; place-items: center;
    color: var(--nav-active-text);
    background: var(--nav-active-bg);
}
.stApp .side-brand .name { display: block; font-family: var(--font-display); font-weight: 800; font-size: 1rem; line-height: 1.2; color: var(--heading); }
.stApp .side-brand .tag { display: block; margin-top: .2rem; font-size: .7rem; font-weight: 500; color: var(--muted); }

.stApp .side-label {
    font-size: .68rem;
    font-weight: 700;
    letter-spacing: .1em;
    text-transform: uppercase;
    color: var(--muted);
    margin: .3rem 0 .45rem .3rem;
}
.nav { display: flex; flex-direction: column; gap: .12rem; margin-bottom: 1rem; }
.stApp .nav a {
    display: flex;
    align-items: center;
    gap: .7rem;
    padding: .52rem .7rem;
    border-radius: var(--radius-sm);
    font-size: .87rem;
    font-weight: 500;
    color: var(--heading);
    text-decoration: none;
    transition: background .15s var(--ease);
}
.stApp .nav a span { color: inherit; }
.stApp .nav a .ic { color: var(--muted); }
.stApp .nav a:hover { background: var(--accent-soft); text-decoration: none; }
.stApp .nav a:hover .ic { color: var(--accent-text); }

.steps { display: flex; flex-direction: column; gap: .35rem; }
.step {
    display: flex;
    align-items: center;
    gap: .65rem;
    padding: .45rem .65rem;
    border-radius: var(--radius-sm);
    font-size: .82rem;
    font-weight: 500;
    color: var(--muted);
    border: 1px solid var(--line);
}
.step .tick {
    width: 19px; height: 19px; flex: none;
    border-radius: 50%;
    display: grid; place-items: center;
    font-size: .65rem; font-weight: 700;
    background: var(--track);
}
.step.done { color: var(--heading); background: var(--success-soft); border-color: transparent; }
.stApp .step.done .tick { color: var(--sidebar); background: var(--success); }

.side-status {
    display: flex;
    align-items: center;
    gap: .65rem;
    margin-top: .9rem;
    padding: .65rem .85rem;
    border-radius: var(--radius-sm);
    background: var(--card);
    border: 1px solid var(--line-strong);
    font-size: .83rem;
}
.side-status .ic { color: var(--muted); }
.side-status .grow { flex: 1; }
.side-status i { width: 8px; height: 8px; border-radius: 50%; background: var(--success); }
.side-foot { margin-top: .75rem; padding-left: .3rem; font-size: .72rem; color: var(--muted); display: flex; align-items: center; gap: .5rem; }

/* ---------- Theme toggle ---------- */
section[data-testid="stSidebar"] .st-key-ui_dark_mode {
    padding: .55rem .75rem;
    border-radius: var(--radius-sm);
    background: var(--card-2);
    border: 1px solid var(--line-strong);
}
.st-key-ui_dark_mode p { font-weight: 600; font-size: .87rem; }
/* switch track when off, so it stays visible on both themes */
.stApp [data-testid="stCheckbox"] label > div:first-of-type { background-color: var(--line-strong); }
.stApp [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type { background-color: var(--accent); }

/* ---------- File uploader ---------- */
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
    background: var(--card);
    border: 2px dashed var(--accent-line);
    border-radius: var(--radius);
    padding: 1.6rem;
    transition: border-color .2s var(--ease), background .2s var(--ease);
}
[data-testid="stFileUploader"] section:hover { border-color: var(--accent); background: var(--card-2); }
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] div { color: var(--muted); }
[data-testid="stFileUploader"] svg { color: var(--accent-text); }
[data-testid="stFileUploader"] section button {
    background: var(--card-2);
    color: var(--heading);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-sm);
    font-weight: 600;
}
[data-testid="stFileUploader"] section button * { color: var(--heading); }
[data-testid="stFileUploaderFile"], [data-testid="stFileChip"] {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: .3rem .6rem;
}
[data-testid="stFileUploaderFileName"], [data-testid="stFileChipName"] { color: var(--text) !important; }

/* ---------- Inputs ---------- */
[data-testid="stWidgetLabel"] p { font-weight: 600; font-size: .86rem; color: var(--heading); }
.stApp input, .stApp textarea { color: var(--text) !important; caret-color: var(--accent); }
.stApp input::placeholder, .stApp textarea::placeholder { color: var(--muted) !important; opacity: 1 !important; }
div[data-baseweb="input"], div[data-baseweb="base-input"] { background: var(--card) !important; border-color: var(--line-strong); }

div[data-baseweb="select"] > div, [data-testid="stSelectbox"] [role="group"] {
    background: var(--card) !important;
    border-color: var(--line-strong) !important;
    border-radius: var(--radius-sm);
    color: var(--text);
    min-height: 44px;
}
div[data-baseweb="select"] > div:hover, div[data-baseweb="select"] > div:focus-within { border-color: var(--accent) !important; }
div[data-baseweb="select"] * { color: var(--text); }
div[data-baseweb="select"] svg { fill: var(--muted); }

div[data-baseweb="popover"] > div, div[data-baseweb="popover"] ul,
[data-testid="stSelectboxVirtualDropdown"], [role="listbox"] {
    background: var(--card) !important;
    color: var(--text);
}
div[data-baseweb="popover"] > div { border: 1px solid var(--line-strong); border-radius: var(--radius-sm); box-shadow: var(--shadow); }
div[data-baseweb="popover"] li, [role="option"] { color: var(--text) !important; background: transparent; }
div[data-baseweb="popover"] li *, [role="option"] * { color: var(--text) !important; }
div[data-baseweb="popover"] li:hover, [role="option"]:hover,
[role="option"][aria-selected="true"], [role="option"][data-focused="true"] { background: var(--card-2) !important; }

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
    border-radius: var(--radius-sm);
    border: 1px solid var(--line-strong);
    background: var(--card);
    color: var(--heading);
    font-weight: 600;
    padding: .55rem 1.3rem;
    transition: transform .15s var(--ease), border-color .15s, filter .15s;
}
.stButton > button p, .stDownloadButton > button p { color: var(--heading); }
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: var(--accent);
    color: var(--heading);
    transform: translateY(-1px);
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
    outline: 3px solid var(--accent-line);
    outline-offset: 2px;
}
.stApp .stButton > button[kind="primary"],
.stApp .stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--accent);
    border: 1px solid var(--accent);
    color: var(--on-accent);
}
.stApp .stButton > button[kind="primary"] p,
.stApp .stButton > button[data-testid="stBaseButton-primary"] p { color: var(--on-accent); font-weight: 700; }
.stApp .stButton > button[kind="primary"]:hover { filter: brightness(1.08); color: var(--on-accent); }

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"], .stTabs [role="tablist"] {
    gap: .25rem;
    background: var(--card);
    padding: .3rem;
    border-radius: 12px;
    border: 1px solid var(--line);
    width: fit-content;
    max-width: 100%;
    overflow-x: auto;
}
.stTabs [data-baseweb="tab"], .stTabs [role="tab"] {
    height: auto;
    border-radius: 9px;
    padding: .5rem 1.05rem;
    font-weight: 600;
    font-size: .88rem;
}
.stTabs [role="tab"] p { color: var(--muted); font-weight: 600; }
.stTabs [role="tab"]:hover { background: var(--accent-soft); }
.stTabs [role="tab"][aria-selected="true"] { background: var(--nav-active-bg) !important; }
.stTabs [role="tab"][aria-selected="true"] p { color: var(--nav-active-text) !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"], .stTabs [role="tabpanel"] { padding-top: 1.2rem; }

/* ---------- Alerts ---------- */
[data-testid="stAlert"] > div, [data-testid="stAlertContainer"] {
    background: var(--accent-soft);
    border: 1px solid var(--accent-line);
    border-radius: var(--radius-sm);
}
[data-testid="stAlert"] p, [data-testid="stAlert"] svg { color: var(--accent-text) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { background: var(--success-soft); border-color: var(--success); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { background: var(--warning-soft); border-color: var(--warning); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"])   { background: var(--error-soft);   border-color: var(--error); }
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) :is(p, svg) { color: var(--success-text) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) :is(p, svg) { color: var(--warning-text) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) :is(p, svg)   { color: var(--error-text) !important; }

/* ---------- Expanders, text blocks, code, tables ---------- */
[data-testid="stExpander"] details {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    overflow: hidden;
}
[data-testid="stExpander"] summary { background: var(--card); }
[data-testid="stExpander"] summary:hover { background: var(--card-2); }
[data-testid="stExpander"] summary :is(span, p, svg) { color: var(--heading) !important; font-weight: 600; }

[data-testid="stText"], .stApp pre {
    background: var(--card-2) !important;
    color: var(--text) !important;
    border-radius: 8px;
    padding: .7rem .85rem;
}
[data-testid="stText"] * { color: var(--text) !important; white-space: pre-wrap; overflow-wrap: anywhere; }
.stApp pre code, .stApp pre span { color: var(--text) !important; background: transparent !important; }
.stApp :not(pre) > code { background: var(--card-2); color: var(--accent-text); }
.stApp table { border-color: var(--line); }
.stApp th, .stApp td { border-color: var(--line) !important; }
[data-testid="stSpinner"] * { color: var(--muted); }
[data-testid="stTooltipContent"] { background: var(--card-2); color: var(--text); }

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: .95rem 1.1rem;
}
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--bg); }
[data-testid="stChatInput"] > div {
    background: var(--card);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius);
}
[data-testid="stChatInput"] > div:focus-within { border-color: var(--accent); }
[data-testid="stChatInput"] div[data-baseweb], [data-testid="stChatInput"] textarea { background: transparent !important; }
[data-testid="stChatInput"] textarea { -webkit-text-fill-color: var(--text); }
[data-testid="stChatInput"] textarea::placeholder { -webkit-text-fill-color: var(--muted); }
[data-testid="stChatInput"] button { color: var(--accent-text); }

/* ---------- Project health ---------- */
.status-badge {
    display: inline-block;
    padding: .25rem .85rem;
    border-radius: 999px;
    border: 1px solid var(--clr);
    background: var(--card-2);
    font-size: .86rem;
    font-weight: 700;
}
.status-dot { display: inline-block; width: 8px; height: 8px; margin-right: .45rem; border-radius: 50%; background: var(--clr); }

.dim-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 210px), 1fr));
    gap: .8rem;
    margin-bottom: 1rem;
}
.dim-card { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius-sm); padding: .9rem 1rem; box-shadow: var(--shadow); }
.stApp .dim-card .dim-name { display: block; font-size: .82rem; font-weight: 600; color: var(--muted); }
.stApp .dim-card .dim-value { display: block; margin: .2rem 0 .55rem; font-family: var(--font-display); font-size: 1.45rem; font-weight: 700; color: var(--heading); }
.stApp .dim-card .dim-basis { display: block; margin-top: .5rem; font-size: .76rem; line-height: 1.5; color: var(--muted); }
.dim-track { height: 8px; border-radius: 999px; background: var(--track); overflow: hidden; }
.dim-fill { height: 100%; border-radius: 999px; transform-origin: left center; animation: growX .8s var(--ease) both; }

/* ---------- Insights dashboard ---------- */
.dash-card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 1.35rem 1.5rem;
    box-shadow: var(--shadow);
    margin-bottom: 1rem;
}
.stApp .dash-title {
    font-family: var(--font-display);
    font-size: 1.02rem;
    font-weight: 700;
    margin: .4rem 0 .8rem;
    color: var(--heading);
}
.kpi-card {
    background: var(--card);
    border: 1px solid var(--line);
    border-top: 3px solid var(--accent);
    border-radius: var(--radius);
    padding: 1rem 1.2rem;
    box-shadow: var(--shadow);
    margin-bottom: 1rem;
    min-height: 8.2rem;
}
.kpi-label { font-size: .82rem; font-weight: 600; color: var(--muted); }
.kpi-value { font-family: var(--font-display); font-size: 1.85rem; font-weight: 700; color: var(--heading); margin: .35rem 0; }
.kpi-sub { font-size: .82rem; color: var(--muted); }
.stApp .level-badge {
    display: inline-block;
    font-size: .92rem;
    font-weight: 700;
    letter-spacing: .05em;
    padding: .22rem .85rem;
    border-radius: 999px;
    border: 2px solid;
    color: var(--heading);
}
.radar-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: .6rem; margin-bottom: .8rem; }
.stApp .chip { font-size: .8rem; font-weight: 700; padding: .3rem .9rem; border-radius: 999px; border: 1px solid; color: var(--heading); }
.radar-wrap {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
    gap: 1.8rem;
    align-items: center;
}
.radar-plot { max-width: 540px; width: 100%; margin: 0 auto; }
.factor { margin-bottom: 1.05rem; }
.factor-top { display: flex; justify-content: space-between; font-size: .9rem; font-weight: 600; margin-bottom: .4rem; color: var(--text); }

.risk-row {
    background: var(--card);
    border: 1px solid var(--line);
    border-left: 4px solid var(--accent);
    border-radius: var(--radius-sm);
    padding: .85rem 1.05rem;
    margin-bottom: .65rem;
    box-shadow: var(--shadow);
}
.risk-row .risk-title { font-weight: 700; font-size: .92rem; color: var(--heading); margin-bottom: .25rem; }
.risk-row .risk-ev { color: var(--text); font-size: .87rem; line-height: 1.55; overflow-wrap: anywhere; }

/* ---------- Scrollbars ---------- */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: var(--line-strong); border-radius: 999px; border: 2px solid transparent; background-clip: content-box; }

/* ---------- Sticky pill navbar ---------- */
html, body, .stApp,
[data-testid="stAppViewContainer"], [data-testid="stMain"], section.main { scroll-behavior: smooth; }

/* position: sticky only works on the Streamlit wrapper around the markdown. */
[data-testid="stElementContainer"]:has(.pill-nav),
.element-container:has(.pill-nav) {
    position: sticky;
    top: var(--st-header-h);
    z-index: 999;
}
.pill-nav {
    display: flex;
    align-items: center;
    gap: .35rem;
    box-sizing: border-box;
    height: var(--navbar-h);
    margin: 0 0 .25rem;
    padding: 0 .5rem;
    overflow-x: auto;
    overflow-y: hidden;
    scrollbar-width: none;
    border-radius: var(--radius-sm);
    background: var(--card);
    border: 1px solid var(--line);
    box-shadow: var(--shadow);
}
.pill-nav::-webkit-scrollbar { display: none; }
.stApp .pill-nav a {
    flex: none;
    display: inline-flex;
    align-items: center;
    gap: .45rem;
    padding: .45rem .85rem;
    border-radius: 8px;
    color: var(--heading);
    font-size: .82rem;
    font-weight: 600;
    line-height: 1.2;
    white-space: nowrap;
    text-decoration: none !important;
}
.stApp .pill-nav a:hover, .stApp .pill-nav a:focus-visible { background: var(--accent-soft); outline: none; }
.stApp .pill-nav a:focus-visible { box-shadow: 0 0 0 2px var(--accent-line); }

/* ---------- Section anchors ---------- */
.agent-anchor, .side-anchor {
    display: block;
    height: 1px;
    margin: 0 0 -1px;
    padding: 0;
    pointer-events: none;
    scroll-margin-top: calc(var(--st-header-h) + var(--navbar-h) + 1rem - var(--section-gap));
}
.agent-anchor--flat { scroll-margin-top: calc(var(--st-header-h) + var(--navbar-h) + 1rem); }
[data-testid="stElementContainer"]:has(.agent-anchor--flat) { margin-bottom: -1rem; }
.topbar { scroll-margin-top: calc(var(--st-header-h) + var(--navbar-h) + 1rem); }

/* ---------- Responsive ---------- */
@media (max-width: 1100px) {
    .ov-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .radar-wrap { grid-template-columns: 1fr; }
}
@media (max-width: 800px) {
    :root { --section-gap: 2rem; --navbar-h: 3rem; }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
    .stApp .page-head h1 { font-size: 1.55rem; }
    .page-head { padding: 1.25rem 1.2rem; }
    .stApp .section-head h2 { font-size: 1.15rem; }
    .dash-card { padding: 1rem; }
}
@media (max-width: 480px) {
    .ov-grid { grid-template-columns: 1fr; }
    .ov-card.wide { grid-column: span 1; }
    .hero-health { justify-content: center; text-align: center; }
    .stApp .hero-body .hero-title { justify-content: center; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: .001ms !important;
        transition-duration: .001ms !important;
        scroll-behavior: auto !important;
    }
}
</style>
"""

st.markdown(
    theme_css_variables(active_theme()) + CUSTOM_CSS,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

DEFAULT_STATE = {
    "processed_documents": {},
    "search_results": None,
    "scope_results": None,
    "risk_results": None,
    "blocker_results": None,
    "total_chunks": 0,
    "documentation_results": None,
    "health_results": None,
    "chat_history": [],
    "last_selected_document": None,
}

for key, default in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default


# --------------------------------------------------
# UI HELPERS
# --------------------------------------------------

def esc(value):
    return html.escape(str(value))


def nav_anchor(anchor_id, flat=False):
    """Invisible scroll target used by the pill navbar."""
    css_class = "agent-anchor agent-anchor--flat" if flat else "agent-anchor"
    return f'<div id="{esc(anchor_id)}" class="{css_class}"></div>'


def section_header(icon, title, subtitle, anchor_id=None):
    anchor = re.sub(r"[^a-z0-9]+", "-", str(title).lower()).strip("-")
    anchor_html = nav_anchor(anchor_id) if anchor_id else ""
    anchor_html += "".join(
        f'<div id="{side_id}" class="side-anchor"></div>'
        for side_id in SIDE_ANCHORS.get(anchor_id, ())
    )
    st.markdown(
        f"""
        {anchor_html}
        <div class="section-head" id="{anchor}">
            <div class="icon">{icon}</div>
            <div><h2>{esc(title)}</h2><span class="sub">{esc(subtitle)}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Sticky navbar: edit this list to add, remove or rename items.
# (anchor id, icon name, label). Each id must match an anchor_id passed to
# section_header() (or an existing element id such as "overview").
NAV_ITEMS = [
    ("overview",            "overview", "Overview"),
    ("nav-ingestion",       "upload",   "Ingestion"),
    ("nav-updates",         "update",   "Updates"),
    ("nav-analysis-agents", "target",   "Scope · Risk · Blockers"),
    ("nav-insight-agents",  "write",    "Docs · Health · Chat"),
    ("nav-dashboard",       "chart",    "Dashboard"),
]

# Extra scroll targets, so each sidebar item can be highlighted on its own.
SIDE_ANCHORS = {
    "nav-analysis-agents": ("side-scope", "side-risk", "side-blockers"),
    "nav-insight-agents": ("side-docs", "side-health", "side-chat"),
}

# sidebar link target -> URL hashes that mark it as active
SIDE_ACTIVE = {
    "overview": ("overview",),
    "document-ingestion": ("document-ingestion", "nav-ingestion"),
    "add-updates": ("add-updates", "nav-updates"),
    "side-scope": ("side-scope", "nav-analysis-agents"),
    "side-risk": ("side-risk",),
    "side-blockers": ("side-blockers",),
    "side-docs": ("side-docs", "nav-insight-agents"),
    "side-health": ("side-health",),
    "side-chat": ("side-chat",),
    "milestone-4-insights-dashboard": ("milestone-4-insights-dashboard", "nav-dashboard"),
}


def render_navbar():
    links = "".join(
        f'<a href="#{anchor}" target="_self">{icon(icon_name, 15)}{esc(label)}</a>'
        for anchor, icon_name, label in NAV_ITEMS
    )

    # Highlights the navbar and sidebar item targeted by the URL hash
    # (pure CSS, no JavaScript needed). Overview is active by default.
    pill_selectors = [
        f'.stApp:has(#{anchor}:target) .pill-nav a[href="#{anchor}"]'
        for anchor, _, _ in NAV_ITEMS
    ]
    side_selectors = [
        f'.stApp:has(#{target}:target) .nav a[href="#{href}"]'
        for href, targets in SIDE_ACTIVE.items()
        for target in targets
    ]
    pill_selectors.append('.stApp:not(:has(:target)) .pill-nav a[href="#overview"]')
    side_selectors.append('.stApp:not(:has(:target)) .nav a[href="#overview"]')

    selectors = pill_selectors + side_selectors
    active = ",".join(selectors)
    active_children = ",".join(f"{selector} .ic" for selector in selectors)
    active_css = (
        f"<style>{active}{{"
        "background:var(--nav-active-bg);color:var(--nav-active-text);}"
        f"{active_children}{{color:var(--nav-active-text);}}</style>"
    )

    st.markdown(
        active_css
        + '<div class="pill-nav" role="navigation" aria-label="Jump to section">'
        + links
        + "</div>",
        unsafe_allow_html=True,
    )


def stat_tile(label, value):
    return (
        f'<div class="stat"><div class="value">{esc(value)}</div>'
        f'<div class="label">{esc(label)}</div></div>'
    )


def rich(value):
    """
    Escaped text for use inside an HTML card: line breaks are kept and a
    dollar sign is never read as the start of a formula.
    """
    return re.sub(r"\r\n|\r|\n", "<br>", esc(value).replace("$", "&#36;"))


def has_value(value):
    return value is not None and value != "" and value != [] and value != {}


def format_value(value):
    """Readable HTML for a string, list or dictionary taken from an agent."""

    if isinstance(value, dict):
        return "<br>".join(
            f"<b>{rich(str(key).replace('_', ' ').capitalize())}:</b> {format_value(item)}"
            for key, item in value.items()
            if has_value(item)
        )

    if isinstance(value, (list, tuple)):
        return "<br>".join(format_value(item) for item in value)

    return rich(value)


def field_html(label, value, css_class=""):
    return (
        f'<div class="field {css_class}"><span class="field-label">{esc(label)}</span>'
        f'<div class="field-value">{format_value(value)}</div></div>'
    )


def priority_tone(priority):
    """Colour class for a priority that the agent itself has supplied."""
    return {
        "critical": "p-high",
        "high": "p-high",
        "medium": "p-medium",
        "moderate": "p-medium",
        "low": "p-low",
    }.get(str(priority).strip().lower(), "")


def first_field(record, keys):
    """(key, value) of the first of `keys` that the record actually holds."""
    for key in keys:
        if has_value(record.get(key)):
            return key, record[key]
    return None, None


# Icon shown on a card, chosen from its title.
CARD_ICONS = {
    "Project Goals": "target",
    "Deliverables": "box",
    "Milestones": "flag",
    "Timelines": "calendar",
    "Responsibilities": "users",
    "Blockers": "alert",
    "Pending Decisions": "decision",
    "Pending decisions": "decision",
    "Action Items": "check",
    "Action items": "check",
    "Recommended actions": "check",
    "Recent updates": "update",
    "Example questions": "chat",
    "Generated User Stories": "users",
    "Risk Register": "shield",
    "Document library": "docs",
}


def list_card(title, items, empty_message, css_class=""):
    count = ""

    if items:
        body = '<ul class="rows">' + "".join(
            f"<li>{format_value(i)}</li>" for i in items
        ) + "</ul>"
        if isinstance(items, (list, tuple)):
            count = f'<span class="count">{len(items)}</span>'
    else:
        body = f'<p class="empty">{esc(empty_message)}</p>'

    st.markdown(
        f'<div class="card {css_class}"><div class="card-head"><div class="card-title">'
        f'<div class="ov-ico">{icon(CARD_ICONS.get(title, "docs"), 16)}</div>'
        f"<h4>{esc(title)}</h4></div>{count}</div>{body}</div>",
        unsafe_allow_html=True,
    )


def group_head_html(title, count=None, css_class=""):
    badge = f'<span class="count">{esc(count)}</span>' if count is not None else ""
    return (
        f'<div class="group-head {css_class}">'
        f'<div class="ov-ico">{icon(CARD_ICONS.get(title, "docs"), 16)}</div>'
        f'<span class="group-title">{esc(title)}</span>{badge}</div>'
    )


def item_card_html(item, kicker, css_class=""):
    """
    One card for a blocker, decision, action item or user story. Plain text
    is shown as it is; a dictionary shows only the fields it contains.
    """

    if not isinstance(item, dict):
        return (
            f'<div class="item-card {css_class}"><div class="item-top">'
            f'<span class="item-id">{esc(kicker)}</span></div>'
            f'<div class="item-body">{format_value(item)}</div></div>'
        )

    title_key, title = first_field(item, ("title", "name"))
    priority_key, priority = first_field(item, ("priority", "severity"))
    badge = f'<span class="badge">{rich(priority)}</span>' if priority_key else ""
    title_html = f'<span class="item-title">{rich(title)}</span>' if title_key else ""
    fields = "".join(
        field_html(str(key).replace("_", " ").capitalize(), value)
        for key, value in item.items()
        if key not in (title_key, priority_key) and has_value(value)
    )
    tone = priority_tone(priority) if priority_key else ""

    return (
        f'<div class="item-card {css_class} {tone}"><div class="item-top">'
        f'<span class="item-id">{esc(kicker)}</span>{badge}</div>'
        f"{title_html}{fields}</div>"
    )


def item_section(title, items, empty_message, item_label, css_class=""):
    """A titled section holding one card per item."""

    items = items or []

    if items:
        body = '<div class="item-grid">' + "".join(
            item_card_html(item, f"{item_label} {number}", css_class)
            for number, item in enumerate(items, start=1)
        ) + "</div>"
    else:
        body = f'<div class="item-grid"><p class="empty">{esc(empty_message)}</p></div>'

    st.markdown(
        group_head_html(title, len(items), css_class) + body,
        unsafe_allow_html=True,
    )


# FIX: Supports both dictionary and string evidence
def display_evidence_item(item):

    if isinstance(item, dict):
        st.write(item.get("content", ""))
        st.caption(
            f"Source: {item.get('filename', 'Unknown document')}"
        )
    else:
        st.write(str(item))


def unique_risk_records(risks):
    """
    Return one record per distinct risk.

    New risk_agent results already have one record per risk (each with a
    risk_id). Older grouped results (one entry per category, several
    statements in 'evidence') are split into one record per statement.
    A risk that appears more than once is counted only once.
    """

    records = []
    seen_ids = set()
    seen_text = set()
    fallback_number = 0

    for item in (risks or []):

        if not isinstance(item, dict):
            continue

        if item.get("risk_id"):
            candidates = [item]

        else:
            lines = [
                line.strip()
                for line in str(item.get("evidence", "")).splitlines()
                if line.strip()
            ] or [""]

            candidates = []

            for line in lines:
                fallback_number += 1
                id_match = re.match(r"^([A-Za-z]\d+)\s*[—–-]", line)
                candidates.append({
                    **item,
                    "risk_id": (
                        id_match.group(1).upper()
                        if id_match else f"G{fallback_number}"
                    ),
                    "evidence": line,
                })

        for record in candidates:

            text_key = " ".join(
                str(record.get("evidence", "")).split()
            ).casefold()

            if record["risk_id"] in seen_ids:
                continue

            if text_key and text_key in seen_text:
                continue

            seen_ids.add(record["risk_id"])

            if text_key:
                seen_text.add(text_key)

            records.append(record)

    return records


def risk_meta_pills(risk, compact=False):
    """
    Pills for the extra fields of the improved risk agent: confidence,
    likelihood / impact / status when the document states them, and where
    the risk came from. Missing fields are simply left out (older saved
    results have none of them).
    """

    def level_text(value):
        return f"{value}/5" if isinstance(value, int) else None

    pills = []

    confidence = risk.get("confidence")
    if confidence:
        pills.append(("pill", f"Confidence: {confidence}"))

    if not compact:
        for label, key in (("Likelihood", "likelihood"), ("Impact", "impact")):
            text = level_text(risk.get(key))
            if text:
                pills.append(("pill", f"{label}: {text} (stated)"))

    if risk.get("mitigation_status"):
        pills.append(("pill", f"Status: {risk['mitigation_status']}"))

    source_document = risk.get("source_document")
    source_line = risk.get("source_line")
    if source_document or (not compact and source_line):
        place = source_document or "original document"
        if source_line and not compact:
            place += f" · line {source_line}"
        pills.append(("pill source", f"Source: {place}"))

    also = risk.get("also_found_in")
    if also and not compact and isinstance(also, (list, tuple)):
        pills.append(("pill source", "Also in: " + ", ".join(str(a) for a in also)))

    return "".join(
        f'<span class="{css}">{esc(text)}</span>' for css, text in pills
    )


def risk_row_html(risk):
    """Compact HTML row for one risk record."""

    evidence = " ".join(str(risk.get("evidence", "")).split())

    if len(evidence) > 140:
        evidence = evidence[:140].rstrip() + "…"

    pills = "".join(
        f'<span class="pill">{esc(k)}</span>'
        for k in risk.get("matched_keywords", [])[:4]
    )

    return (
        '<div class="risk-row">'
        f'<div class="risk-title">{esc(risk.get("risk_id", "–"))} · '
        f'{esc(risk.get("risk_type", "Unknown"))}</div>'
        f'<div class="risk-ev">{esc(evidence)}</div>'
        f'{pills}{risk_meta_pills(risk, compact=True)}</div>'
    )


def risk_card_html(risk):
    """
    Full card for one risk record. Only fields present in the record are
    shown, and no score or priority is calculated here.
    """

    title_key, title = first_field(risk, ("title", "risk_title"))
    heading = title if title_key else risk.get("risk_type", "Unknown")

    priority_key, priority = first_field(
        risk, ("priority", "risk_priority", "severity", "criticality", "risk_level")
    )
    badge = f'<span class="badge">{rich(priority)} priority</span>' if priority_key else ""
    tone = priority_tone(priority) if priority_key else ""

    facts = []

    if title_key:
        facts.append(("Category", risk.get("risk_type", "Unknown")))

    category_key, category = first_field(risk, ("category", "risk_category"))
    if category_key:
        facts.append(("Category", category))

    # Same rule as risk_meta_pills: shown only when the document states them.
    for label, key in (("Likelihood", "likelihood"), ("Impact", "impact")):
        if isinstance(risk.get(key), int):
            facts.append((label, f"{risk[key]}/5 (stated)"))

    for label, keys in (
        ("Risk score", ("risk_score", "score")),
        ("Confidence", ("confidence",)),
        ("Status", ("mitigation_status", "status")),
    ):
        key, value = first_field(risk, keys)
        if key:
            facts.append((label, value))

    body = ""

    if facts:
        body += '<div class="meta-grid">' + "".join(
            field_html(label, value) for label, value in facts
        ) + "</div>"

    description_key, description = first_field(risk, ("description", "risk_description"))
    if description_key:
        body += field_html("Description", description)

    body += field_html("Supporting evidence", risk.get("evidence", "N/A"), "evidence")

    mitigation_key, mitigation = first_field(
        risk, ("mitigation", "recommended_mitigation")
    )
    if mitigation_key:
        body += field_html("Recommended mitigation", mitigation)

    keywords = "".join(
        f'<span class="pill">{esc(k)}</span>'
        for k in risk.get("matched_keywords", [])
    )
    sources = risk_meta_pills({
        key: risk.get(key)
        for key in ("source_document", "source_line", "also_found_in")
    })

    return (
        f'<div class="item-card {tone}"><div class="item-top">'
        f'<span class="item-id">Potential risk · {esc(risk.get("risk_id", ""))}</span>'
        f"{badge}</div>"
        f'<span class="item-title">{rich(heading)}</span>'
        f"{body}<div>{keywords}{sources}</div></div>"
    )


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

def actual_chunk_count():
    """
    Number of chunk records in ChromaDB that belong to the documents
    processed in this session (chunks left over from earlier sessions
    are not counted, so the number matches 'Documents processed').
    """

    try:
        count = sum(
            get_chunk_count(name)
            for name in st.session_state.processed_documents
        )
    except Exception:
        return st.session_state.total_chunks

    st.session_state.total_chunks = count
    return count


def render_sidebar_stats(slot):
    slot.markdown(
        stat_tile(
            "Documents processed",
            len(st.session_state.processed_documents)
        )
        + '<div style="height:.7rem"></div>'
        + stat_tile("Chunks stored", actual_chunk_count()),
        unsafe_allow_html=True,
    )



# --------------------------------------------------
# ICONS (inline SVG, UI only)
# --------------------------------------------------

_ICON_PATHS = {
    "brand": '<rect x="3" y="3" width="7" height="7" rx="2"/><rect x="14" y="14" width="7" height="7" rx="2"/><path d="M10 6.5h2.5a2 2 0 0 1 2 2V14"/>',
    "overview": '<path d="M3 13a9 9 0 1 1 18 0"/><path d="M12 13l4-4"/>',
    "docs": '<rect x="8" y="3" width="12" height="14" rx="2"/><path d="M16 21H6a2 2 0 0 1-2-2V8"/>',
    "upload": '<path d="M12 16V4"/><path d="M7 9l5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>',
    "update": '<path d="M20 12a8 8 0 1 1-2.6-5.9"/><path d="M20 4v5h-5"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.2"/>',
    "shield": '<path d="M12 3l8 3v6c0 4.5-3.2 7.6-8 9-4.8-1.4-8-4.5-8-9V6z"/>',
    "tasks": '<path d="M10 6h10M10 12h10M10 18h10"/><path d="M3.5 6l1.5 1.5L7.5 5M3.5 12l1.5 1.5 2.5-2.5M3.5 18l1.5 1.5 2.5-2.5"/>',
    "write": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h4"/>',
    "heart": '<path d="M19 14c1.5-1.5 2-3 2-4.5A4.5 4.5 0 0 0 12 7a4.5 4.5 0 0 0-9 2.5c0 4.5 6 9 9 11 1.4-.9 3.2-2.3 4.8-4"/><path d="M3 12h4l2-3 3 6 2-3h2"/>',
    "chat": '<path d="M21 12a8 8 0 0 1-11.5 7.2L4 20l1-4.2A8 8 0 1 1 21 12z"/>',
    "chart": '<path d="M4 20V10M10 20V4M16 20v-8M22 20H2"/>',
    "pulse": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M19 12a7 7 0 0 0-.1-1.2l2-1.5-2-3.4-2.3.9a7 7 0 0 0-2-1.2L14.3 3h-4.6l-.4 2.6a7 7 0 0 0-2 1.2l-2.3-.9-2 3.4 2 1.5a7 7 0 0 0 0 2.4l-2 1.5 2 3.4 2.3-.9a7 7 0 0 0 2 1.2l.4 2.6h4.6l.4-2.6a7 7 0 0 0 2-1.2l2.3.9 2-3.4-2-1.5c.1-.4.1-.8.1-1.2z"/>',
    "book": '<path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z"/><path d="M4 19V5M9 7h6"/>',
    "alert": '<path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18v.01"/>',
    "check": '<rect x="4" y="4" width="16" height="16" rx="3"/><path d="M8.5 12.5l2.5 2.5 4.5-5"/>',
    "box": '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/>',
    "flag": '<path d="M5 21V4M5 4h11l-2 4 2 4H5"/>',
    "calendar": '<rect x="4" y="5" width="16" height="15" rx="2"/><path d="M4 10h16M9 3v4M15 3v4"/>',
    "users": '<circle cx="9" cy="8" r="3"/><path d="M3 20a6 6 0 0 1 12 0M16 5.5a3 3 0 0 1 0 5.5M18 14.5a6 6 0 0 1 3 5.5"/>',
    "decision": '<circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.3-1 .9-1 1.7M12 17v.01"/>',
    "lock": '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
}


def icon(name, size=18):
    return (
        f'<svg class="ic" width="{size}" height="{size}" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'{_ICON_PATHS.get(name, "")}</svg>'
    )


def nav_link(href, icon_name, label):
    return f'<a href="#{href}" target="_self">{icon(icon_name)}<span>{esc(label)}</span></a>'


def overview_tile(icon_name, tone, label, value, sub):
    return (
        f'<div class="ov-card {tone}"><div class="ov-top">'
        f'<div class="ov-ico">{icon(icon_name, 17)}</div>'
        f'<span class="ov-label">{esc(label)}</span></div>'
        f'<span class="ov-value">{esc(value)}</span>'
        f'<span class="ov-sub">{esc(sub)}</span></div>'
    )


# Same status colours as the insights dashboard.
STATUS_TONES = {
    "Healthy": "success",
    "Moderate Risk": "warning",
    "High Risk": "orange",
    "Critical": "error",
}


def health_hero_html(title, value, score, status, note):
    """Prominent card with a score ring; `value` and `note` are shown as given."""

    try:
        percent = max(0.0, min(float(score), 100.0))
    except (TypeError, ValueError):
        percent = 0.0

    tone = STATUS_TONES.get(status, "accent")
    badge = (
        f'<span class="status-badge" style="--clr:var(--{tone})">'
        f'<i class="status-dot"></i>{esc(status)}</span> '
        if status else ""
    )
    note_html = f'<span class="hero-sub">{esc(note)}</span>' if note else ""

    return (
        '<div class="hero-health">'
        f'<div class="ring" style="--pct:{percent};--clr:var(--{tone})">'
        f'<div class="ring-inner"><span>{esc(value)}</span></div></div>'
        '<div class="hero-body">'
        f'<span class="hero-title">{icon("heart", 18)}{esc(title)}</span>'
        f'<span class="hero-value">{esc(value)}</span>'
        f"{badge}{note_html}</div></div>"
    )


def render_overview(slot):
    """Read-only summary of what is already in session state."""

    state = st.session_state

    def count_of(container, key):
        if isinstance(container, dict):
            value = container.get(key)
            return len(value) if isinstance(value, (list, tuple)) else 0
        return 0

    documents = len(state.processed_documents)

    risks = (
        str(len(unique_risk_records(state.risk_results)))
        if state.risk_results is not None else "—"
    )
    blockers = (
        str(count_of(state.blocker_results, "blockers"))
        if state.blocker_results is not None else "—"
    )
    actions = (
        str(count_of(state.blocker_results, "action_items"))
        if state.blocker_results is not None else "—"
    )
    deliverables = (
        str(count_of(state.scope_results, "deliverables"))
        if state.scope_results is not None else "—"
    )

    health_value, health_sub = "—", "Calculate in Project Health"
    if isinstance(state.health_results, dict):
        health_value = f'{state.health_results.get("overall_score", 0)} / 100'
        health_sub = str(state.health_results.get("status", ""))
        assessed_dims = state.health_results.get("assessed_dimensions")

        if isinstance(assessed_dims, int) and assessed_dims < 5:
            health_sub += f" · {assessed_dims}/5 assessed"

    docs_value, docs_sub = "—", "Generate in Documentation tab"
    generated = state.documentation_results
    if isinstance(generated, dict):
        extra = generated.get("action_items", {})
        docs_value = str(
            len(generated.get("user_stories", []) or [])
            + len(generated.get("risk_register", []) or [])
            + sum(
                len(v) for v in extra.values() if isinstance(v, (list, tuple))
            ) if isinstance(extra, dict) else
            len(generated.get("user_stories", []) or [])
            + len(generated.get("risk_register", []) or [])
        )
        docs_sub = "Stories, risks and actions"

    health_state = (
        state.health_results if isinstance(state.health_results, dict) else {}
    )

    slot.markdown(
        health_hero_html(
            "Overall project health",
            health_value,
            health_state.get("overall_score", 0),
            str(health_state.get("status", "")),
            health_sub,
        )
        + '<div class="ov-grid">'
        + overview_tile("docs", "", "Documents indexed", documents, "Indexed this session")
        + overview_tile("shield", "amber", "Risks identified", risks, "Risk detection findings")
        + overview_tile("alert", "rose", "Open blockers", blockers, "From blocker analysis")
        + overview_tile("check", "teal", "Action items", actions, "Pending follow-ups")
        + overview_tile("target", "", "Deliverables", deliverables, "Scope agent output")
        + overview_tile("box", "", "Chunks stored", state.total_chunks, "In the vector store")
        + overview_tile("write", "wide", "Generated documentation", docs_value, docs_sub)
        + "</div>",
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.markdown(
        '<div class="side-brand"><div class="mark">' + icon("brand", 20) + '</div>'
        '<div><span class="name">Project Intelligence</span>'
        '<span class="tag">AI Project Intelligence &amp; Risk Advisor</span></div></div>',
        unsafe_allow_html=True,
    )
    st.toggle("Dark mode", value=True, key=THEME_KEY)
    st.divider()

    st.markdown(
        '<div class="side-label">Workspace</div><div class="nav">'
        + nav_link("overview", "overview", "Overview")
        + nav_link("document-ingestion", "upload", "Document upload")
        + nav_link("add-updates", "update", "Incremental upload")
        + '</div>'
        '<div class="side-label">Project intelligence</div><div class="nav">'
        + nav_link("side-scope", "target", "Scope & Deliverables")
        + nav_link("side-risk", "shield", "Risk Intelligence")
        + nav_link("side-blockers", "tasks", "Blockers & Actions")
        + nav_link("side-docs", "write", "Documentation generation")
        + nav_link("side-health", "heart", "Project health")
        + nav_link("side-chat", "chat", "Project assistant")
        + '</div>'
        '<div class="side-label">Analytics & insights</div><div class="nav">'
        + nav_link("milestone-4-insights-dashboard", "chart", "Project insights")
        + '</div>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown('<div class="side-label">At a glance</div>', unsafe_allow_html=True)

    sidebar_stats_slot = st.empty()
    render_sidebar_stats(sidebar_stats_slot)

    st.divider()
    st.markdown(
        '<div class="side-label">Analyses completed</div>',
        unsafe_allow_html=True,
    )

    def _step(done, label):
        return (
            f'<div class="step{" done" if done else ""}">'
            f'<span class="tick">{"✓" if done else ""}</span>{esc(label)}</div>'
        )

    st.markdown(
        '<div class="steps">'
        + _step(st.session_state.scope_results is not None, "Scope & deliverables")
        + _step(st.session_state.risk_results is not None, "Risk detection")
        + _step(st.session_state.blocker_results is not None, "Blockers & actions")
        + "</div>"
        '<div class="side-status">' + icon("pulse") + '<span class="grow">Workspace ready</span><i></i></div>'
        '<div class="side-foot">' + icon("lock", 14) + 'Local-first project workspace</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# HERO
# --------------------------------------------------

def render_topbar(slot):
    slot.markdown(
        '<div class="topbar" id="overview">'
        '<div class="crumbs">' + icon("book", 17)
        + '<span>Project Intelligence</span><b>/</b><strong>Overview</strong></div>'
        '<div class="status-row">'
        '<span class="status-pill"><i></i>App running</span>'
        f'<span class="status-pill"><i></i>{len(st.session_state.processed_documents)} documents indexed</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )


render_navbar()

topbar_slot = st.empty()
render_topbar(topbar_slot)

st.markdown(
    """
    <div class="page-head">
        <span class="eyebrow">Project workspace</span>
        <h1>AI Project Intelligence &amp; <em>Risk Advisor</em></h1>
        <p>Upload project documents, search their contents, and analyze
        scope, risks, blockers, and action items.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

overview_slot = st.empty()


# --------------------------------------------------
# MODULE 1: DOCUMENT INGESTION
# --------------------------------------------------

section_header(
    icon("upload", 21),
    "Document ingestion",
    "Upload PDF, Word, CSV, or text files",
    anchor_id="nav-ingestion",
)

st.markdown(
    '<div class="upload-help"><div class="txt"><div class="ov-ico">'
    + icon("upload", 17)
    + '</div><div><strong>Drag and drop project documents below, or browse</strong>'
    '<small>Add one or more files, then select Process Documents.</small></div></div>'
    '<div class="formats"><span>PDF</span><span>DOCX</span><span>CSV</span><span>TXT</span></div></div>',
    unsafe_allow_html=True,
)

uploaded_files = st.file_uploader(
    "Upload project documents",
    type=["pdf", "docx", "csv", "txt"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

if st.button("Process Documents", type="primary"):

    if not uploaded_files:
        st.warning("Please upload at least one document.")

    else:
        total_chunks = 0
        processed_count = 0

        for uploaded_file in uploaded_files:

            st.markdown(
                '<div class="file-head"><div class="ov-ico">' + icon("docs", 17)
                + f'</div><span class="name">{rich(uploaded_file.name)}</span></div>',
                unsafe_allow_html=True,
            )

            try:
                text = extract_text(uploaded_file)
                chunks = split_text(text)

                if not chunks:
                    st.warning(
                        f"No text chunks found in {uploaded_file.name}."
                    )
                    continue

                with st.spinner(
                    f"Generating embeddings for {uploaded_file.name}..."
                ):
                    embeddings = generate_embeddings(chunks)

                with st.spinner("Saving to vector database..."):
                    saved = store_chunks(
                        chunks,
                        embeddings,
                        uploaded_file.name
                    )

                st.session_state.processed_documents[
                    uploaded_file.name
                ] = text

                st.session_state.scope_results = None
                st.session_state.risk_results = None
                st.session_state.blocker_results = None
                st.session_state.documentation_results = None
                st.session_state.health_results = None
                st.session_state.chat_history = []
                st.session_state.search_results = None

                total_chunks += saved
                processed_count += 1

                st.success(
                    f"Processed successfully: {uploaded_file.name}"
                )

                c1, c2, c3 = st.columns(3)

                c1.markdown(
                    stat_tile("Characters extracted", f"{len(text):,}"),
                    unsafe_allow_html=True
                )

                c2.markdown(
                    stat_tile("Chunks created", len(chunks)),
                    unsafe_allow_html=True
                )

                c3.markdown(
                    stat_tile("Chunks stored", saved),
                    unsafe_allow_html=True
                )

                with st.expander("View extracted text"):
                    st.text(text)

                with st.expander("View text chunks"):
                    for index, chunk in enumerate(chunks, start=1):
                        st.markdown(f"**Chunk {index}**")
                        st.text(chunk)

            except Exception as error:
                st.error(
                    f"Could not process {uploaded_file.name}: {error}"
                )

        render_sidebar_stats(sidebar_stats_slot)

        st.success(
            f"Processing finished. Documents processed: {processed_count}. "
            f"Chunks stored or updated: {total_chunks}."
        )


def render_document_library():
    """Cards for the documents indexed in this session (read-only)."""

    cards = ""

    for name, text in st.session_state.processed_documents.items():

        details = [
            name.rsplit(".", 1)[-1].upper() if "." in name else "FILE",
            f"{len(text):,} characters",
        ]

        try:
            details.append(f"{get_chunk_count(name)} chunks")
        except Exception:
            pass  # the chunk count is optional information

        cards += (
            '<div class="doc-card"><div class="ov-ico">' + icon("docs", 17) + "</div>"
            f'<div class="doc-info"><span class="doc-name">{rich(name)}</span>'
            f'<span class="doc-meta">{esc(" · ".join(details))}</span>'
            '<span class="badge ok">✓ Indexed</span></div></div>'
        )

    if cards:
        st.markdown(
            group_head_html("Document library", len(st.session_state.processed_documents))
            + f'<div class="item-grid">{cards}</div>',
            unsafe_allow_html=True,
        )


render_document_library()


# --------------------------------------------------
# MODULE 1B: INCREMENTAL UPDATES (MILESTONE 4)
# --------------------------------------------------

import datetime
import hashlib
import os

st.session_state.setdefault("update_log", [])
st.session_state.setdefault("processed_update_hashes", [])
st.session_state.setdefault("failed_update_hashes", [])

section_header(
    icon("update", 21),
    "Add updates",
    "Add meeting notes or progress updates; the knowledge base updates automatically",
    anchor_id="nav-updates",
)

NEW_DOCUMENT_OPTION = "➕ Keep as a separate document"


def make_unique_document_name(filename):
    """Return a filename that does not clash with any stored document."""

    def name_in_use(name):
        return (
            name in st.session_state.processed_documents
            or get_chunk_count(name) > 0
        )

    if not name_in_use(filename):
        return filename

    stem, extension = os.path.splitext(filename)
    number = 2

    while name_in_use(f"{stem} ({number}){extension}"):
        number += 1

    return f"{stem} ({number}){extension}"


def invalidate_document_results(document_name):
    """Clear analysis results if they belong to this document."""

    if st.session_state.last_selected_document == document_name:
        st.session_state.scope_results = None
        st.session_state.risk_results = None
        st.session_state.blocker_results = None
        st.session_state.documentation_results = None
        st.session_state.health_results = None


def clear_failed_updates():
    st.session_state.failed_update_hashes = []


if not st.session_state.processed_documents:

    st.info(
        "Process at least one project document above, "
        "then add meeting notes or progress updates here."
    )

else:

    update_target = st.selectbox(
        "Add updates to",
        options=[NEW_DOCUMENT_OPTION]
        + list(st.session_state.processed_documents.keys()),
        key="incremental_target",
    )

    st.caption(
        "Choose an existing document to merge the update into it, "
        "or keep it as its own document. Files are processed "
        "automatically as soon as you add them."
    )

    update_files = st.file_uploader(
        "Add meeting notes or progress updates",
        type=["pdf", "docx", "csv", "txt"],
        accept_multiple_files=True,
        key="incremental_uploader",
        label_visibility="collapsed",
    )

    current_update_hashes = {
        hashlib.md5(item.getvalue()).hexdigest() + "|" + update_target
        for item in (update_files or [])
    }

    # Forget failures for files that were removed from the uploader,
    # so removing and re-adding a file also retries it.
    st.session_state.failed_update_hashes = [
        failed_hash
        for failed_hash in st.session_state.failed_update_hashes
        if failed_hash in current_update_hashes
    ]

    if update_files:

        something_changed = False

        for update_file in update_files:

            file_hash = (
                hashlib.md5(update_file.getvalue()).hexdigest()
                + "|"
                + update_target
            )

            if (
                file_hash in st.session_state.processed_update_hashes
                or file_hash in st.session_state.failed_update_hashes
            ):
                continue

            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

            log_entry = {
                "time": timestamp,
                "file": update_file.name,
                "target": update_target,
                "status": "ok",
                "message": "",
            }

            try:
                with st.spinner(
                    f"Adding {update_file.name} to the knowledge base..."
                ):

                    new_text = extract_text(update_file)

                    if not new_text or not str(new_text).strip():
                        raise ValueError("No readable text found in the file.")

                    merging = update_target != NEW_DOCUMENT_OPTION

                    if merging:
                        document_name = update_target
                        update_block = (
                            f"--- Update added {timestamp} "
                            f"({update_file.name}) ---\n"
                            + str(new_text)
                        )
                        full_text = (
                            st.session_state.processed_documents[
                                document_name
                            ]
                            + "\n\n"
                            + update_block
                        )

                    else:
                        document_name = make_unique_document_name(
                            update_file.name
                        )
                        update_block = str(new_text)
                        full_text = update_block

                    update_chunks = split_text(update_block)

                    if not update_chunks:
                        raise ValueError("No text chunks could be created.")

                    update_embeddings = generate_embeddings(update_chunks)

                    if merging:
                        saved_chunks = append_chunks(
                            update_chunks,
                            update_embeddings,
                            document_name,
                            source=update_file.name
                        )

                    else:
                        saved_chunks = store_chunks(
                            update_chunks,
                            update_embeddings,
                            document_name
                        )

                st.session_state.processed_documents[document_name] = full_text

                # The stored chunks changed, so old search results are stale.
                st.session_state.search_results = None

                if merging:
                    invalidate_document_results(document_name)

                log_entry["target"] = document_name
                log_entry["message"] = f"{len(update_chunks)} new chunks indexed"

                if not merging and document_name != update_file.name:
                    log_entry["message"] += (
                        f" (name already in use, saved as {document_name})"
                    )

                # Only a fully successful update is remembered as done.
                st.session_state.processed_update_hashes.append(file_hash)
                something_changed = True

            except Exception as error:
                log_entry["status"] = "failed"
                log_entry["message"] = str(error)

                # Remember the failure so it is not retried on every
                # rerun (no rerun loop); the user can retry explicitly.
                st.session_state.failed_update_hashes.append(file_hash)

            st.session_state.update_log.append(log_entry)

        if something_changed:
            st.rerun()

    if st.session_state.failed_update_hashes:

        st.button(
            "Retry failed updates",
            key="retry_failed_updates",
            on_click=clear_failed_updates,
        )

    if st.session_state.update_log:

        recent_updates = [
            (
                f"{entry['time']} — {entry['file']} → {entry['target']}: "
                f"{entry['message']}"
                if entry["status"] == "ok"
                else f"⚠️ {entry['time']} — {entry['file']} failed: "
                f"{entry['message']}"
            )
            for entry in reversed(st.session_state.update_log[-5:])
        ]

        list_card(
            "Recent updates",
            recent_updates,
            "No updates yet.",
            "actions"
        )


# --------------------------------------------------
# MODULE 3: PROJECT INTELLIGENCE AGENTS
# --------------------------------------------------

section_header(
    icon("target", 21),
    "Project intelligence agents",
    "Scope, risks, blockers, and next steps",
    anchor_id="nav-analysis-agents",
)

processed_documents = st.session_state.processed_documents

if not processed_documents:

    # Those sections only render once a document is processed; keep their
    # navbar pills working by pointing them at this message meanwhile.
    st.markdown(
        nav_anchor("nav-insight-agents", flat=True)
        + nav_anchor("nav-dashboard", flat=True),
        unsafe_allow_html=True,
    )

    st.info("Upload and process a document above to use the agents.")

else:

    selected_document = st.selectbox(
        "Choose a document to analyze",
        options=list(processed_documents.keys())
    )

    if st.session_state.last_selected_document != selected_document:

        st.session_state.scope_results = None
        st.session_state.risk_results = None
        st.session_state.blocker_results = None
        st.session_state.documentation_results = None
        st.session_state.health_results = None

        st.session_state.last_selected_document = selected_document

    document_text = processed_documents[selected_document]

    st.write("")

    tab_scope, tab_risk, tab_blockers = st.tabs([
        "Scope & Deliverables",
        "Risk Detection",
        "Blockers & Actions"
    ])

    # ----------------------------------------------
    # AGENT 1: SCOPE AND DELIVERABLES
    # ----------------------------------------------

    with tab_scope:

        st.subheader("Scope and Deliverable Extraction")

        if st.button(
            "Analyze Scope",
            key="analyze_scope",
            type="primary"
        ):

            try:
                with st.spinner("Analyzing scope..."):

                    st.session_state.scope_results = (
                        extract_scope_and_deliverables(document_text)
                    )

            except Exception as error:
                st.error(f"Scope analysis failed: {error}")

        if st.session_state.scope_results is not None:

            labels = {
                "goals": "Project Goals",
                "deliverables": "Deliverables",
                "milestones": "Milestones",
                "timelines": "Timelines",
                "responsibilities": "Responsibilities"
            }

            left, right = st.columns(2)

            for position, (category, label) in enumerate(labels.items()):

                items = st.session_state.scope_results.get(category, [])

                with (left if position % 2 == 0 else right):
                    list_card(
                        label,
                        items,
                        "No matching information found."
                    )

    # ----------------------------------------------
    # AGENT 2: RISK DETECTION
    # ----------------------------------------------

    with tab_risk:

        st.subheader("Risk Detection")

        st.caption(
            "This version detects risks using keywords; "
            "it does not calculate a reliable delivery-date forecast. "
            "Likelihood, impact and status are shown only when the "
            "document states them."
        )

        if st.button(
            "Analyze Risks",
            key="analyze_risks",
            type="primary"
        ):

            try:
                with st.spinner("Analyzing risks..."):

                    st.session_state.risk_results = (
                        detect_project_risks(document_text)
                    )

            except Exception as error:
                st.error(f"Risk analysis failed: {error}")

        if st.session_state.risk_results is not None:

            risks = unique_risk_records(st.session_state.risk_results)

            if risks:

                st.markdown(
                    stat_tile("Potential risks found", len(risks)),
                    unsafe_allow_html=True
                )

                st.write("")

                st.markdown(
                    '<div class="item-grid">'
                    + "".join(risk_card_html(risk) for risk in risks)
                    + "</div>",
                    unsafe_allow_html=True,
                )

            else:
                st.info(
                    "No risks matched the current keyword rules. "
                    "This does not prove the project has no risks."
                )

    # ----------------------------------------------
    # AGENT 3: BLOCKERS AND ACTION ITEMS
    # ----------------------------------------------

    with tab_blockers:

        st.subheader("Blockers & Action Items")

        if st.button(
            "Analyze Blockers & Action Items",
            key="analyze_blockers",
            type="primary"
        ):

            try:
                with st.spinner(
                    "Analyzing blockers and action items..."
                ):

                    st.session_state.blocker_results = (
                        identify_blockers_and_actions(document_text)
                    )

            except Exception as error:
                st.error(f"Blocker analysis failed: {error}")

        if st.session_state.blocker_results is not None:

            blocker_data = st.session_state.blocker_results

            item_section(
                "Blockers",
                blocker_data.get("blockers", []),
                "No blockers detected.",
                "Blocker",
                "blockers"
            )

            item_section(
                "Pending Decisions",
                blocker_data.get("pending_decisions", []),
                "No pending decisions detected.",
                "Decision",
                "decisions"
            )

            item_section(
                "Action Items",
                blocker_data.get("action_items", []),
                "No action items detected.",
                "Action",
                "actions"
            )

    # --------------------------------------------------
    # MODULE 4: MILESTONE 3
    # --------------------------------------------------

    section_header(
        icon("write", 21),
        "Project Intelligence",
        "Generate documentation, assess project health, and ask questions",
        anchor_id="nav-insight-agents",
    )

    tab_docs, tab_health, tab_chat = st.tabs([
        "Documentation Generator",
        "Project Health",
        "Project Assistant"
    ])

    # ----------------------------------------------
    # AGENT 4: DOCUMENTATION GENERATION
    # ----------------------------------------------

    with tab_docs:

        st.subheader("Documentation Generation Agent")

        if st.button(
            "Generate Project Documentation",
            key="generate_documentation",
            type="primary"
        ):

            try:
                with st.spinner(
                    "Generating project documentation..."
                ):

                    st.session_state.documentation_results = (
                        generate_documentation(document_text)
                    )

            except Exception as error:
                st.error(
                    f"Documentation generation failed: {error}"
                )

        documentation = st.session_state.documentation_results

        if documentation is not None:

            item_section(
                "Generated User Stories",
                documentation.get("user_stories", []),
                "No user stories generated.",
                "User story"
            )

            risk_register = documentation.get("risk_register", [])

            st.markdown(
                group_head_html("Risk Register", len(risk_register)),
                unsafe_allow_html=True,
            )

            if risk_register:

                for risk in risk_register:

                    with st.expander(risk["risk_type"]):

                        st.write("**Description:**")
                        st.write(risk["description"])

                        st.write("**Matched keywords:**")
                        st.write(", ".join(risk["matched_keywords"]))

                        st.write("**Status:**", risk["status"])

                        st.write("**Suggested mitigation:**")
                        st.write(risk["mitigation"])

            else:
                st.info("No risks found for the selected document.")

            st.markdown("### Action Items")

            actions = documentation.get("action_items", {})

            item_section(
                "Blockers",
                actions.get("blockers", []),
                "No blockers found.",
                "Blocker",
                "blockers"
            )

            item_section(
                "Pending Decisions",
                actions.get("pending_decisions", []),
                "No pending decisions found.",
                "Decision",
                "decisions"
            )

            item_section(
                "Action Items",
                actions.get("action_items", []),
                "No action items found.",
                "Action",
                "actions"
            )

    # ----------------------------------------------
    # PROJECT HEALTH SCORING
    # ----------------------------------------------

    with tab_health:

        st.subheader("Project Health Scoring")

        if st.button(
            "Calculate Project Health",
            key="calculate_health",
            type="primary"
        ):

            try:
                with st.spinner("Calculating project health..."):

                    st.session_state.health_results = (
                        calculate_project_health(document_text)
                    )

            except Exception as error:
                st.error(f"Health calculation failed: {error}")

        health = st.session_state.health_results

        if health is not None:

            score = health.get("overall_score", 0)
            status = health.get("status", "Unknown")
            assessed_count = health.get("assessed_dimensions")

            st.markdown(
                health_hero_html(
                    "Overall Health Score",
                    f"{score}/100",
                    score,
                    status,
                    f"Based on {assessed_count} of 5 assessed dimensions."
                    if assessed_count is not None else "",
                ),
                unsafe_allow_html=True,
            )

            # An analysis agent failed or returned unusable output: say so
            # instead of silently showing a clean score.
            for agent_error in health.get("agent_errors", []) or []:
                st.warning(str(agent_error))

            st.markdown("### Health Score Breakdown")

            score_dimensions = [
                ("Scope Score", "scope_score", "scope"),
                ("Timeline Score", "timeline_score", "schedule"),
                ("Risk Score", "risk_score", "risk"),
                ("Quality Score", "quality_score", "quality"),
                ("Blocker Score", "blocker_score", "blocker"),
            ]

            dimension_info = health.get("dimension_status", {}) or {}
            dimension_cards = ""

            for label, key, status_key in score_dimensions:

                value = health.get(key)
                info = dimension_info.get(status_key) or {}
                assessed = info.get("assessed", True)
                basis = ""

                # Results saved by an older version may lack a score,
                # and a dimension without evidence has no real score.
                if value is None or not assessed:

                    shown = "Not assessed"
                    width = 0

                    if info.get("basis"):
                        basis = f'<span class="dim-basis">{rich(info["basis"])}</span>'

                else:

                    shown = f"{value}/100"
                    width = max(0, min(int(value), 100))

                dimension_cards += (
                    f'<div class="dim-card"><span class="dim-name">{esc(label)}</span>'
                    f'<span class="dim-value">{esc(shown)}</span>'
                    '<div class="dim-track"><div class="dim-fill" '
                    f'style="width:{width}%;background:var(--accent)"></div></div>'
                    f"{basis}</div>"
                )

            st.markdown(
                f'<div class="dim-grid">{dimension_cards}</div>',
                unsafe_allow_html=True,
            )

            st.markdown("---")

            st.markdown("### Project Assessment")

            assessment = health.get("assessment", {})

            st.markdown("#### Executive Summary")

            if status == "Healthy":

                st.success(
                    "The project is in good condition based on the "
                    "available documentation. Continue monitoring "
                    "progress and managing potential risks."
                )

            elif status == "Moderate Risk":

                st.warning(
                    "The project has moderate risks. Review identified "
                    "timeline issues, dependencies, and blockers "
                    "to avoid possible delivery problems."
                )

            elif status == "High Risk":

                st.warning(
                    "The project has high risk. Review the identified "
                    "risks, timeline issues and blockers soon to avoid "
                    "delivery problems."
                )

            elif status == "Critical":

                st.error(
                    "The project requires immediate attention. "
                    "Review the identified risks and resolve "
                    "blockers as a priority."
                )

            else:

                st.info(
                    "There is insufficient project information "
                    "to provide a complete assessment."
                )

            scope_col, timeline_col = st.columns(2)

            with scope_col:
                list_card(
                    "1. Scope Findings",
                    assessment.get("scope", []),
                    "No scope information available."
                )

                list_card(
                    "3. Blockers and Pending Decisions",
                    assessment.get("blockers", []),
                    "No blockers or pending decisions detected.",
                    "blockers"
                )

            with timeline_col:
                list_card(
                    "2. Timeline and Risk Findings",
                    assessment.get("timeline", []),
                    "No timeline risks detected."
                )

                list_card(
                    "Risk Score Findings",
                    assessment.get("risk", []),
                    "No scored risks to report."
                )

            quality_findings = assessment.get("quality", [])

            if quality_findings:

                list_card(
                    "Quality Findings",
                    quality_findings,
                    "No quality evidence available."
                )

            list_card(
                "4. Suggested Actions",
                assessment.get("recommendations", []),
                "No additional recommendations available.",
                "actions"
            )

    # ----------------------------------------------
    # PROJECT ASSISTANT
    # ----------------------------------------------

    with tab_chat:

        st.subheader("Project Assistant")

        st.markdown(
            """
            <div class="card result">
                <h4>About the assistant</h4>
                <p>Ask questions in plain language and receive
                evidence-based responses from indexed project documents.
                The assistant can help with scope, deliverables,
                timelines, risks, blockers, and next steps.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        list_card(
            "Example questions",
            [
                "What is the project deadline?",
                "What are the main deliverables?",
                "Who is responsible for each task?",
                "What are the biggest risks or blockers?",
            ],
            "",
        )

        if st.session_state.chat_history:

            if st.button("Clear chat", key="clear_chat"):

                st.session_state.chat_history = []
                st.rerun()

        # Display previous conversations

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                st.write(message["content"])

                if message["role"] == "assistant":

                    sources = message.get("sources", [])
                    evidence = message.get("evidence", [])

                    if sources:

                        st.markdown("**Sources:**")

                        for source in sources:
                            st.caption(f"📄 {source}")

                    if evidence:

                        with st.expander("View supporting evidence"):

                            for item in evidence:
                                display_evidence_item(item)

        chat_question = st.chat_input(
            "Ask a question about your project documents...",
            key="project_chat_input",
        )

        if chat_question:

            st.session_state.chat_history.append({
                "role": "user",
                "content": chat_question
            })

            with st.chat_message("user"):
                st.write(chat_question)

            try:

                with st.chat_message("assistant"):

                    with st.spinner("Searching project documents..."):

                        result = answer_project_question(
                            chat_question,
                            n_results=3,
                            filename=selected_document
                        )

                    if isinstance(result, dict):

                        answer = result.get(
                            "answer",
                            "No answer was returned."
                        )

                        sources = result.get("sources", [])
                        evidence = result.get("evidence", [])

                    else:

                        answer = str(result)
                        sources = []
                        evidence = []

                    st.write(answer)

                    if sources:

                        st.markdown("**Sources:**")

                        for source in sources:
                            st.caption(f"📄 {source}")

                    if evidence:

                        with st.expander("View supporting evidence"):

                            for item in evidence:
                                display_evidence_item(item)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "evidence": evidence
                    })

            except Exception as error:

                st.error(
                    f"Could not answer the question: {error}"
                )

    # --------------------------------------------------
    # MODULE 5: MILESTONE 4 - INSIGHTS DASHBOARD
    # --------------------------------------------------

    section_header(
        icon("chart", 21),
        "Insights dashboard",
        "Project health at a glance",
        anchor_id="nav-dashboard",
    )

    from health_score import assess_risk_matrix

    def dash_risk_matrix(risk_records):
        """
        5x5 risk matrix from the actual likelihood and impact of the
        detected risks (see health_score.assess_risk_matrix). It does not
        use the overall health score or simply count risks.
        Criticality bands: Low 1-4, Medium 5-9, High 10-16, Critical 17-25.
        With no detected risks the level is "NONE DETECTED" and the score 0
        (keyword detection finding nothing is not proof of no risk).
        Returns (likelihood, impact, score, level, color, info).
        """

        info = assess_risk_matrix(risk_records or [])

        return (
            info["likelihood"], info["impact"], info["score"],
            info["level"], info["color"], info,
        )



    def dash_radar_svg(factors, center_value):
        """
        Radar chart as inline SVG, any number of axes (five dimensions).
        factors = [(label, value 0-100, assessed)]; 'assessed' may be left
        out (treated as True). Unassessed axes are drawn in grey and
        labelled "no evidence".
        """

        import math

        theme = active_theme()
        width, height = 460, 360
        cx, cy, radius = 230, 178, 110
        label_gap = 26
        count = len(factors)

        def point(index, value, extra=0.0):
            angle = -math.pi / 2 + 2 * math.pi * index / count
            reach = radius * value / 100 + extra
            return cx + reach * math.cos(angle), cy + reach * math.sin(angle)

        parts = [
            f'<svg viewBox="0 0 {width} {height}" width="100%" '
            'xmlns="http://www.w3.org/2000/svg" role="img" '
            'font-family="Inter, sans-serif">'
        ]

        for level in (20, 40, 60, 80, 100):
            ring = " ".join(
                f"{x:.1f},{y:.1f}"
                for x, y in (point(i, level) for i in range(count))
            )
            dash = "" if level == 100 else ' stroke-dasharray="3 3"'
            parts.append(
                f'<polygon points="{ring}" fill="none" '
                f'stroke="{theme["line-strong"]}" stroke-width="1"{dash}/>'
            )
            parts.append(
                f'<text x="{cx + 4}" y="{cy - radius * level / 100 + 3:.1f}" '
                f'font-size="9.5" fill="{theme["muted"]}">{level}</text>'
            )

        for index in range(count):
            x, y = point(index, 100)
            parts.append(
                f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" '
                f'stroke="{theme["line-strong"]}" stroke-width="1"/>'
            )

        shape = " ".join(
            f"{x:.1f},{y:.1f}"
            for x, y in (
                point(i, dash_clamp(factor[1]))
                for i, factor in enumerate(factors)
            )
        )

        parts.append(
            f'<polygon points="{shape}" fill="{theme["accent-soft"]}" '
            f'stroke="{theme["accent"]}" stroke-width="2.5" stroke-linejoin="round"/>'
        )

        for index, factor in enumerate(factors):

            label, value = factor[0], factor[1]
            assessed = factor[2] if len(factor) > 2 else True

            dot_color = dash_score_color(value) if assessed else theme["muted"]
            x, y = point(index, dash_clamp(value))
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" '
                f'fill="{dot_color}" stroke="{theme["card"]}" '
                'stroke-width="1.5"/>'
            )

            # Axis label sits outside the outer ring: a name line plus a
            # score line, anchored by side and nudged by top / bottom so
            # neighbouring labels never overlap.
            lx, ly = point(index, 100, label_gap)
            cos_value = (lx - cx) / (radius + label_gap)
            sin_value = (ly - cy) / (radius + label_gap)
            anchor = (
                "middle" if abs(cos_value) < 0.3
                else "start" if cos_value > 0
                else "end"
            )

            if sin_value < -0.6:
                name_y, score_y = ly - 6, ly + 8
            else:
                name_y, score_y = ly + 2, ly + 16

            score_text = (
                f"{int(round(dash_clamp(value)))}/100"
                if assessed else "no evidence"
            )

            parts.append(
                f'<text x="{lx:.1f}" y="{name_y:.1f}" text-anchor="{anchor}" '
                f'font-size="13" font-weight="600" fill="{theme["text"]}">'
                f'{esc(label)}</text>'
                f'<text x="{lx:.1f}" y="{score_y:.1f}" text-anchor="{anchor}" '
                f'font-size="12" font-weight="600" '
                f'fill="{dash_text_color(dot_color)}">'
                f'{esc(score_text)}</text>'
            )

        parts.append(
            f'<text x="{cx}" y="{cy + 6}" text-anchor="middle" font-size="26" '
            f'font-weight="700" fill="{theme["accent-text"]}">{esc(center_value)}</text>'
            f'<text x="{cx}" y="{cy + 20}" text-anchor="middle" font-size="9" '
            f'fill="{theme["muted"]}">health score</text></svg>'
        )

        return "".join(parts)


    def dash_clamp(value):
        try:
            return max(0.0, min(float(value), 100.0))
        except (TypeError, ValueError):
            return 0.0


    def dash_status_color(status_value):
        theme = active_theme()
        return theme[STATUS_TONES.get(status_value, "accent")]


    def dash_score_color(value):
        theme = active_theme()
        pct = dash_clamp(value)
        return (
            theme["success"] if pct >= 70
            else theme["warning"] if pct >= 40
            else theme["error"]
        )


    def dash_text_color(color):
        """Higher-contrast variant of a status colour, for small text."""
        theme = active_theme()
        return {
            theme[name]: theme[f"{name}-text"]
            for name in ("success", "warning", "error")
        }.get(color, color)


    def dash_kpi_card(label, value="", subtitle="", value_html=None):
        sub = f'<div class="kpi-sub">{esc(subtitle)}</div>' if subtitle else ""
        return (
            '<div class="kpi-card">'
            f'<div class="kpi-label">{esc(label)}</div>'
            f'<div class="kpi-value">{value_html or esc(value)}</div>'
            f'{sub}</div>'
        )


    def dash_factor_list(factors):
        """factors = [(icon, label, value 0-100, assessed)]; assessed optional."""

        rows = ""

        for factor in factors:

            icon, label, value = factor[0], factor[1], factor[2]
            assessed = factor[3] if len(factor) > 3 else True

            pct = dash_clamp(value)
            color = (
                dash_score_color(value) if assessed
                else active_theme()["muted"]
            )
            text_color = dash_text_color(color)
            score_html = (
                f'<b style="color:{text_color}">{int(round(pct))}/100</b>'
                if assessed else
                f'<b style="color:{text_color}">{int(round(pct))}/100 '
                '<span style="font-weight:500;font-size:.78rem">'
                '(no evidence)</span></b>'
            )

            rows += (
                '<div class="factor"><div class="factor-top">'
                f'<span>{icon} {esc(label)}</span>'
                f'{score_html}</div>'
                '<div class="dim-track">'
                f'<div class="dim-fill" style="width:{pct}%;background:{color}"></div>'
                '</div></div>'
            )

        return rows


    def dash_radar_card(factors, status_value, overall_score):
        """
        factors = [(icon, label, value 0-100, assessed)]. Returns the radar
        card HTML. The headline number is the overall health score from the
        health calculation, so it always matches the Health score card.
        """

        score_text = f"{round(dash_clamp(overall_score), 2):g}"
        color = dash_status_color(status_value)

        radar_factors = [
            (factor[1], factor[2], factor[3] if len(factor) > 3 else True)
            for factor in factors
        ]

        return (
            '<div class="dash-card">'
            '<div class="radar-head">'
            '<div class="dash-title" style="margin:0">'
            '🕸️ Project Health Radar – Five Dimensions</div>'
            f'<span class="chip" style="border-color:{color};'
            f'background:{color}1A">Health score {score_text}/100 · '
            f'{esc(status_value)}</span></div>'
            '<div class="radar-wrap">'
            f'<div class="radar-plot">{dash_radar_svg(radar_factors, score_text)}</div>'
            f'<div>{dash_factor_list(factors)}</div>'
            '</div></div>'
        )

    if st.button(
        "Generate Insights Dashboard",
        key="generate_dashboard",
        type="primary"
    ):

        with st.spinner("Building project dashboard..."):

            dashboard_steps = [
                ("scope_results", extract_scope_and_deliverables, "Scope analysis"),
                ("risk_results", detect_project_risks, "Risk analysis"),
                ("blocker_results", identify_blockers_and_actions, "Blocker analysis"),
                ("health_results", calculate_project_health, "Health calculation"),
            ]

            for state_key, agent_function, step_name in dashboard_steps:

                try:
                    st.session_state[state_key] = agent_function(document_text)

                except Exception as error:
                    st.error(f"{step_name} failed: {error}")

    dash_scope = st.session_state.scope_results
    dash_risks = st.session_state.risk_results
    dash_blockers = st.session_state.blocker_results
    dash_health = st.session_state.health_results

    if all(
        result is None
        for result in (dash_scope, dash_risks, dash_blockers, dash_health)
    ):

        st.info("Click 'Generate Insights Dashboard' to begin.")

    else:

        blocker_count = len((dash_blockers or {}).get("blockers", []))
        decision_count = len((dash_blockers or {}).get("pending_decisions", []))
        action_count = len((dash_blockers or {}).get("action_items", []))
        dash_risk_records = unique_risk_records(dash_risks)
        risk_count = len(dash_risk_records)

        # ---- Health scoring module: KPI cards + radar ----

        if dash_health is not None:

            health_status = dash_health.get("status", "Unknown")
            health_overall = dash_clamp(dash_health.get("overall_score", 0))

            dimension_status = dash_health.get("dimension_status", {})

            def dash_dimension(icon, label, score_key, status_key):
                """(icon, label, score, assessed) for one health dimension."""

                value = dash_health.get(score_key)
                info = dimension_status.get(status_key)

                # Results saved before the five-dimension upgrade have no
                # score for the new dimensions: show them as not assessed.
                if value is None:
                    return (icon, label, 50, False)

                assessed = info.get("assessed", True) if info else True
                return (icon, label, dash_clamp(value), assessed)

            health_factors = [
                dash_dimension("📅", "Schedule", "timeline_score", "schedule"),
                dash_dimension("🎯", "Scope", "scope_score", "scope"),
                dash_dimension("⚠️", "Risk", "risk_score", "risk"),
                dash_dimension("✅", "Quality", "quality_score", "quality"),
                dash_dimension("🚧", "Blockers", "blocker_score", "blocker"),
            ]

            st.markdown(
                '<div class="dash-title">Project health scoring</div>',
                unsafe_allow_html=True,
            )

            kpi_health, kpi_risk, kpi_level = st.columns(3)

            kpi_health.markdown(
                dash_kpi_card(
                    "Health score",
                    f"{round(health_overall, 2):g}/100",
                    health_status,
                ),
                unsafe_allow_html=True,
            )

            if dash_risks is not None:

                # Risk score and criticality come from the likelihood and
                # impact of the detected risks, not from the health score.
                (
                    risk_likelihood, risk_impact, risk_total,
                    risk_level, risk_level_color, risk_info,
                ) = dash_risk_matrix(dash_risk_records)

                if risk_info.get("risk_count", 0) == 0:
                    risk_sub = "None detected · keyword-based"
                else:
                    risk_sub = f"L{risk_likelihood} × I{risk_impact}"

                    if risk_info["estimated_count"]:
                        risk_sub += " · partly estimated"

                kpi_risk.markdown(
                    dash_kpi_card(
                        "Risk score (L × I)",
                        f"{risk_total}/25",
                        risk_sub,
                    ),
                    unsafe_allow_html=True,
                )

                kpi_level.markdown(
                    dash_kpi_card(
                        "Criticality",
                        value_html=(
                            '<span class="level-badge" '
                            f'style="background:{risk_level_color}22;'
                            f'border-color:{risk_level_color}">'
                            f'{esc(risk_level)}</span>'
                        ),
                    ),
                    unsafe_allow_html=True,
                )

            else:

                kpi_risk.markdown(
                    dash_kpi_card("Risk score (L × I)", "—", "Run risk analysis"),
                    unsafe_allow_html=True,
                )

                kpi_level.markdown(
                    dash_kpi_card("Criticality", "—"),
                    unsafe_allow_html=True,
                )

            st.markdown(
                dash_radar_card(health_factors, health_status, health_overall),
                unsafe_allow_html=True,
            )

        else:
            st.info("Health score not calculated yet.")

        # ---- Key numbers ----

        tile_cols = st.columns(4)
        tile_cols[0].markdown(stat_tile("Risks", risk_count), unsafe_allow_html=True)
        tile_cols[1].markdown(stat_tile("Blockers", blocker_count), unsafe_allow_html=True)
        tile_cols[2].markdown(stat_tile("Decisions", decision_count), unsafe_allow_html=True)
        tile_cols[3].markdown(stat_tile("Actions", action_count), unsafe_allow_html=True)

        st.write("")

        # ---- Risks + action items ----

        risk_col, action_col = st.columns(2)

        with risk_col:

            st.markdown(
                f'<div class="dash-title">Risks ({risk_count})</div>',
                unsafe_allow_html=True,
            )

            if dash_risk_records:

                for risk in dash_risk_records[:5]:
                    st.markdown(risk_row_html(risk), unsafe_allow_html=True)

                if len(dash_risk_records) > 5:
                    with st.expander(
                        f"Show {len(dash_risk_records) - 5} more risks"
                    ):
                        for risk in dash_risk_records[5:]:
                            st.markdown(
                                risk_row_html(risk),
                                unsafe_allow_html=True,
                            )

            elif dash_risks is None:
                st.info("Not analyzed yet.")

            else:
                st.info("No risks found.")

        with action_col:

            st.markdown('<div class="dash-title">Next steps</div>', unsafe_allow_html=True)

            if dash_blockers is not None:

                list_card(
                    "Action items",
                    dash_blockers.get("action_items", [])[:3],
                    "None.",
                    "actions"
                )

                list_card(
                    "Blockers",
                    dash_blockers.get("blockers", [])[:3],
                    "None.",
                    "blockers"
                )

                list_card(
                    "Pending decisions",
                    dash_blockers.get("pending_decisions", [])[:3],
                    "None.",
                    "decisions"
                )

            else:
                st.info("Not analyzed yet.")

            if dash_health is not None:

                list_card(
                    "Recommended actions",
                    dash_health.get("assessment", {}).get("recommendations", [])[:5],
                    "No additional recommendations.",
                    "actions"
                )



# Fill the overview tiles once the whole run has finished,
# so they always reflect the latest session state.
render_overview(overview_slot)
render_topbar(topbar_slot)
