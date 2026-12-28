"""Shared styles and small building blocks."""

from html import escape

import streamlit as st

from healthpredict.fields import Number
from healthpredict.predict import judge, usual_range

OUTSIDE = ("High", "Low", "Abnormal", "Present")

STYLES = """
<style>
.stApp {
  --sheet: light-dark(#FFFFFF, #1B1E2C);
  --ink: light-dark(#1C2340, #E9EBF5);
  --muted: light-dark(#596080, #A3A9C2);
  --line: light-dark(#D5DAE8, #363C52);
  --track: light-dark(#E3E7F1, #2C3146);
  --accent: light-dark(#4F5DD6, #A9B3FF);
  --good: light-dark(#17663F, #8FE0B4);   --good-bg: light-dark(#DFF3E8, #173527);
  --watch: light-dark(#7F4B00, #F5C878);  --watch-bg: light-dark(#FCEBCB, #3A2B10);
  --alert: light-dark(#A3201A, #FFB1AA);  --alert-bg: light-dark(#FBE3E1, #42201E);
}
.block-container { padding: 5rem 2rem 3rem; max-width: 100%; }

[class*="st-key-sheet"] { background: var(--sheet); border: 1px solid var(--line); border-radius: 12px; padding: 1.25rem 1.5rem 1.5rem; }
[class*="st-key-sheet"] h2 { padding: 0 0 .6rem; }

.hp-name { display: flex; justify-content: space-between; align-items: center; gap: .5rem; min-height: 1.6rem; font-weight: 500; line-height: 1.3; }
.hp-name small { color: var(--muted); font-weight: 400; font-size: .8rem; white-space: nowrap; }
.hp-about { color: var(--muted); font-size: .8rem; line-height: 1.45; }
.hp-tag { font-size: .75rem; font-weight: 500; line-height: 1; padding: .3rem .5rem; border-radius: 5px; white-space: nowrap; }
.hp-tag.ok { color: var(--good); background: var(--good-bg); }
.hp-tag.out { color: var(--watch); background: var(--watch-bg); }

.hp-bar { position: relative; height: 2.3rem; }
.hp-bar i { position: absolute; top: .45rem; left: 0; right: 0; height: .5rem; border-radius: .25rem; background: var(--track); }
.hp-bar i + i { left: 33.33%; right: 33.33%; border-radius: 0; background: light-dark(#8FCFAE, #2F7A55); }
.hp-bar b { position: absolute; top: .1rem; width: .25rem; height: 1.2rem; margin-left: -.125rem; border-radius: 2px; background: var(--ink); box-shadow: 0 0 0 2px var(--sheet); }
.hp-bar span { position: absolute; top: 1.15rem; transform: translateX(-50%); font-size: .72rem; color: var(--muted); }

[data-testid="stBaseButton-segmented_controlActive"] { color: var(--accent) !important; }
.st-key-kidney__sg button { padding-inline: .3rem; min-width: 0; flex: 1 1 0; }

.hp-verdict { border-radius: 8px; padding: 1rem 1.1rem; }
.hp-verdict strong { display: block; font-size: 1.2rem; font-weight: 600; line-height: 1.3; }
.hp-verdict p { margin: .35rem 0 0; font-size: .87rem; line-height: 1.5; }
.hp-verdict.signs { color: var(--alert); background: var(--alert-bg); }
.hp-verdict.unclear { color: var(--watch); background: var(--watch-bg); }
.hp-verdict.none { color: var(--good); background: var(--good-bg); }

.hp-score { position: relative; height: 3.4rem; font-size: .75rem; color: var(--muted); }
.hp-score i { position: absolute; top: .5rem; height: .6rem; }
.hp-score b { position: absolute; top: .1rem; width: .3rem; height: 1.4rem; margin-left: -.15rem; border-radius: 2px; background: var(--ink); box-shadow: 0 0 0 2px var(--sheet); }
.hp-score span { position: absolute; top: 1.6rem; text-align: center; line-height: 1.2; }

.stApp ul.hp-list { list-style: none; margin: 0; padding: 0; font-size: .87rem; }
.stApp ul.hp-list li { display: grid; grid-template-columns: 1fr auto 5.2rem; gap: .6rem; align-items: center; margin: 0; padding: .4rem 0; border-top: 1px solid var(--line); }
.hp-list li > :last-child { justify-self: end; }
.hp-list em { font-style: normal; color: var(--muted); }
.hp-small { color: var(--muted); font-size: .8rem; line-height: 1.5; margin: 0; }

.stApp ul.hp-steps { display: grid; gap: .6rem; margin: 0; padding: 0; list-style: none; }
.stApp ul.hp-steps li { display: grid; grid-template-columns: 1fr auto; gap: .3rem .75rem; margin: 0; font-size: .9rem; }
.hp-steps i { grid-column: 1 / -1; height: .35rem; border-radius: .2rem; background: var(--track); overflow: hidden; }
.hp-steps i::before { content: ""; display: block; height: 100%; width: var(--done); background: var(--accent); }

.hp-hero { max-width: 34rem; }
.hp-hero h1 { font-size: clamp(1.9rem, 3.4vw, 2.9rem); line-height: 1.15; padding: 0; margin: 0 0 1rem; }
.hp-hero p { font-size: 1.05rem; line-height: 1.6; color: var(--muted); margin: 0; }
.hp-demo { display: grid; gap: 1.1rem; }

[class*="st-key-sheet-go"] { position: relative; }
[class*="st-key-sheet-go"]:hover, [class*="st-key-sheet-go"]:focus-within { border-color: var(--accent); }
[class*="st-key-sheet-go"] a::after { content: ""; position: absolute; inset: 0; }
[class*="st-key-sheet-go"] a p { color: var(--accent); font-weight: 500; }
[class*="st-key-sheet-go"] [data-testid="stElementContainer"]:has(a), [class*="st-key-sheet-go"] [data-testid="stPageLink"], [class*="st-key-sheet-go"] a { position: static; padding-left: 0; background: none; }

.st-key-phone-menu { display: none; }
@media (max-width: 767.98px) {
  .st-key-phone-menu { display: flex; border-bottom: 1px solid var(--line); padding-bottom: .5rem; }
  .st-key-phone-menu a { padding: .45rem .5rem; }
  .st-key-phone-menu a p { font-size: .87rem; }
  [data-testid="stSidebar"], [data-testid="stExpandSidebarButton"] { display: none; }
}

[data-testid="stColumn"]:has(.st-key-sheet-result) { position: sticky; top: 4.5rem; align-self: flex-start; }
@media (max-width: 900px) {
  .block-container { padding: 4rem 1rem 2rem; }
  [class*="st-key-sheet"] { padding: 1rem; }
  [data-testid="stHorizontalBlock"]:has(> * .st-key-sheet-result) { flex-direction: column; }
  [data-testid="stHorizontalBlock"]:has(> * .st-key-sheet-result) > [data-testid="stColumn"] { width: 100%; flex: none; }
  [data-testid="stColumn"]:has(.st-key-sheet-result) { position: static; order: -1; }
}
</style>
"""


def add_styles():
    st.html(STYLES)


def state_key(check, f):
    return f"{check.key}__{f.key}"


def show_number(f, value):
    text = f"{value:,.{f.decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text and f.decimals > 2 else text


def tag(word):
    if word is None:
        return ""
    return f'<span class="hp-tag {"out" if word in OUTSIDE else "ok"}">{escape(word)}</span>'


def name_line(f, word):
    unit = f" <small>{escape(f.unit)}</small>" if isinstance(f, Number) and f.unit else ""
    return f'<div class="hp-name"><span>{escape(f.label)}{unit}</span>{tag(word)}</div>'


def range_bar(check, f, value):
    """The usual range is always the middle third, so every bar reads the same way."""
    usual = usual_range(check, f)
    if usual is None:
        return ""
    low, high = usual
    mark = ""
    said = f"{check.range_word.capitalize()} range {show_number(f, low)} to {show_number(f, high)}."
    if value is not None:
        spot = min(98.5, max(1.5, 100 / 3 * (1 + (value - low) / (high - low))))
        mark = f'<b style="left:{spot:.1f}%"></b>'
        said += f" This value is {show_number(f, value)}."
    return (
        f'<div class="hp-bar" role="img" aria-label="{escape(said)}"><i></i><i></i>{mark}'
        f'<span style="left:33.33%">{show_number(f, low)}</span><span style="left:66.67%">{show_number(f, high)}</span></div>'
    )


def judged(check, values):
    """(field, value, word) for every value that can be compared with a range."""
    rows = [(f, values[f.key], judge(check, f, values[f.key])) for f in check.fields]
    return [row for row in rows if row[2] is not None]


def value_list(rows):
    items = "".join(
        f"<li><span>{escape(f.label)}</span>"
        f"<em>{show_number(f, value) if isinstance(f, Number) else escape(value) if value.isdigit() else ''}</em>{tag(word)}</li>"
        for f, value, word in rows
    )
    return f'<ul class="hp-list">{items}</ul>'
