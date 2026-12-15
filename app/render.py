"""HTML rendering for the app: sentences with highlighted entities and error marks.
Pure Python (no Gradio), so it is unit-tested in CI."""
import html

# Colors (validated reference palette): entity types and model families
TYPE_COLOR = {"Chemical": "#257de0", "Disease": "#f47230"}
TYPE_BG = {"Chemical": "#dcebfb", "Disease": "#fde6d9"}
FAMILY_COLOR = {"encoder": "#257de0", "llm-local": "#f47230", "llm-hosted": "#00b894", "other": "#666666"}
BERTBASE_COLOR = "#6b7a99"  # general-domain encoder, shown apart from PubMedBERT
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def fmt_ms(ms):
    """Milliseconds for display: '4.8 ms', '159 ms', or '–' when unknown."""
    if ms is None:
        return "–"
    return f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms"


def highlight_html(tokens, pred_spans, gold_spans=None):
    """One sentence as HTML: predicted entities colored by type; with gold given, wrong
    predictions get a dashed border and a ✗, and missed gold entities are listed after."""
    pred = {tuple(s) for s in pred_spans}
    gold = {tuple(s) for s in gold_spans} if gold_spans is not None else None
    starts = {}
    for sp in sorted(pred, key=lambda sp: (sp[1], -sp[2])):
        starts.setdefault(sp[1], sp)            # overlapping spans: show the longest
    out, i = [], 0
    while i < len(tokens):
        s = starts.get(i)
        if s:
            t, a, b = s
            color, bg = TYPE_COLOR.get(t, INK2), TYPE_BG.get(t, GRID)
            text = html.escape(" ".join(tokens[a:b]))
            wrong = gold is not None and s not in gold
            border = f"2px dashed {color}" if wrong else f"1px solid {color}"
            mark = " ✗" if wrong else ""
            out.append(f'<span title="{t}{" (not in the answer key)" if wrong else ""}" '
                       f'style="background:{bg};border:{border};border-radius:4px;'
                       f'padding:1px 4px;margin:0 1px;color:{INK}">{text}'
                       f'<sup style="color:{INK2};font-size:0.7em"> {t[:4]}{mark}</sup></span>')
            i = b
        else:
            out.append(html.escape(tokens[i]))
            i += 1
    body = " ".join(out)
    if gold is not None:
        missed = sorted(gold - pred, key=lambda s: s[1])
        if missed:
            items = ", ".join(f'<b>{html.escape(" ".join(tokens[a:b]))}</b> ({t})' for t, a, b in missed)
            body += f'<div style="color:{INK2};font-size:0.85em;margin-top:4px">Missed: {items}</div>'
    return body


def card(title, subtitle, body):
    """A bordered box with a title line, used for one model's output."""
    return (f'<div style="border:1px solid {GRID};border-radius:8px;padding:10px 14px;margin:8px 0">'
            f'<div style="font-weight:600;color:{INK}">{html.escape(title)} '
            f'<span style="font-weight:400;color:{INK2};font-size:0.85em">{html.escape(subtitle)}</span></div>'
            f'<div style="line-height:2.0;margin-top:4px">{body}</div></div>')


LEGEND = (f'<div style="color:{INK2};font-size:0.9em">'
          f'<span style="background:{TYPE_BG["Chemical"]};border:1px solid {TYPE_COLOR["Chemical"]};'
          f'border-radius:4px;padding:1px 4px">Chemical</span> '
          f'<span style="background:{TYPE_BG["Disease"]};border:1px solid {TYPE_COLOR["Disease"]};'
          f'border-radius:4px;padding:1px 4px">Disease</span> &nbsp; dashed border + ✗ = not in the '
          f'answer key (wrong entity, wrong type or wrong boundary) &nbsp; "Missed" = in the answer key, '
          f'not found</div>')
