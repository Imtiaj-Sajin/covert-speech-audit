"""Write framework/framework_v2b_aligned_decoding_5datasets.drawio: the validity-audit framework of the JNE paper.

Left to right: open datasets -> decoding pipeline fitted on training data only -> held-out evaluation
and statistics -> the checks every imagined-speech result must pass -> decision. Editable in draw.io;
export with code/export_drawio.py.

    python code/make_framework_v2.py framework/framework_v2b_aligned_decoding_5datasets.drawio
"""
import html
import sys

INK, MUTED = "#1f1f1e", "#6b6a63"
BLUE, ORANGE, GREEN, GREY, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#d9d8d2", "#eda100"
cells, n = [], [1]


def box(x, y, w, h, text, fill="#ffffff", stroke=MUTED, font=11, bold=False, color=INK, rounded=1, dashed=0):
    n[0] += 1
    style = (f"rounded={rounded};whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontColor={color};"
             f"fontSize={font};fontStyle={1 if bold else 0};arcSize=8;dashed={dashed};spacing=4;")
    cells.append(f'<mxCell id="c{n[0]}" value="{html.escape(text)}" style="{style}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return f"c{n[0]}"


def text(x, y, w, h, s, font=11, bold=False, color=INK, align="left"):
    n[0] += 1
    style = f"text;html=1;align={align};verticalAlign=middle;fontSize={font};fontStyle={1 if bold else 0};fontColor={color};whiteSpace=wrap;"
    cells.append(f'<mxCell id="c{n[0]}" value="{html.escape(s)}" style="{style}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


def arrow(a, b, label="", dashed=0, color=INK, extra=""):
    n[0] += 1
    style = f"endArrow=block;endFill=1;html=1;strokeColor={color};strokeWidth=1.5;dashed={dashed};fontSize=10;fontColor={MUTED};{extra}"
    cells.append(f'<mxCell id="c{n[0]}" value="{html.escape(label)}" style="{style}" edge="1" parent="1" source="{a}" target="{b}">'
                 f'<mxGeometry relative="1" as="geometry"/></mxCell>')


# column titles
for x, t in [(20, "1  Open datasets"), (230, "2  Decoding (fitted on training data only)"), (500, "3  Evaluation and statistics"),
             (770, "4  Confound checks"), (1040, "5  Decision")]:
    text(x, 10, 250, 24, t, font=12, bold=True)

# 1 datasets
ds = [("MEG picture naming", "7 participants, 6 objects\npicture, action, silent, overt"),
      ("Nieto EEG", "10 participants, 4 words\narrow cue, inner speech"),
      ("FEIS EEG", "21 participants, 16 phonemes\nheard, imagined, spoken"),
      ("KaraOne EEG", "14 participants, 11 prompts\nrest, prompt, imagined, spoken"),
      ("Chisco EEG", "5 participants, 39 categories\nread, imagine (large-scale)")]
if "--no-chisco" in sys.argv:
    ds = ds[:4]
dbox = []
for i, (name, sub) in enumerate(ds):
    dbox.append(box(20, 45 + i * 74, 190, 64, f"<b>{name}</b><br><font color='{MUTED}'>{sub.replace(chr(10), '<br>')}</font>",
                    fill="#f7f7f5", font=10))
data_join = box(20, 45 + len(ds) * 74 + 6, 190, 40, "trials, blocks or sessions;<br>windows: rest, cue, imagined, overt", fill="#ffffff", font=10)

# 2 decoding
pre = box(230, 45, 250, 74, "<b>Preprocessing</b><br>1-40 Hz band-pass (zero-phase; causal as control)<br>bad channels, scaling, rejection",
          font=10)
feat = box(230, 135, 250, 64, "<b>Features</b><br>time-locked (100 ms bins) or band power (5 bands)", font=10)
dec = box(230, 215, 250, 90, "<b>Decoders</b><br>shrinkage LDA<br>aligned decoder: Euclidean alignment +<br>model chosen inside training blocks<br>deep networks (EEGNet, Conformer, ...)",
          fill="#fdf0ea", stroke=ORANGE, font=10)
ctrl = box(230, 320, 250, 64, "<b>Positive controls</b><br>cue / picture and overt speech<br>decoded with the same pipeline", fill="#eaf2fc", stroke=BLUE, font=10)
arrow(pre, feat); arrow(feat, dec); arrow(dec, ctrl)

# 3 evaluation
split = box(500, 45, 250, 74, "<b>Held-out splits</b><br>leave-one-block / session out<br>(KaraOne: blocks within each section)", font=10)
leak = box(500, 135, 250, 64, "<b>Leakage test</b><br>random split of 1 s segments<br>vs. segments held out by block", fill="#e8f7f1", stroke=GREEN, font=10)
stats = box(500, 215, 250, 90, "<b>Statistics</b><br>label permutations on saved predictions<br>(whole trials; within block x section)<br>group-level test vs. each null mean<br>Holm within each dataset",
            font=10)
metric = box(500, 320, 250, 64, "<b>Metric</b><br>balanced accuracy; majority-class rate<br>reported for unbalanced tasks", font=10)
arrow(split, leak); arrow(leak, stats); arrow(stats, metric)

# 4 checks
checks = [("C1  rest / pre-cue", "must be at chance"), ("C2  cue -> imagined", "cue-trained decoder must not transfer"),
          ("C3  eyes and muscles", "EOG/EMG alone must not decode;\ndecoding must survive regressing them out"),
          ("C4  overt -> imagined", "overt-trained decoder must not transfer"),
          ("Filter control", "repeat with causal filter"), ("Drift control", "repeat within sections of the session"),
          ("Sensitivity", "planted codes of known strength\nmust be detected")]
cbox = []
for i, (name, sub) in enumerate(checks):
    h = 50 if "\n" in sub else 42
    y = 45 + sum((50 if "\n" in s else 42) + 8 for _, s in checks[:i])
    cbox.append(box(770, y, 250, h, f"<b>{name}</b><br><font color='{MUTED}'>{sub.replace(chr(10), '<br>')}</font>",
                    fill="#fff8e6", stroke=YELLOW, font=10))

# 5 decision
q = box(1040, 160, 150, 70, "<b>all checks pass<br>after correction?</b>", fill="#ffffff", stroke=INK, font=11, rounded=1)
yes = box(1040, 270, 150, 60, "<b>imagined speech<br>decoded</b>", fill="#e8f7f1", stroke=GREEN, font=11)
no = box(1040, 360, 150, 70, "report the source:<br>cue, eyes, articulation,<br>filter, drift, leakage", fill="#fdf0ea", stroke=ORANGE, font=10)
arrow(q, yes, "yes")
arrow(q, no, "no", extra="edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.5;entryX=1;entryY=0.5;")

# flows between columns
SIDE = "edgeStyle=orthogonalEdgeStyle;exitX=1;exitY=0.5;entryX=0;entryY=0.5;"
arrow(data_join, pre, extra=SIDE)
for d in dbox:
    pass
arrow(ctrl, split, extra=SIDE)
arrow(metric, cbox[0], extra=SIDE)
arrow(cbox[-1], q, extra=SIDE)
text(20, 470, 1190, 24, "Every fitted step uses training data only; every number is computed from saved per-trial predictions, identically for every dataset.",
     font=10, color=MUTED, align="center")

xml = ('<mxfile host="app.diagrams.net"><diagram name="framework v2" id="v2"><mxGraphModel dx="1200" dy="600" grid="0" '
       'gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="0" pageScale="1" math="0" shadow="0">'
       '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
open(sys.argv[1], "w", encoding="utf-8").write(xml)
print("wrote", sys.argv[1], len(cells), "cells")
