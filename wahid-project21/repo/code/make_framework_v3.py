"""Framework v3 for the JNE paper: the layout, palette and typography of the v1 diagram (MEG paper),
with the content of the aligned decoder and the confound-control framework.

Reads framework/framework_v1_confound_invariant.drawio, replaces the text of each box (geometry and
styles unchanged except where noted) and writes the v3 source; export with code/export_drawio.py.

    python code/make_framework_v3.py framework/framework_v3_aligned_decoding.drawio
"""
import html
import re
import sys

SRC = "framework/framework_v1_confound_invariant.drawio"
S = '<span style="font-size:14px">'
NEW = {
    "ttl1": '<b>One trial</b> <i>- 4 datasets, 52 participants (MEG and EEG)</i>',
    "pic": f'<b>cue</b><br>{S}picture, arrow, word</span>',
    "act": f'<b>preparation</b><br>{S}imagery or fixation</span>',
    "sil": f'<b>imagined speech</b><br>{S}say it inwardly</span>',
    "ovt": f'<b>overt speech</b><br>{S}say it aloud</span>',
    "t0": "", "t2": "", "t4": "", "t6": "", "t8": "",
    "carry": f'<b>C2 cue transfer</b><br>{S}a decoder trained on the cue<br>must not decode the imagined<br>window (carryover of the cue)</span>',
    "artic": f'<b>C3, C4 eyes, muscles, speech</b><br>{S}EOG/EMG alone must not decode;<br>a decoder trained on overt speech<br>must not transfer</span>',
    "prep": "<i>all fitted steps use<br>training data only</i>",
    "enc": f'<b>AlignEEG</b><br>{S}Euclidean alignment<br>+ model chosen inside training data</span>',
    "hy": "class<br>balanced accuracy",
    "hr": "positive controls<br>cue and overt speech",
    "evalttl": "<b>How a result is judged</b>",
    "splits": f'<b>Held-out splits</b><br>{S}blocks or sessions held out<br>random 1 s segments: leakage test<br>within sections: drift control</span>',
    "stats": f'<b>Statistics</b><br>{S}trial-level permutations, Holm;<br>planted codes measure sensitivity</span>',
    "checks": ('<b>Confound checks</b><div style="text-align:left;font-size:14px">&#9744; C1 rest window at chance<br>'
               '&#9744; C2 no cue transfer<br>&#9744; C3 no eye or muscle route<br>&#9744; C4 no overt transfer<br>'
               '&#9744; holds with a causal filter</div>'),
    "yes": "<b>imagined speech<br>decoded</b>",
    "no": "report the source",
}
EDGE_LABELS = {"a_carry": "check", "a_artic": "check"}

t = open(SRC, encoding="utf-8").read()
for cid, val in {**NEW, **EDGE_LABELS}.items():
    pat = re.compile(r'(<mxCell id="%s"[^>]*?value=")([^"]*)(")' % re.escape(cid))
    assert pat.search(t), cid
    t = pat.sub(lambda m: m.group(1) + html.escape(val, quote=True) + m.group(3), t, count=1)
# taller checks box (five items) and the decision moved down to make room
GEOM = {"checks": dict(height=128), "dec": dict(y=342), "yes": dict(y=324), "no": dict(y=386)}
for cid, kv in GEOM.items():
    i = t.index('<mxCell id="%s"' % cid)
    j = t.index("<mxGeometry", i)
    k = t.index(">", j)
    geo = t[j:k]
    for key, val in kv.items():
        geo = re.sub(r'%s="[^"]*"' % key, '%s="%s"' % (key, val), geo)
    t = t[:j] + geo + t[k:]
open(sys.argv[1], "w", encoding="utf-8").write(t)
print("wrote", sys.argv[1])
