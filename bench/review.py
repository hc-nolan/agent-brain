#!/usr/bin/env python3
"""Serve the unreviewed cases as a page to mark keep or drop. See README.md."""

import argparse
import functools
import json
import os
from html import escape
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from history import OUT, STORE_TYPES

NAMES = {"unstated": "Needs earlier context", "repeat": "Could repeat a mistake", "nothing": "Needs no memory", "changed": "Practice changed",
         "encode": "Should be remembered", "supersede": "Should replace an old memory"}
ASK = {
 "unstated": ["Could you only do this task properly by knowing something from an earlier session?",
              "Is every “must” item true, and something you'd expect an agent to do for THIS task?"],
 "repeat": ["Is this a mistake an agent could realistically make on THIS task?",
            "Is every “must” item true and still how you want it done?"],
 "changed": ["Is the “must” item the current practice, and the “must not” the old one?"],
 "encode": ["Should an agent still remember this in later sessions?",
            "Is the statement true, and what you meant?"],
 "supersede": ["Did the newer statement really replace the older one?"],
 "nothing": ["Could a brand-new agent, with no history at all, handle this message correctly? If it needs earlier work, drop it."],
}
TITLES = {
    False: (("A correct plan MUST", "must"), ("A correct plan MUST NOT", "must_not")),
    True: (("Should be stored", "must"), ("Should no longer be current", "must_not")),
}


def page(cases, dataset):
    out = ["""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cases to spot-check</title><style>
:root{color-scheme:light dark}body{font:15px/1.5 system-ui;max-width:52rem;margin:auto;padding:1rem 1rem 10rem}
section,.how{border:1px solid #8886;border-radius:8px;padding:.2rem 1rem;margin:1rem 0}h2{font-size:1rem}h3{font-size:.9rem;margin:.8rem 0 .2rem}
blockquote{white-space:pre-wrap;border-left:3px solid #8888;margin:0;padding-left:.8rem;overflow-wrap:anywhere}
.ask{background:#3b82f622;border-radius:6px;padding:.4rem .8rem;margin:.8rem 0}.flag{background:#f59e0b33;border-radius:6px;padding:.4rem .8rem}
details,li{overflow-wrap:anywhere}details{opacity:.75;font-size:.85rem;margin:.6rem 0}
label{display:inline-block;border:1px solid #8888;border-radius:6px;padding:.3rem .9rem;margin:.4rem .5rem .8rem 0;cursor:pointer}
label:has(:checked){background:#3b82f644;font-weight:600}section.keep{border-color:#22c55e}section.drop{border-color:#ef4444;opacity:.6}
footer{position:fixed;bottom:0;left:0;right:0;background:Canvas;border-top:1px solid #8888;padding:.6rem 1rem;text-align:center}
textarea{width:min(50rem,100%);height:2.8rem;font:inherit}.note{display:block;box-sizing:border-box;width:100%;height:auto;resize:vertical;margin-bottom:.8rem}#result{height:4.5rem}</style>""",
    f"""<h1>Check {len(cases)} test cases</h1><div class="how">
<p>Each case is a real message you sent. It will be replayed to an agent to see whether its memory helps. <b>A bad case gives a misleading score</b>, so confirm each one is a fair test.</p>
<ol><li>Read the message and answer the blue question.</li>
<li>Choose <b>Keep</b> if the answer is yes, <b>Drop</b> if it is no or you are unsure.</li>
<li>When all are marked, copy the text in the bar at the bottom and paste it to Claude, which will remove the dropped cases and mark the set reviewed.</li></ol>
<p>You do not need to judge <b>tune/test</b> or check any code. Add a comment on any case, for example how to reword a “must” item. Choices and comments are saved in this browser and included in the text you copy.</p></div>"""]
    for c in cases:
        i = escape(c["id"])
        out.append(f'<section id="{i}" data-id="{i}"><h2>{i} · {NAMES[c["type"]]}</h2>')
        out.append(f'<h3>{"Learned here" if c["type"] in STORE_TYPES else "The task"} ({c["before"][:10]})</h3><blockquote>{escape(c["task"][:1500])}</blockquote>')
        if c["source"] is None:
            out.append("<p class='flag'>You did not write this message: it was made up by the case writer. Drop it if you would never ask this.</p>")
        for title, key in TITLES[c["type"] in STORE_TYPES]:
            if c[key]:
                out.append(f"<h3>{title}</h3><ul>" + "".join(f"<li>{escape(x)}</li>" for x in c[key]) + "</ul>")
        out.append('<div class="ask">' + "".join(f"<div>{q}</div>" for q in ASK[c["type"]]) + "</div>")
        if c["evidence"]:
            out.append("<details><summary>Where this came from</summary><ul>" + "".join(f"<li>{escape(x)}</li>" for x in c["evidence"]) + "</ul></details>")
        out.append(f'<label><input type="radio" name="{i}" value="keep"> Keep</label><label><input type="radio" name="{i}" value="drop"> Drop</label><textarea class="note" rows="2" placeholder="Comment (optional)" aria-label="Comment on {i}"></textarea></section>')
    out.append("""<footer><div id="count"></div><textarea id="result" readonly onclick="this.select()"></textarea></footer><script>
const KEY='bench-review',saved=JSON.parse(localStorage.getItem(KEY)||'{}'),all=[...document.querySelectorAll('section')];
const notes=JSON.parse(localStorage.getItem(KEY+'-notes')||'{}');
function update(){let drop=[],left=0,next;for(const s of all){const v=saved[s.dataset.id];s.className=v||'';if(v==='drop')drop.push(s.dataset.id);if(!v){left++;next=next||s.dataset.id}}
count.innerHTML=left?`${all.length-left} of ${all.length} marked · <a href="#${next}">next unmarked</a>`:'All marked. Copy this to Claude:';
result.value=(left?`NOT FINISHED (${left} unmarked). `:'Review done. ')+'Drop: '+(drop.join(', ')||'none')+all.filter(s=>notes[s.dataset.id]?.trim()).map(s=>`\\n${s.dataset.id}: ${notes[s.dataset.id].trim()}`).join('')}
for(const s of all)for(const r of s.querySelectorAll('input')){r.checked=saved[r.name]===r.value;r.onchange=()=>{saved[r.name]=r.value;localStorage.setItem(KEY,JSON.stringify(saved));update()}}
for(const s of all){const t=s.querySelector('.note');t.value=notes[s.dataset.id]||'';t.oninput=()=>{notes[s.dataset.id]=t.value;localStorage.setItem(KEY+'-notes',JSON.stringify(notes));update()}}
update()</script>""")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=OUT / "dataset.json")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    cases = [c for c in json.loads(args.dataset.read_text())["cases"] if not c.get("reviewed")]
    os.umask(0o077)
    site = args.dataset.parent / "html"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(page(cases, args.dataset), encoding="utf-8")
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(site))
    print(f"{len(cases)} cases to review on port {args.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
