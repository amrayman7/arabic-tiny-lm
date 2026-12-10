#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bundle the chat into ONE self-contained HTML file.

The weights are base64-inlined, so chat.html needs no server, no fetch and no
network: open it from disk, from a USB stick, or drop it on any static host.
(Two files also work: index.html + engine.js + model.bin, served over http.)

  python3 build_standalone.py            # writes web/chat.html
"""
import base64
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "docs")

with open(os.path.join(WEB, "model.bin"), "rb") as f:
    b64 = base64.b64encode(f.read()).decode("ascii")
with open(os.path.join(WEB, "model.json"), encoding="utf-8") as f:
    meta = json.load(f)
with open(os.path.join(WEB, "engine.js"), encoding="utf-8") as f:
    engine = f.read()
with open(os.path.join(WEB, "index.html"), encoding="utf-8") as f:
    page = f.read()

data_script = (
    "<script>\n"
    f"const MODEL_META = {json.dumps(meta, ensure_ascii=False)};\n"
    f"const MODEL_B64 = '{b64}';\n"
    "function __b64ToBytes(s){const bin=atob(s);const out=new Uint8Array(bin.length);"
    "for(let i=0;i<bin.length;i++)out[i]=bin.charCodeAt(i);return out;}\n"
    "window.fetch = async function(u){\n"
    "  if(String(u).indexOf('model.json')>=0) return {json: async () => MODEL_META};\n"
    "  const bytes = __b64ToBytes(MODEL_B64);\n"
    "  return {arrayBuffer: async () => bytes.buffer};\n"
    "};\n"
    "</script>\n"
)

page = page.replace('<script src="engine.js"></script>',
                    data_script + "<script>\n" + engine + "\n</script>")
out = os.path.join(WEB, "chat.html")
with open(out, "w", encoding="utf-8") as f:
    f.write(page)
print(f"wrote {out} ({os.path.getsize(out)/1e6:.2f} MB, weights inlined)")
