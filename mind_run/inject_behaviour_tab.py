#!/usr/bin/env python3
"""Put the Behaviour tab (viewer_behaviour_tab.js) into a viewer html file, or refresh it there.

  python inject_behaviour_tab.py viewer_template.html [more.html ...]

Two changes, both repeatable: the tab is added to TABS after "Mind predicts moral", and the block
between the BEHAVIOUR-TAB markers is inserted before `function route(` (or replaced if present).
Kept apart from the template so the tab can be put into any copy of the page without merging edits.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JS = (HERE / "viewer_behaviour_tab.js").read_text().strip()
TAB, AFTER = "['behaviour','Behaviour']", "['prediction','Mind predicts moral']"
BLOCK = re.compile(r"/\* BEHAVIOUR-TAB-BEGIN.*?/\* BEHAVIOUR-TAB-END \*/\n?", re.S)

for name in sys.argv[1:]:
    p = Path(name)
    s = p.read_text()
    if TAB not in s:
        assert s.count(AFTER) == 1, f"{name}: cannot find the tab list"
        s = s.replace(AFTER, f"{AFTER},{TAB}")
    s = BLOCK.sub("", s)
    assert s.count("\nfunction route(") == 1, f"{name}: cannot find function route"
    s = s.replace("\nfunction route(", f"\n{JS}\nfunction route(")
    p.write_text(s)
    print(name, "ok,", len(s), "bytes")
