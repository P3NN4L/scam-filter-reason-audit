# -*- coding: utf-8 -*-
"""Run a notebook cell by cell, in-process, and write the outputs back into it.

Each code cell is executed in order in one shared namespace, the equivalent of
"Run all" in Jupyter. Anything printed is captured as a stream output, and a cell that
ends with an expression gets its repr as an execute_result, as Jupyter shows it.
Lines that start with "!" go to the system shell (IPython syntax): their output is
kept, and a non-zero exit does not stop the run.

If any Python cell raises, the error is recorded in that cell and the script exits
with status 1. After a clean run it prints ALL CELLS PASS.

usage:  python run_notebook.py [notebook.ipynb]     default: reason_audit_demo.ipynb
"""
import ast
import contextlib
import io
import json
import subprocess
import sys
import traceback

NB = sys.argv[1] if len(sys.argv) > 1 else "reason_audit_demo.ipynb"

nb = json.load(open(NB, encoding="utf-8"))
ns = {"__name__": "__main__"}
count = 0
failed = None

for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    count += 1
    buf = io.StringIO()
    outputs = []
    # "!cmd" lines go to the system shell (IPython semantics: output is printed, a non-zero exit does not stop the run); the rest is Python
    shell_out, py_lines, first_line = [], [], ""
    for line in "".join(cell["source"]).splitlines():
        s = line.lstrip()
        if s.startswith("!"):
            if not first_line:
                first_line = s
            r = subprocess.run(s[1:], shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
            shell_out.append(r.stdout + r.stderr)
        else:
            py_lines.append(line)
            if not first_line and s:
                first_line = s
    if shell_out:
        outputs.append({"output_type": "stream", "name": "stdout", "text": "".join(shell_out)})
    src = "\n".join(py_lines)
    try:
        with contextlib.redirect_stdout(buf):
            if src.strip():
                tree = ast.parse(src)
                # split off a trailing expression, if any
                body = list(tree.body)
                tail_expr = None
                if body and isinstance(body[-1], ast.Expr):
                    tail_expr = body.pop()
                mod = ast.Module(body=body, type_ignores=[])
                exec(compile(mod, f"<cell {i}>", "exec"), ns)
                if tail_expr is not None:
                    value = eval(compile(ast.Expression(tail_expr.value), f"<cell {i}:tail>", "eval"), ns)
                    if value is not None:
                        outputs.append({"output_type": "execute_result",
                                        "execution_count": count,
                                        "data": {"text/plain": repr(value)},
                                        "metadata": {}})
    except BaseException:
        tb = traceback.format_exc(limit=8)
        outputs.append({"output_type": "error",
                        "ename": sys.exc_info()[0].__name__,
                        "evalue": str(sys.exc_info()[1]),
                        "traceback": tb.splitlines()})
        failed = (i, first_line, sys.exc_info()[1])
        text = buf.getvalue()
        if text:
            outputs.insert(1 if shell_out else 0, {"output_type": "stream", "name": "stdout", "text": text})
        cell["outputs"] = outputs
        cell["execution_count"] = count
        break
    text = buf.getvalue()
    if text:
        outputs.insert(1 if shell_out else 0, {"output_type": "stream", "name": "stdout", "text": text})   # after the shell output
    cell["outputs"] = outputs
    cell["execution_count"] = count

json.dump(nb, open(NB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"cells executed: {count - (1 if failed else 0)}/{sum(1 for c in nb['cells'] if c['cell_type'] == 'code')}"
      f" | outputs written: {sum(1 for c in nb['cells'] if c['cell_type'] == 'code' and c.get('outputs'))}")
if failed:
    print(f"FAILED at cell [{failed[0]}] ({failed[1]}): {type(failed[2]).__name__}: {failed[2]}")
    sys.exit(1)
print("ALL CELLS PASS")
