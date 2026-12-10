"""Restricted-tools experiment (idli-style): does a small model do better when it can only call pre-made tools?

Two phases, mirroring idli's split ("Sandbox Claude writes the views once, on masked samples; the 9B fills in values"):

  1. VIEW BUILDING (once per workbook): a model sees only the strict masked profile and writes a *view spec*
     in a small cleaning DSL (keep/drop rows, to_number, scale_where, dedupe, derive, join). Code executes it.
  2. QUESTIONS (per question): a model sees the menu (views, columns, category values) and answers with one of
       views_tool   : a JSON query plan over a fixed set of verbs (filter / group / aggregate / pick / arithmetic)
       views_sql    : one read-only DuckDB SELECT over the views
       views_pandas : free pandas over the views (the old way, but on clean views)

Usage:
  .venv/bin/python tools_bench.py build --builder claude-sonnet-5-5         # -> bench_irrigation/views_<builder>.json
  .venv/bin/python tools_bench.py check --builder claude-sonnet-5-5         # aggregate diff vs the reference cleaning
  .venv/bin/python tools_bench.py run --models a,b --arms views_tool,views_sql --views claude-sonnet-5-5
  .venv/bin/python tools_bench.py report
"""
import argparse, ast, concurrent.futures as cf, json, os, re, sys, threading, time

import numpy as np
import pandas as pd

import bench_irrigation as B

OUT = os.path.join(B.OUTDIR, "tools")
os.makedirs(OUT, exist_ok=True)
RES = os.path.join(OUT, "results.jsonl")
LOCK = threading.Lock()


def slug(m):
    return re.sub(r"[^A-Za-z0-9.]+", "_", m)[-40:]


# ================================================================== the cleaning DSL (phase 1)
CLEAN_DOC = r"""
You build analysis-ready VIEWS over a spreadsheet workbook by writing a JSON view spec. You cannot write code: a fixed
set of operations runs your spec on the real data. Reply with ONE ```json block and nothing else.

Spec shape:
{"views": [
  {"name": "<view>", "from": "<sheet name>", "steps": [ <op>, ... ]},
  {"name": "<view>", "join": {"left": "<view>", "right": "<view>", "on": ["<col>"], "how": "inner" | "left"},
   "steps": [ <op>, ... ]}
]}
Views are built in order; a join may only use views defined above it. After a join, columns that exist on both sides
(other than the join keys) get the suffix _<left view name> / _<right view name>.

Conditions (used by keep_rows, drop_rows, scale_where): a list of [column, op, value], all must hold. ops:
  "==", "!=", ">", ">=", "<", "<=", "in" (value = list), "not_in", "matches" (full regex match), "not_matches",
  "contains" (case-insensitive substring), "is_null", "not_null" (no value).

Operations:
  {"op": "keep_rows", "where": [conditions]}
  {"op": "drop_rows", "where": [conditions]}
  {"op": "to_number", "column": "<col>", "into": "<new col>"}     # first number in the text: 'Rs 5,500/mo' -> 5500; no number -> null
  {"op": "scale_where", "column": "<numeric col>", "factor": <number>, "where": [conditions], "flag_into": "<new bool col>"}
  {"op": "dedupe", "key": ["<col>", ...], "keep": "first" | "last"}
  {"op": "derive", "into": "<new col>", "expr": "<arithmetic over column names, e.g. a - b>"}
  {"op": "rename", "columns": {"<old>": "<new>"}}
  {"op": "drop_columns", "columns": ["<col>", ...]}

Checklist for field-survey spreadsheets (apply whatever the profile shows is needed):
  - one row per real entity: remove total / subtotal / summary rows and duplicate records
  - every amount as a number, in one unit (e.g. convert monthly figures to annual), keeping a flag for converted rows
  - keep status / category columns as they are, so questions can filter on them
  - if sheets share an ID, add a joined view
  - use clear snake_case names for new columns; keep raw columns only if they may still be needed
"""


def _num(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v)
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", str(v))
    return float(m.group(0).replace(",", "")) if m else np.nan


def cond_mask(df, conds):
    m = pd.Series(True, index=df.index)
    for c in conds or []:
        if not isinstance(c, (list, tuple)) or len(c) < 2:
            raise ValueError(f"bad condition {c!r}: use [column, op, value]")
        col, op = c[0], c[1]
        val = c[2] if len(c) > 2 else None
        if col not in df.columns:
            raise ValueError(f"unknown column {col!r}; columns are {list(df.columns)}")
        s = df[col]
        txt = s.astype(str).str.strip()
        if op in ("is_null", "not_null"):
            mm = s.isna() | txt.isin(["", "nan", "None"])
            mm = mm if op == "is_null" else ~mm
        elif op in ("in", "not_in"):
            vals = {str(v).strip() for v in (val if isinstance(val, list) else [val])}
            mm = txt.isin(vals)
            mm = mm if op == "in" else ~mm
        elif op in ("matches", "not_matches"):
            mm = txt.str.fullmatch(str(val)).fillna(False)
            mm = mm if op == "matches" else ~mm
        elif op == "contains":
            mm = txt.str.lower().str.contains(str(val).lower(), regex=False).fillna(False)
        elif op in ("==", "!=", ">", ">=", "<", "<="):
            if isinstance(val, bool) or (s.dtype == bool):
                left, right = s.astype("boolean"), bool(val) if not isinstance(val, str) else val.lower() == "true"
            elif isinstance(val, (int, float)):
                left, right = pd.to_numeric(s, errors="coerce"), val
            else:
                left, right = txt, str(val).strip()
            mm = {"==": left == right, "!=": left != right, ">": left > right, ">=": left >= right,
                  "<": left < right, "<=": left <= right}[op]
            mm = mm.fillna(False).astype(bool)
        else:
            raise ValueError(f"unknown condition op {op!r}")
        m &= mm.astype(bool)
    return m


_EXPR_OK = re.compile(r"^[\w\s+\-*/().]+$")


def apply_steps(df, steps):
    df = df.copy()
    for st in steps or []:
        op = st.get("op")
        if op == "keep_rows":
            df = df[cond_mask(df, st.get("where"))]
        elif op == "drop_rows":
            df = df[~cond_mask(df, st.get("where"))]
        elif op == "to_number":
            df[st.get("into") or st["column"]] = df[st["column"]].map(_num)
        elif op == "scale_where":
            mm = cond_mask(df, st.get("where"))
            col = st["column"]
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df.loc[mm, col] = df.loc[mm, col] * float(st["factor"])
            if st.get("flag_into"):
                df[st["flag_into"]] = mm
        elif op == "dedupe":
            key = st["key"] if isinstance(st["key"], list) else [st["key"]]
            df = df.drop_duplicates(subset=key, keep=st.get("keep", "first"))
        elif op == "derive":
            expr = st["expr"]
            if not _EXPR_OK.match(expr) or re.search(r"\.\s*[A-Za-z_]", expr):
                raise ValueError(f"derive expr may only use column names, numbers and + - * / ( ): {expr!r}")
            dup = df.columns[df.columns.duplicated()].tolist()
            if dup:
                raise ValueError(f"duplicate column names {dup} before derive; rename them first")
            missing = [w for w in re.findall(r"[A-Za-z_]\w*", expr) if w not in df.columns]
            if missing:
                raise ValueError(f"derive expr uses unknown columns {missing}; columns are {list(df.columns)}")
            df[st["into"]] = df.eval(expr)
        elif op == "rename":
            df = df.rename(columns=st["columns"])
        elif op == "drop_columns":
            df = df.drop(columns=[c for c in st["columns"] if c in df.columns])
        else:
            raise ValueError(f"unknown op {op!r}")
    return df.reset_index(drop=True)


def build_views(spec, sheets):
    views = {}
    for v in spec["views"]:
        name = v["name"]
        if "from" in v:
            if v["from"] not in sheets:
                raise ValueError(f"unknown sheet {v['from']!r}; sheets are {list(sheets)}")
            base = sheets[v["from"]]
        elif "join" in v:
            j = v["join"]
            l, r = views[j["left"]], views[j["right"]]
            on = j["on"] if isinstance(j["on"], list) else [j["on"]]
            base = l.merge(r, on=on, how=j.get("how", "inner"), suffixes=(f"_{j['left']}", f"_{j['right']}"))
        else:
            raise ValueError(f"view {name!r} needs 'from' or 'join'")
        views[name] = apply_steps(base, v.get("steps"))
        dup = views[name].columns[views[name].columns.duplicated()].tolist()
        if dup:
            raise ValueError(f"view {name!r} has duplicate column names {dup}; rename so every column name is unique")
    return views


# ================================================================== the menu (what question-answering models see)
PII_COLS = {"head_name"}
FREE_TEXT = {"field_notes"}


def menu(views):
    parts = []
    for name, df in views.items():
        lines = [f"### view `{name}`: {len(df)} rows"]
        for c in df.columns:
            s = df[c]
            base = re.sub(r"_(" + "|".join(map(re.escape, views)) + r")$", "", c).lower()
            if base in PII_COLS:
                lines.append(f"- {c}: personal names (masked)")
                continue
            if base in FREE_TEXT:
                lines.append(f"- {c}: free text (withheld)")
                continue
            kind = "bool" if s.dtype == bool else ("number" if pd.api.types.is_numeric_dtype(s) else "text")
            line = f"- {c}: {kind}, non-null={int(s.notna().sum())}, unique={s.nunique()}"
            if kind != "number" and s.nunique() <= 12:
                line += f", values={dict(s.astype(str).value_counts().items())}"
            elif kind == "text":
                shp = s.dropna().map(B.shape).value_counts()
                line += ", formats=" + ", ".join(f"'{k}' x{v}" for k, v in shp.head(4).items())
            lines.append(line)
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


# ================================================================== the query tool (phase 2, arm views_tool)
TOOL_SYS = r"""You answer questions about a dataset by writing ONE query plan as JSON. You cannot write code: a fixed set of
verbs runs your plan on the real data. Reply with ONE ```json block and nothing else.

Plan shape:
{"steps": {"<name>": <step>, ...}, "answer": "<expression over step names>", "round": <digits or null>}

A step:
{"view": "<view>",
 "where": [[column, op, value], ...],          # optional; all must hold. ops: == != > >= < <= in not_in contains is_null not_null
 "group_by": "<column>",                        # optional: compute the aggregate per group -> {group: value}
 "agg": "count" | "nunique" | "sum" | "mean" | "median" | "min" | "max" | "mode" | "corr" | "argmax" | "argmin",
 "column": "<column>",                          # not needed for count
 "column2": "<column>",                         # corr only
 "return": "<column>",                          # argmax/argmin only: which column of the best row to return
 "pick": "max" | "min"}                         # optional, with group_by: return the group key with the max/min value

"answer": arithmetic over step names with + - * / ( ) and numbers, e.g. "a", "a - b", "100 * a / b", "100 * (a / b - 1)".
A step that returns text or a {group: value} mapping must be the whole answer on its own ("answer": "a").
"round": number of decimals for a numeric answer (null = no rounding).

Example (different dataset). Menu: view `students` (student_id, school, gender, score number, passed bool).
Q: "By how many points does the mean score of girls exceed that of boys at Hill School?"
```json
{"steps": {"g": {"view": "students", "where": [["school", "==", "Hill School"], ["gender", "==", "F"]], "agg": "mean", "column": "score"},
           "b": {"view": "students", "where": [["school", "==", "Hill School"], ["gender", "==", "M"]], "agg": "mean", "column": "score"}},
 "answer": "g - b", "round": 1}
```
Q: "Which school has the highest pass rate?" -> {"steps": {"r": {"view": "students", "group_by": "school", "agg": "mean", "column": "passed", "pick": "max"}}, "answer": "r", "round": null}
"""


def _agg(d, st):
    agg, col = st.get("agg"), st.get("column")
    if agg == "count":
        return len(d)
    if col not in d.columns:
        raise ValueError(f"unknown column {col!r} in view; columns are {list(d.columns)}")
    x = d[col]
    if agg == "nunique":
        return int(x.nunique())
    if agg == "mode":
        vc = x.dropna().astype(str).value_counts()
        if vc.empty:
            raise ValueError("mode of an empty selection")
        return vc.idxmax()
    if agg in ("argmax", "argmin"):
        ret = st.get("return")
        if ret not in d.columns:
            raise ValueError(f"argmax/argmin need 'return': a column of the view; got {ret!r}")
        xn = pd.to_numeric(x, errors="coerce")
        if xn.notna().sum() == 0:
            raise ValueError("argmax/argmin over an empty selection")
        return d.loc[xn.idxmax() if agg == "argmax" else xn.idxmin(), ret]
    xn = pd.to_numeric(x.astype(float) if x.dtype == bool else x, errors="coerce")
    if agg == "corr":
        c2 = st.get("column2")
        if c2 not in d.columns:
            raise ValueError(f"corr needs 'column2': a column of the view; got {c2!r}")
        return float(xn.corr(pd.to_numeric(d[c2], errors="coerce")))
    fn = {"sum": "sum", "mean": "mean", "median": "median", "min": "min", "max": "max"}.get(agg)
    if not fn:
        raise ValueError(f"unknown agg {agg!r}")
    return float(getattr(xn, fn)())


def _safe_eval(expr, env):
    tree = ast.parse(str(expr), mode="eval")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise ValueError(f"unknown step name {n.id!r} in answer")
            return env[n.id]
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            return a / b if b else float("nan")
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError(f"answer may only use step names, numbers and + - * / ( ): {expr!r}")
    return ev(tree)


def run_plan(views, plan):
    if not isinstance(plan, dict) or "steps" not in plan:
        raise ValueError("plan must be an object with 'steps' and 'answer'")
    env = {}
    for name, st in plan["steps"].items():
        if st.get("view") not in views:
            raise ValueError(f"unknown view {st.get('view')!r}; views are {list(views)}")
        d = views[st["view"]]
        d = d[cond_mask(d, st.get("where"))]
        gb = st.get("group_by")
        if gb:
            if gb not in d.columns:
                raise ValueError(f"unknown group_by column {gb!r}")
            r = {k: _agg(g, st) for k, g in d.groupby(gb)}
            if st.get("pick") in ("max", "min"):
                r = (max if st["pick"] == "max" else min)(r, key=lambda k: r[k])
        else:
            r = _agg(d, st)
        env[name] = B.py(r)
    ans_expr = str(plan.get("answer", "")).strip()
    if ans_expr in env:
        ans = env[ans_expr]
    else:
        bad = [k for k in env if not isinstance(env[k], (int, float))]
        if any(re.search(rf"\b{re.escape(k)}\b", ans_expr) for k in bad):
            raise ValueError("a step returning text or a mapping must be the whole answer")
        ans = _safe_eval(ans_expr, env)
    if isinstance(ans, float) and plan.get("round") is not None:
        ans = round(ans, int(plan["round"]))
    if isinstance(ans, dict) and plan.get("round") is not None:
        ans = {k: round(v, int(plan["round"])) if isinstance(v, float) else v for k, v in ans.items()}
    return ans


# ================================================================== SQL arm and pandas arm
SQL_SYS = """You answer questions about a dataset by writing ONE read-only DuckDB SQL query over the views below
(each view is a table with the same name). Return exactly one value (one row, one column); for a mapping, return two
columns (key, value), one row per key. Reply with one ```sql block and nothing else."""

PANDAS_SYS = """You answer questions about a dataset by writing pandas code. A dict `views` of clean DataFrames is
already loaded, keyed by view name (described below). Never create, simulate or redefine data; work only from `views`.
Assign the final answer to a variable named `result`, with exactly the requested type.
Reply with one ```python block and nothing else. `pd`, `np` and `re` are available. No file or network access."""


def run_sql(views, sql):
    import duckdb
    if not re.match(r"(?is)^\s*(with|select)\b", sql) or re.search(r";\s*\S", sql):
        raise ValueError("one SELECT (or WITH ... SELECT) statement only")
    con = duckdb.connect(config={"enable_external_access": False})
    for k, v in views.items():
        con.register(k, v)
    df = con.execute(sql.strip().rstrip(";")).fetchdf()
    con.close()
    if df.shape == (1, 1):
        return B.py(df.iat[0, 0])
    if df.shape[1] == 2 and len(df) >= 1:
        return {str(k): B.py(v) for k, v in zip(df.iloc[:, 0], df.iloc[:, 1])}
    raise ValueError(f"query returned shape {df.shape}; return one value, or two columns (key, value) for a mapping")


def run_pandas(views, code):
    if re.search(r"\b(os|sys|subprocess|socket|requests|open|eval|exec|__import__|read_excel|read_csv)\b", code):
        raise ValueError("the code must not read files, import os/sys, or call eval/exec")
    if re.search(r"^\s*views\s*=|pd\.DataFrame\(\s*\{[^}]*?\[\s*['\"\d]", code, re.M | re.S):
        raise ValueError("the code creates or redefines data; `views` already holds the real data")
    ns = {"pd": pd, "np": np, "re": re, "views": {k: v.copy() for k, v in views.items()}}
    exec(code, ns)
    if "result" not in ns:
        raise ValueError("no variable named result")
    return B.py(ns["result"])


def extract_json(text):
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    s = m.group(1) if m else text
    i = s.find("{")
    if i < 0:
        raise ValueError("no JSON object found")
    depth, instr, esc_ = 0, False, False
    for j in range(i, len(s)):
        ch = s[j]
        if instr:
            esc_ = (ch == "\\" and not esc_)
            if ch == '"' and not esc_:
                instr = False
            elif ch != "\\":
                esc_ = False
            continue
        if ch == '"':
            instr = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                frag = s[i:j + 1]
                try:
                    return json.loads(frag)
                except json.JSONDecodeError:
                    return json.loads(re.sub(r",\s*([}\]])", r"\1", frag))
    raise ValueError("unterminated JSON object")


def extract_block(text, lang):
    m = re.search(rf"```(?:{lang})?\s*\n(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()


# ================================================================== phase 1 driver
def views_path(builder):
    return os.path.join(OUT, f"views_{slug(builder)}.json")


def build(builder):
    payload = B.build_payloads()["code_strict"]
    sheets, _ = B.load_sheets(B.RAW)
    msgs = [{"role": "user", "content": payload + "\n\nWrite the view spec."}]
    log = []
    for attempt in range(3):
        sampling = None if builder.startswith("claude") else B.QWEN_SAMPLING
        text, st = B.chat(builder, CLEAN_DOC, msgs, max_tokens=3000, sampling=sampling)
        try:
            spec = extract_json(text)
            views = build_views(spec, sheets)
            err = None
        except Exception as e:
            spec, err = None, f"{type(e).__name__}: {str(e)[:300]}"
        log.append({"attempt": attempt, "error": err, "stats": st, "text": text[-4000:]})
        print(f"  build attempt {attempt}: {'OK' if err is None else err} ({st['wall_s']}s)", flush=True)
        if err is None:
            json.dump({"builder": builder, "spec": spec, "log": log}, open(views_path(builder), "w"), indent=1)
            print(menu(views))
            return
        msgs = msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": f"That failed: {err}. Reply with the corrected spec only."}]
    json.dump({"builder": builder, "spec": None, "log": log}, open(views_path(builder), "w"), indent=1)


def load_views(builder):
    sheets, _ = B.load_sheets(B.RAW)
    return build_views(json.load(open(views_path(builder)))["spec"], sheets)


def check(builder):
    """Aggregate-only comparison of the built views against the reference cleaning."""
    sheets, _ = B.load_sheets(B.RAW)
    e, n, c, p = B.reference_frames(sheets)
    print("reference: enrollment rows", len(e), "| baseline sum", round(e.base.sum()), "| endline rows", len(n),
          "| endline annual sum", round(n.inc.sum()), "| monthly", int(n.monthly.sum()), "| completed", len(c),
          "| panel(completed)", len(p))
    views = load_views(builder)
    for k, v in views.items():
        nums = {c_: round(float(pd.to_numeric(v[c_], errors="coerce").sum())) for c_ in v.columns
                if pd.api.types.is_numeric_dtype(v[c_]) and v[c_].dtype != bool}
        flags = {c_: int(v[c_].sum()) for c_ in v.columns if v[c_].dtype == bool}
        print(f"view {k}: rows {len(v)} | numeric sums {nums} | flags {flags}")


# ================================================================== phase 2 driver
def one(model, arm, vb, qid, views, mtext, expected):
    _, tags, question, typ, _, kind, tol = B.QBY[qid]
    system = {"views_tool": TOOL_SYS, "views_sql": SQL_SYS, "views_pandas": PANDAS_SYS}[arm]
    prompt = f"Views:\n{mtext}\n\nQuestion: {question}\nRequested answer type: {typ}"
    msgs = [{"role": "user", "content": prompt}]
    sampling = None if model.startswith("claude") else B.QWEN_SAMPLING
    tries, stats, ans = [], [], None
    for attempt in range(2):
        prog = None
        text, st = B.chat(model, system, msgs, max_tokens=1500, sampling=sampling)
        stats.append(st)
        try:
            if arm == "views_tool":
                prog = extract_json(text)
                ans = run_plan(views, prog)
            elif arm == "views_sql":
                prog = extract_block(text, "sql")
                ans = run_sql(views, prog)
            else:
                prog = extract_block(text, "python")
                ans = run_pandas(views, prog)
            err = None
            if not isinstance(B.py(ans), B.TYPE_OF[kind]):
                err = f"result has type {type(ans).__name__}, but the requested type is {typ}"
        except Exception as ex:
            err = f"{type(ex).__name__}: {str(ex)[:250]}"
        tries.append({"error": err, "answer": repr(B.py(ans))[:200], "program": prog if isinstance(prog, str) else json.dumps(prog),
                      "raw": text[-1500:]})
        if err is None:
            break
        msgs = msgs + [{"role": "assistant", "content": text or "(no answer)"},
                       {"role": "user", "content": f"That failed: {err}. Reply with the corrected version only."}]
    ok = tries[-1]["error"] is None and B.score(B.py(ans), expected[qid], kind, tol)
    return {"model": model, "arm": arm, "views_by": vb, "qid": qid, "tags": tags, "ok": ok,
            "answer": B.py(ans) if tries[-1]["error"] is None else None, "expected": B.py(expected[qid]),
            "n_tries": len(tries), "first_try_error": tries[0]["error"],
            "wall_s": round(sum(s["wall_s"] for s in stats), 2), "in_tok": sum(s.get("in_tok") or 0 for s in stats),
            "out_tok": sum(s.get("out_tok") or 0 for s in stats), "tries": tries}


def run(models, arms, vb, workers, qids=None):
    views = load_views(vb)
    mtext = menu(views)
    expected = B.expected_all()
    done = set()
    if os.path.exists(RES):
        done = {(r["model"], r["arm"], r["views_by"], r["qid"]) for r in map(json.loads, open(RES))}
    for model in models:
        jobs = [(model, a, vb, q[0]) for a in arms for q in B.Q
                if (model, a, vb, q[0]) not in done and (not qids or q[0] in qids)]
        nw = workers if model.startswith("claude") else 1
        print(f"{model}: {len(jobs)} jobs", flush=True)
        with cf.ThreadPoolExecutor(nw) as ex:
            futs = {ex.submit(one, *j, views, mtext, expected): j for j in jobs}
            for f in cf.as_completed(futs):
                try:
                    r = f.result()
                except Exception as e:
                    print("  ERROR", futs[f], e, flush=True)
                    continue
                with LOCK:
                    open(RES, "a").write(json.dumps(r, default=str) + "\n")
                print(f"  {r['arm']:12s} {r['qid']:4s} {'OK ' if r['ok'] else 'XX '} {r['wall_s']:6.1f}s", flush=True)
        if not model.startswith("claude"):
            import harness as H
            H.unload(model)


def report():
    rows = [json.loads(l) for l in open(RES)]
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[(r["model"], r["arm"], r["views_by"])].append(r)
    print(f"{'model':36s} {'arm':13s} {'views by':20s} {'correct':>8s} {'1st':>4s} {'trap':>6s} {'avg s':>6s} {'out tok/Q':>9s}")
    for (m, a, vb), rs in sorted(g.items()):
        trap = [r for r in rs if r["tags"]]
        print(f"{m:36s} {a:13s} {vb[-20:]:20s} {sum(r['ok'] for r in rs):3d}/{len(rs):<4d} "
              f"{sum(r['first_try_error'] is None and r['ok'] for r in rs):4d} {sum(r['ok'] for r in trap):3d}/{len(trap):<2d} "
              f"{np.mean([r['wall_s'] for r in rs]):6.1f} {np.mean([r['out_tok'] for r in rs]):9.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check", "run", "report", "menu"])
    ap.add_argument("--builder")
    ap.add_argument("--models")
    ap.add_argument("--arms", default="views_tool,views_sql,views_pandas")
    ap.add_argument("--views")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--qids")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.builder)
    elif a.cmd == "check":
        check(a.builder)
    elif a.cmd == "menu":
        print(menu(load_views(a.views)))
    elif a.cmd == "run":
        run(a.models.split(","), a.arms.split(","), a.views, a.workers, a.qids.split(",") if a.qids else None)
    else:
        report()
