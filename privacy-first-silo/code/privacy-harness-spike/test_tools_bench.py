"""Self-test for tools_bench: a hand-written ORACLE view spec + hand-written plans/SQL must reproduce the reference
answers. Prints only pass/fail per question (no data values)."""
import json, os
import tools_bench as T
import bench_irrigation as B

ORACLE = {"views": [
    {"name": "enrollment", "from": "Enrollment_2025", "steps": [
        {"op": "keep_rows", "where": [["Household_ID", "matches", r"HH-\d{3}"]]},
        {"op": "to_number", "column": "Baseline_Annual_Income", "into": "baseline_income"},
        {"op": "drop_columns", "columns": ["Baseline_Annual_Income"]}]},
    {"name": "endline", "from": "Endline_Survey_2026", "steps": [
        {"op": "dedupe", "key": ["Household_ID"], "keep": "first"},
        {"op": "to_number", "column": "Endline_Income", "into": "endline_income"},
        {"op": "scale_where", "column": "endline_income", "factor": 12, "where": [["Endline_Income", "contains", "/mo"]],
         "flag_into": "income_was_monthly"}]},
    {"name": "panel", "join": {"left": "enrollment", "right": "endline", "on": ["Household_ID"], "how": "inner"},
     "steps": [{"op": "derive", "into": "income_change", "expr": "endline_income - baseline_income"}]}]}

W = lambda *c: [list(x) for x in c]
COMP = ["Survey_Status", "==", "Completed"]
PLANS = {
    "E1": {"steps": {"a": {"view": "enrollment", "agg": "count"}}, "answer": "a"},
    "E6": {"steps": {"a": {"view": "enrollment", "group_by": "Block", "agg": "mean", "column": "baseline_income", "pick": "max"}}, "answer": "a"},
    "N4": {"steps": {"a": {"view": "endline", "where": W(COMP), "agg": "mean", "column": "endline_income"}}, "answer": "a", "round": 0},
    "N5": {"steps": {"a": {"view": "endline", "where": W(["income_was_monthly", "==", True]), "agg": "count"}}, "answer": "a"},
    "N8": {"steps": {"a": {"view": "endline", "where": W(COMP), "agg": "argmax", "column": "endline_income", "return": "Household_ID"}}, "answer": "a"},
    "J5": {"steps": {"g": {"view": "panel", "where": W(COMP, ["Group", "==", "Grant"]), "agg": "mean", "column": "income_change"},
                     "c": {"view": "panel", "where": W(COMP, ["Group", "==", "Control"]), "agg": "mean", "column": "income_change"}},
           "answer": "g - c", "round": 0},
    "J8": {"steps": {"a": {"view": "panel", "where": W(COMP, ["Group", "==", "Grant"]), "agg": "count"},
                     "b": {"view": "enrollment", "where": W(["Group", "==", "Grant"]), "agg": "count"}}, "answer": "100 * a / b", "round": 1},
    "J12": {"steps": {"a": {"view": "panel", "where": W(COMP), "group_by": "Group", "agg": "mean", "column": "baseline_income"}}, "answer": "a", "round": 0},
    "J14": {"steps": {"a": {"view": "panel", "where": W(COMP), "agg": "corr", "column": "Land_Acres", "column2": "income_change"}}, "answer": "a", "round": 2},
}
SQL = {
    "E1": "select count(*) from enrollment",
    "J5": """select avg(case when "Group"='Grant' then income_change end) - avg(case when "Group"='Control' then income_change end)
             from panel where Survey_Status='Completed'""",
    "J12": """select "Group", round(avg(baseline_income)) from panel where Survey_Status='Completed' group by 1""",
}

sheets, _ = B.load_sheets(B.RAW)
views = T.build_views(ORACLE, sheets)
exp = B.expected_all()
for q, plan in PLANS.items():
    _, _, _, _, _, kind, tol = B.QBY[q]
    got = T.run_plan(views, plan)
    print("tool", q, "PASS" if B.score(got, exp[q], kind, tol) else "FAIL")
for q, sql in SQL.items():
    _, _, _, _, _, kind, tol = B.QBY[q]
    got = T.run_sql(views, sql)
    print("sql ", q, "PASS" if B.score(got, exp[q], kind, tol) else "FAIL")
try:
    T.run_sql(views, "select * from read_csv('/etc/hosts')")
    print("sandbox FAIL: external access allowed")
except Exception as e:
    print("sandbox PASS:", type(e).__name__)
json.dump({"builder": "oracle", "spec": ORACLE, "log": []}, open(T.views_path("oracle"), "w"), indent=1)
print(T.menu(views))
