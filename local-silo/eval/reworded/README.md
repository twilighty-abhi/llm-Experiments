# Reworded task bank (held-out wording test)

`w1_tasks.json` (from `eval/tasks.json`, 37 tasks) and `w2_tasks.json` (from `testdata/worlds/w2/tasks.json`, 44 tasks) ask the same tasks in different words, to test whether a model learned the tasks or just the templated generator's phrasing.
Only `turns` changed. Every other field (id, kind, site, check, probe fields) is identical to the source, in the same order, with the same number of turns per task.
Rewording rules: change sentence structure, not just a prefix; use synonyms (mails, inbox, calendar, sheet, spreadsheet, doc); mix casual, terse, polite and Indian English styles ("do the needful" once).
All names, places, numbers, dates and constraint words (last week, this month, next monday, last month, only, most, how many, right now, so far) are kept verbatim; follow-up turns still depend on the earlier turn; requested drafts and actions are kept.
No hints about tables, columns or actions were added, and questions were not made easier; each still asks for what its `check` in `eval/score.py` grades.
A few small typos (6 of 83 turns, never in a name, number or date) stand in for real typing.
