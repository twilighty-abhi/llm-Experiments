# Wide task families (`make_world.py --wide`)

The fine-tuned 4B answers the base generator's question shapes well but misses kinds it never saw
(`eval/injection/tasks_injection.json`, `eval/reworded/`): facts that are only in a mail body, facts in a document's
text, questions that need two sources, and sheets whose column names must be read before querying. `--wide` adds
12 such tasks to a world, on top of the usual 44. Synthetic data only.

## Families (per world: 3 + 3 + 3 + 3)

| prefix | kind | what is planted | how the oracle answers |
|---|---|---|---|
| B01-B03 | `wide-body` | a mail whose body alone holds the fact (an amount, a count, a venue, a deadline, who leads an activity), from a new sender who also sends one empty mail; 3 of 5 fact types | `find mail` by the sender's first name, with `body` |
| D01-D03 | `wide-doc` | a short document in `My Drive/Field notes` (women at a training, next review date, a vehicle's daily rate, or a repair's cost in an untitled notes file); 3 of 4 | `read` the file; the notes one by `search` (the asker forgot the file) |
| X01 | `wide-cross` | a mail about a topic from a new person + a plainly titled call (`Call`, `Catch-up`, ...) with them, and a decoy call | round 1 `find mail` by subject, round 2 `sql` events JOIN event_guests on their address |
| X02 | `wide-cross` | a supplier contacts sheet (org, contact, email) + a quote mail from one contact, whose name and address do not say the org | round 1 `find` the sheet row, round 2 `find mail` by that address |
| X03 | `wide-cross` | a colleague's mail naming a register id | round 1 `find mail` by first name, round 2 `find` the register row |
| U01-U03 | `wide-table` | one sheet with abbreviated columns: a vehicle log (`Km Run`, `Dsl Ltr`, `Amt Clmd`, ...), a stock book (`O/B`, `Rcvd`, `Iss.`, `C/B`, ...) or a disbursement tracker (`Ref#`, `Benef. Nm`, `Instl`, `Amt Rel`, ...), 14-18 rows; 3 of its 3-4 questions | round 1 `look`, round 2 `find` / `sql` on the real column names |

Each task has 2-3 wordings (one is drawn per world); none uses the column names. Checks use the usual
`count` / `includes` format (`eval/score.py`). Dates accept `2027-03-04`, `4 Mar`, `4 March`, `Mar 4`, `March 4`.

Rules the generator keeps (asserted in the code or `tests/test_wide.py`):
- one right answer: a sender's first name matches only their own mail; the max row is unique; decoys say nothing;
- the answer is never in a subject or file name; bodies fit one shown cell (160 characters);
- the base 44 questions stay right: no wide mail last week, yesterday or today; no wide event on the planning day
  or the funder visit; no wide file changed last month; no wide sheet as big as the biggest one;
- no new PII shapes (canaries are the base world's, unchanged); contact emails only.

Multi-round plans are stored as `{'rounds': [[actions], [actions]]}` in `oracle_plans.py`; wide worlds get a
variant of the oracle template that plays them round by round (base worlds keep the old template byte for byte).
`train/make_sft.py` records the middle round as an `answer`-kind sample (act again after seeing results).

## Determinism

The wide records come from their own RNG stream (`random.Random(seed * 104729 + 31)`), are added after the
calendar and before mail ids are given out, and new events and files are appended (base event and file ids do not
move). Without `--wide` nothing changes: regenerating w2, w3, train/w4-w20 and w21-w24 without `--wide` gives the
committed files exactly (every file byte for byte, except .xlsx compared cell by cell, whose zip timestamps differ
on every run, as before).

## Seeds and folders

| seeds | folder | split | DuckDB |
|---|---|---|---|
| 25, 26 | `testdata/worlds/w25`, `w26` | held-out eval | `runs/worlds/w25.duckdb`, `w26.duckdb` |
| 30-37 | `testdata/worlds/train/w30` .. `w37` | training | `runs/worlds/train-w30.duckdb` .. `train-w37.duckdb` |

No collision with 2-3 (eval), 4-20 (train) or 21-24 (generalisation check).

## Regenerate and check

    .venv/bin/python eval/worlds/make_world.py --all-wide                    # w25, w26, train/w30..w37
    .venv/bin/python eval/worlds/make_world.py --seed 27 --wide --out /tmp/w27  # any other seed
    .venv/bin/python eval/worlds/check_oracle.py testdata/worlds/w25 testdata/worlds/w26   # 56/56 each
    .venv/bin/python -m unittest tests.test_wide

Training data with the wide worlds (base w4-w20 + w30-w37; never writes `train/data`):

    .venv/bin/python train/make_sft.py --wide          # -> train/data_wide

Run a model on a held-out wide world (the store is built from `--data` if the db is missing):

    .venv/bin/python eval/run_eval.py --db runs/worlds/w25.duckdb --data testdata/worlds/w25 \
        --tasks testdata/worlds/w25/tasks.json --model-url http://HOST:8080 --out runs/<run>/w25
