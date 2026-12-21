#!/bin/bash
cd "./charts"
until grep -qE "DONE|Traceback" equity3.log; do sleep 30; done
grep -q Traceback equity3.log && exit 1
nice -n 5 .venv/bin/python solve_3h.py equity3.npz 1000 > solve_3h.log 2>&1
.venv/bin/python build_page.py >> solve_3h.log 2>&1
rm -f eq3_test.npz
