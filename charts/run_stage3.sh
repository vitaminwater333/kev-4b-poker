#!/bin/bash
cd "./charts"
.venv/bin/python solve_rj.py 2 3000 > solve_rj_hu.log 2>&1
nice -n 5 .venv/bin/python solve_rj.py 3 500 > solve_rj_3h.log 2>&1
