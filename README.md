# When Does Interleaving Pay Off? — IEEE QCE short paper

Empirical test of the simultaneous-vs-interleaved co-scheduling rule (Sec. 5.3.4, Eqs. 1–3)
of Raj et al., *Quantum Integrated High-Performance Computing* (FGCS 188, 2027) — the PDF in this folder.

## Layout
- `sim/cosched_sim.py` — discrete-event simulator (EASY backfilling, hybrid VQE/QAOA campaigns,
  policies SIM / INT / INTP / LEASE). Python ≥3.10, standard library only.
- `sim/run_sweep.py` — main sweep (4 policies × 4 loads × 8 quantum-phase means × 40 seeds) and
  `MODE=ablation` sensitivity study (C=256, s0=2 s, 1-s estimate granularity at ρ=0.85).
- `results/` — `raw.csv` (per campaign run), `agg.csv`, `breakeven.csv`, `ablation.csv`, `*.dat` plot tables.
- `paper/` — LaTeX source (`main.tex`, `refs.bib`, IEEEtran conference); figures are drawn by pgfplots
  from `paper/data/*.dat`.

## Reproduce
```sh
cd sim
python3 run_sweep.py                 # ~1–2 min on 16 cores; writes ../results
MODE=ablation python3 run_sweep.py   # sensitivity table values
cp ../results/*.dat ../paper/data/
cd ../paper && latexmk -pdf main.tex
```

