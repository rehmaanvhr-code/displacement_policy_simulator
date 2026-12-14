# Displacement policy simulator

If AI displaces workers, what should the response cost and what does it buy? This repo simulates a cohort of 20,000 workers through a wave of displacement and compares three policies against doing nothing: a direct transfer while out of work, wage insurance that tops up pay in a lower paid new job, and subsidised retraining. It runs the same wave at two speeds, four years and twenty years, to isolate what speed changes.

## Connection to the research

This is the applied side of "Agentic AI, Unemployment and the Architecture of Governance" (Rehman, 2026), and it picks up the argument of the earlier Industrial Revolution paper that AI compresses into years a transition that once took decades. The simulation separates two things that are easy to confuse. The loss to each displaced worker is about the same at either speed. What speed changes is how many people are out of work at once and how much the programme costs in its worst year.

## What it finds

| | Fast wave (4 years) | Slow wave (20 years) |
|---|---|---|
| Share of cohort displaced | 17% | 17% |
| Earnings loss per displaced worker over ten years | $162,000 | $162,000 |
| Peak share of cohort out of work | 3.8% | 0.9% |
| Peak yearly cost of a direct transfer, share of wage bill | 1.1% | 0.2% |

| Policy | Net loss per worker | Cost per worker | Loss avoided per dollar |
|---|---|---|---|
| No new policy | $162,000 | $0 | |
| Direct transfer | $152,000 | $15,100 | 0.68 |
| Wage insurance | $142,000 | $14,300 | 1.41 |
| Retraining | $132,000 | $7,200 | 4.25 |

A transfer returns less than a dollar of benefit per dollar because it is assumed to slow the return to work slightly. Wage insurance returns more than a dollar because it is assumed to speed it up. Retraining looks best by a wide margin, and that result rests entirely on the assumption that it halves the wage loss, which real programmes often fail to do. The ranking of policies is an input as much as an output. The speed result is the robust one: the same displacement delivered five times faster produces about four times the peak joblessness and between four and five times the peak yearly cost.

## How to run

```
pip install -r requirements.txt
python simulate.py
pytest
```

## Outputs

`outputs/policy_results.csv` has every measure for each speed and policy. `outputs/policy_comparison.png` shows net loss per worker and programme cost in the worst year.

## How the model works

Each worker has a wage drawn from a lognormal distribution and an exposure score drawn from a beta distribution. Adoption follows a logistic curve, and a worker's chance of displacement in a month is the new adoption that month times exposure times a scale factor. A displaced worker finds a job with probability 0.10 a month and returns at 25 percent lower pay, which recovers by one point a year. Each displaced worker is followed for ten years and losses are discounted at 3 percent. Every parameter and its basis is in `params.json`.

## Limitations

The 25 percent wage loss follows Jacobson, LaLonde and Sullivan (1993) and the rest of the parameters are assumptions. Workers are displaced at most once, the job finding rate does not fall when many people are searching at the same time, and existing programmes such as Employment Insurance are ignored. The second of these means the model understates the harm of a fast wave. There is no general equilibrium: new jobs created by AI do not appear.

Saif Rehman, MMAI, Smith School of Business, Queen's University
