"""Simulate a cohort of workers through a wave of AI displacement and compare
what three income support policies cost and how much of the loss they cover.

Usage:
    python simulate.py
"""

import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")


def load_params(path=os.path.join(HERE, "params.json")):
    with open(path) as f:
        return json.load(f)


def adoption_curve(months, midpoint_year, years_10_to_90):
    """Logistic adoption. The second argument sets how fast the wave moves."""
    t = np.arange(months) / 12.0
    k = 2 * np.log(9) / years_10_to_90
    return 1.0 / (1.0 + np.exp(-k * (t - midpoint_year)))


def draw_cohort(p, rng):
    n = p["workers"]
    wage = rng.lognormal(np.log(p["median_monthly_wage"]), p["wage_sigma"], n)
    exposure = rng.beta(p["exposure_alpha"], p["exposure_beta"], n)
    return wage, exposure


def draw_displacement(exposure, adoption, p, rng):
    """Month each worker is displaced, or the horizon if never."""
    months = len(adoption)
    new_adoption = np.diff(adoption, prepend=adoption[0])
    hazard = np.outer(new_adoption, exposure) * p["displacement_scale"]
    hit = rng.random((months, len(exposure))) < hazard
    first = np.where(hit.any(axis=0), hit.argmax(axis=0), months)
    return first


def run_policy(policy, wage, p, rng):
    """Follow displaced workers for a fixed window after the job loss.
    Returns earnings loss, support received, programme cost (all present
    value at the displacement date) and months out of work."""
    window = p["follow_years"] * 12
    n = len(wage)
    rules = p["policies"][policy]
    reemploy = np.full(n, p["monthly_reemployment_prob"])
    wage_loss = np.full(n, p["wage_loss_on_reemployment"])
    wait = np.zeros(n, dtype=int)
    fixed_cost = np.zeros(n)

    if rules.get("retraining_cost"):
        takes = rng.random(n) < rules["take_up"]
        wait[takes] = rules["training_months"]
        reemploy[takes] = rules["reemployment_prob_after"]
        wage_loss[takes] = rules["wage_loss_after"]
        fixed_cost[takes] = rules["retraining_cost"]
    if rules.get("search_slowdown"):
        reemploy = reemploy * (1 - rules["search_slowdown"])
    if rules.get("search_speedup"):
        reemploy = reemploy * (1 + rules["search_speedup"])

    spell = wait + rng.geometric(reemploy)
    t = np.arange(window)[:, None]
    discount = (1 + p["annual_discount_rate"]) ** (-t / 12.0)
    out_of_work = t < spell
    years_back = np.clip((t - spell) / 12.0, 0, None)
    gap = np.clip(wage_loss - p["wage_recovery_per_year"] * years_back, 0, None)
    earnings = np.where(out_of_work, 0.0, wage * (1 - gap))
    loss = ((wage - earnings) * discount).sum(axis=0)

    support = np.zeros((window, n))
    if rules.get("monthly_transfer"):
        paid = out_of_work & (t < rules["max_months"])
        support += np.where(paid, np.minimum(rules["monthly_transfer"], wage), 0.0)
    if rules.get("wage_insurance_share"):
        paid = (~out_of_work) & (t < spell + rules["insurance_months"])
        top_up = np.minimum(rules["wage_insurance_share"] * wage * gap, rules["monthly_cap"])
        support += np.where(paid, top_up, 0.0)
    support_pv = (support * discount).sum(axis=0)
    return loss, support_pv, support_pv + fixed_cost, spell


def calendar_view(displaced_at, spell, cost, wage_all, months):
    """Peak share of the cohort out of work and peak yearly programme cost
    as a share of the cohort wage bill."""
    change = np.zeros(months + 1)
    np.add.at(change, displaced_at, 1)
    np.add.at(change, np.minimum(displaced_at + spell, months), -1)
    out_of_work = np.cumsum(change)[:months] / len(wage_all)
    yearly_cost = np.zeros(months // 12 + 1)
    np.add.at(yearly_cost, displaced_at // 12, cost)
    wage_bill = wage_all.sum() * 12
    return out_of_work.max(), yearly_cost.max() / wage_bill


def run_all(p, seed=0):
    months = p["horizon_years"] * 12
    rows = []
    for speed, years in p["speeds"].items():
        for policy in p["policies"]:
            rng = np.random.default_rng(seed)
            wage_all, exposure = draw_cohort(p, rng)
            adoption = adoption_curve(months, p["midpoint_as_share_of_wave"] * years, years)
            displaced_at = draw_displacement(exposure, adoption, p, rng)
            hit = displaced_at < months
            loss, support, cost, spell = run_policy(policy, wage_all[hit], p, rng)
            peak_out, peak_cost = calendar_view(displaced_at[hit], spell, cost, wage_all, months)
            rows.append({
                "speed": speed,
                "policy": policy,
                "share_displaced": hit.mean(),
                "peak_share_out_of_work": peak_out,
                "peak_yearly_cost_share_of_wage_bill": peak_cost,
                "loss_per_displaced_worker": loss.mean(),
                "net_loss_after_support": (loss - support).mean(),
                "cost_per_displaced_worker": cost.mean(),
            })
    out = pd.DataFrame(rows)
    base = out[out["policy"] == "no new policy"].set_index("speed")["net_loss_after_support"]
    out["loss_avoided"] = out["speed"].map(base) - out["net_loss_after_support"]
    out["loss_avoided_per_dollar"] = (out["loss_avoided"] / out["cost_per_displaced_worker"]).fillna(0)
    return out


def plot_results(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    policies = list(results["policy"].unique())
    speeds = list(results["speed"].unique())
    width = 0.8 / len(speeds)
    for i, speed in enumerate(speeds):
        part = results[results["speed"] == speed].set_index("policy").loc[policies]
        x = np.arange(len(policies)) + i * width
        axes[0].bar(x, part["net_loss_after_support"], width, label=speed)
        axes[1].bar(x, 100 * part["peak_yearly_cost_share_of_wage_bill"], width, label=speed)
    for ax in axes:
        ax.set_xticks(np.arange(len(policies)) + width * (len(speeds) - 1) / 2)
        ax.set_xticklabels(policies, rotation=15, ha="right")
        ax.legend(title="adoption speed")
    axes[0].set_ylabel("present value, dollars")
    axes[0].set_title("Earnings loss per displaced worker after support")
    axes[1].set_ylabel("percent of the cohort wage bill")
    axes[1].set_title("Programme cost in the worst year")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = load_params()
    os.makedirs(OUT, exist_ok=True)
    results = run_all(p)
    results.to_csv(os.path.join(OUT, "policy_results.csv"), index=False)
    plot_results(results, os.path.join(OUT, "policy_comparison.png"))
    pd.set_option("display.width", 200)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
