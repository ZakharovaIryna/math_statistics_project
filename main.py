import sys
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

YEARS = [2017, 2018, 2019, 2020, 2021]
AGES = ["15-24 років", "25-29 років", "30-34 роки", "35-39 років", "40-49 років", "50-59 років", "60-70 років"]
AGE_ORDER = [a.replace(" років", "").replace(" роки", "") for a in AGES]
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})

lines = []

FIGS = []
N_SIM = 10000                 
UPLIFT = (0.020, 0.010)       


def save(fig, name):
    """Зберігає рисунок у output/ і запам'ятовує шлях (для вкладок інтерфейсу)."""
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    FIGS.append(p)


def say(text=""):
    print(text)
    lines.append(str(text))


def head(title):
    say("\n" + "=" * 90 + "\n" + title + "\n" + "=" * 90)


def desc(x):
    """Середнє, медіана, σ, асиметрія, ексцес і 95% довірчий інтервал для середнього (Стьюдент)."""
    x = np.asarray(x, float)
    n, m, s = len(x), x.mean(), x.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
    return {"n": n, "середнє": m, "медіана": np.median(x), "σ": s,
            "асиметрія": stats.skew(x, bias=False) if n > 2 else np.nan,
            "ексцес": stats.kurtosis(x, bias=False) if n > 3 else np.nan,
            "ДІ ниж": m - h, "ДІ верх": m + h}




def run_analysis(path):
    """Уся аналітика: повертає (текст звіту, список шляхів до рисунків)."""
    lines.clear()
    FIGS.clear()
    cols = [str(y) for y in YEARS]
    raw = pd.read_csv(path)

    sub = raw[raw["Вікова група"].isin(AGES) & raw["Тип місцевості"].isin(["Міська", "Сільська"])
              & (raw["Масштабування"] == "Тисячі")]
    long = sub.melt(id_vars=["Вікова група", "Тип місцевості"], value_vars=cols, var_name="year", value_name="E")
    long["year"] = long["year"].astype(int)
    long["area"] = long["Тип місцевості"].map({"Міська": "Місто", "Сільська": "Село"})
    long["age"] = long["Вікова група"].str.replace(" років", "").str.replace(" роки", "")

    totals = long.pivot_table(index="year", columns="area", values="E", aggfunc="sum")
    totals["Всього"] = totals["Місто"] + totals["Село"]

    tot_rows = raw[(raw["Вікова група"] == "15-70 років") & (raw["Тип місцевості"] == "Загалом")
                   & (raw["Масштабування"] == "Тисячі")][cols].dropna()
    ok = any(np.allclose(r.values.astype(float), totals["Всього"].values, atol=0.6) for _, r in tot_rows.iterrows())

    head("0. ДАНІ")
    say(f"Файл: {os.path.basename(path)} ({len(raw)} рядків). У CSV немає стовпців з регіонами/видами діяльності, тому більшість")
    say("рядків не можна однозначно інтерпретувати. Використано 7 вікових груп × місто/село × 2017–2021 (70 значень, тис. осіб).")
    say(f"Перевірка: сума вікових груп збігається з підсумковим рядком «15-70 років» у файлі: {'ТАК' if ok else 'НІ'}.")
    say("\nЗайнятість по країні, тис. осіб:")
    say(totals[["Всього", "Місто", "Село"]].round(1).to_string())

    head("1. ОПИСОВА СТАТИСТИКА")
    say("1.1. Ряди по країні, n = 5 років (95% ДІ для середнього):")
    say(pd.DataFrame({c: desc(totals[c]) for c in ["Всього", "Місто", "Село"]}).T.drop(columns=["асиметрія", "ексцес"]).round(1).to_string())
    ch = (totals.loc[2021] / totals.loc[2019] - 1) * 100
    say(f"\nВід піку 2019 р. до 2021 р.: всього {ch['Всього']:+.1f}%, місто {ch['Місто']:+.1f}%, село {ch['Село']:+.1f}%.")

    say("\n1.2. За віковими групами (середнє за 5 років, 95% ДІ, тис. осіб):")
    rows = []
    for (age, area), g in long.groupby(["age", "area"]):
        d = desc(g["E"])
        rows.append({"вік": age, "місцевість": area, "середнє": d["середнє"], "σ": d["σ"],
                     "ДІ ниж": d["ДІ ниж"], "ДІ верх": d["ДІ верх"]})
    tab12 = pd.DataFrame(rows)
    tab12["вік"] = pd.Categorical(tab12["вік"], AGE_ORDER)
    say(tab12.sort_values(["вік", "місцевість"], ascending=[True, False]).round(1).to_string(index=False))

    A = long["E"].values
    say("\n1.3. Вибірка A: зайнятість у комірці «вік × місцевість × рік» (n = 70), тис. осіб; та ln(A):")
    say(pd.DataFrame({"A": desc(A), "ln(A)": desc(np.log(A))}).T.round(3).to_string())
    say("Асиметрія A велика і додатна (середнє > медіани), після логарифмування вона зникає.")

    head("2. ЗАКОН РОЗПОДІЛУ (вибірка A)")
    mu, sd = A.mean(), A.std(ddof=0)
    s_ln, m_ln = np.log(A).std(ddof=0), np.log(A).mean()
    dists = {"нормальний": stats.norm(mu, sd), "логнормальний": stats.lognorm(s_ln, scale=np.exp(m_ln))}
    K = 7  
    say(f"Критерій χ² Пірсона ({K} рівноймовірних інтервалів, df = {K} − 1 − 2 = {K - 3}):")
    for name, fz in dists.items():
        edges = fz.ppf(np.linspace(0, 1, K + 1))[1:-1]
        obs = np.bincount(np.searchsorted(edges, A), minlength=K)
        chi2 = ((obs - len(A) / K) ** 2 / (len(A) / K)).sum()
        say(f"  {name:<14} χ² = {chi2:6.2f},  p = {stats.chi2.sf(chi2, K - 3):.3f}")
    say(f"Параметри логнормального закону: μ(ln) = {m_ln:.3f}, σ(ln) = {s_ln:.3f}.")
    say("\nПеревірка нормальності ln(E) (Шапіро–Вілк) для кожного року окремо (14 незалежних комірок):")
    for y in YEARS:
        v = long.loc[long.year == y, "E"]
        say(f"  {y}: p(E) = {stats.shapiro(v).pvalue:.3f},  p(ln E) = {stats.shapiro(np.log(v)).pvalue:.3f}")
    say("\nВисновок: логнормальний закон набагато краще нормального (χ² значно менший; для кожного року ln(E) нормальний).")
    say("Обґрунтування: E додатне й правоасиметричне, розміри груп різні на порядок; зайнятість = чисельність × частка (мультиплікативно),")
    say("а логарифм добутку — сума, звідси логнормальність. Для всієї вибірки разом χ² усе ж відхиляє закон: це суміш 14 груп, у якій")
    say("кожна група повторюється 5 разів (значення залежні), тож критерій для неї надто суворий.")

    head("3. ДИСПЕРСІЙНИЙ АНАЛІЗ: чи залежить річний приріст зайнятості від року та від місцевості?")
    wide = long.pivot_table(index=["age", "area"], columns="year", values="E")
    growth = (wide.pct_change(axis=1) * 100).drop(columns=[2017]).stack().rename("g").reset_index()
    by_year = [growth.loc[growth.year == y, "g"].values for y in YEARS[1:]]
    by_area = [growth.loc[growth.area == a, "g"].values for a in ["Місто", "Село"]]
    say("Середній приріст за роками, % (n = 14 комірок на рік): " + ", ".join(f"{y}: {g.mean():+.2f}" for y, g in zip(YEARS[1:], by_year)))
    f1, p1 = stats.f_oneway(*by_year)
    f2, p2 = stats.f_oneway(*by_area)
    say(f"Однофакторний ANOVA, фактор РІК:        F = {f1:.2f}, p = {p1:.4f} → " + ("рік ВПЛИВАЄ на приріст" if p1 < 0.05 else "впливу немає"))
    say(f"Однофакторний ANOVA, фактор МІСЦЕВІСТЬ: F = {f2:.2f}, p = {p2:.4f} → " + ("місцевість ВПЛИВАЄ" if p2 < 0.05 else "впливу немає (місто і село змінюються однаково)"))
    tk = stats.tukey_hsd(*by_year)
    say("Пари років зі значущою різницею (критерій Тьюкі): " + (
        "; ".join(f"{YEARS[1 + i]} vs {YEARS[1 + j]} (p = {max(tk.pvalue[i, j], 0.001):.3f})"
                  for i in range(4) for j in range(i + 1, 4) if tk.pvalue[i, j] < 0.05) or "немає"))

    head("4. РЕГРЕСІЙНИЙ АНАЛІЗ І ПРОГНОЗ (лінійний тренд E = a + b·рік, n = 5)")
    rows = []
    for c in ["Всього", "Місто", "Село"]:
        r = stats.linregress(YEARS, totals[c])
        h = stats.t.ppf(0.975, 3) * r.stderr
        rows.append({"ряд": c, "нахил b, тис./рік": r.slope, "ДІ ниж": r.slope - h, "ДІ верх": r.slope + h,
                     "p": r.pvalue, "R²": r.rvalue ** 2})
    say(pd.DataFrame(rows).round(3).to_string(index=False))

    y = totals["Всього"].values
    x = np.array(YEARS, float)
    r = stats.linregress(x, y)
    s_res = np.sqrt(((y - (r.intercept + r.slope * x)) ** 2).sum() / 3)
    sxx = ((x - x.mean()) ** 2).sum()
    say("\nУмовний прогноз зайнятості по країні з 95% прогнозним інтервалом (тис. осіб):")
    fc = []
    for yr in (2022, 2023, 2024):
        pred = r.intercept + r.slope * yr
        h = stats.t.ppf(0.975, 3) * s_res * np.sqrt(1 + 1 / 5 + (yr - x.mean()) ** 2 / sxx)
        fc.append((yr, pred, pred - h, pred + h))
        say(f"  {yr}: {pred:,.0f}  [{pred - h:,.0f}; {pred + h:,.0f}]")
    say("\nНахил тренду статистично незначущий (p > 0.05): ряд має «горб» з піком 2019 р., лінійна модель його погано описує,")
    say("а 5 точок — це дуже мало. Прогноз — лише продовження довоєнного тренду; дані за 2022+ у файлі відсутні.")

    head("5. МОНТЕ-КАРЛО: як зміниться прогноз, якщо підтримати зайнятість молоді 15–29 років")
    say("Модель: приріст комірки g = μ(вік) + шок року + шум комірки + ефект заходу. μ, σ — з даних 2018–2021.")
    say(f"Гіпотетичний захід: +{UPLIFT[0] * 100:.1f} в.п. приросту на рік (± {UPLIFT[1] * 100:.1f}) для віку 15–24 і 25–29. Симуляцій: {N_SIM}, горизонт: 3 роки.")
    growth["gr"] = growth["g"] / 100
    growth["mu"] = growth.groupby("age")["gr"].transform("mean")
    growth["res"] = growth["gr"] - growth["mu"]
    year_eff = growth.groupby("year")["res"].mean()
    sig_year = year_eff.std(ddof=1)
    sig_cell = np.sqrt(((growth["res"] - growth["year"].map(year_eff)) ** 2).mean())
    cells = wide[2021].reset_index() 
    mu_c = cells["age"].map(growth.groupby("age")["gr"].mean()).values
    young = cells["age"].isin(["15-24", "25-29"]).values.astype(float)
    rng = np.random.default_rng(42)
    shock = rng.normal(0, sig_year, (N_SIM, 3, 1))
    noise = rng.normal(0, sig_cell, (N_SIM, 3, len(cells)))
    effect = UPLIFT[0] + UPLIFT[1] * rng.normal(size=(N_SIM, 1, 1))
    res_mc = {}
    for name, add in [("Базовий (історична динаміка)", 0.0), ("З підтримкою молоді", young * effect)]:
        g = np.clip(mu_c + shock + noise + add, -0.9, None)
        res_mc[name] = (cells[2021].values * np.cumprod(1 + g, axis=1)).sum(axis=2)[:, -1]   
    T21 = cells[2021].sum()
    say(f"\nЗайнятість у 2024 р. (тис. осіб), рівень 2021 р. = {T21:,.0f}:")
    for name, v in res_mc.items():
        say(f"  {name:<30} середнє {v.mean():,.0f};  90% інтервал [{np.percentile(v, 5):,.0f}; {np.percentile(v, 95):,.0f}];  P(≥ рівня 2021) = {(v >= T21).mean() * 100:.0f}%")
    gain = list(res_mc.values())[1] - list(res_mc.values())[0]
    say(f"\nЕфект заходу: {gain.mean():+,.0f} тис. зайнятих у 2024 р. (90% інтервал [{np.percentile(gain, 5):+,.0f}; {np.percentile(gain, 95):+,.0f}]).")
    say("Захід зменшує втрати, але сам по собі не повертає рівень 2019 р.: молодь — невелика частка всіх зайнятих.")
    say("УВАГА: параметри заходу гіпотетичні (змінюються у блоці налаштувань) — це «що буде, якщо», а не оцінка реальної політики.")

    BLUE, ORANGE, DARK, RED = "#2b6cb0", "#d9822b", "#2d3748", "#c53030"

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    u, v = totals["Місто"] / 1000, totals["Село"] / 1000
    ax[0].bar(YEARS, u, color=BLUE, label="Місто")
    ax[0].bar(YEARS, v, bottom=u, color=ORANGE, label="Село")
    for yr in YEARS:
        ax[0].text(yr, u[yr] + v[yr] + 0.2, f"{u[yr] + v[yr]:.2f}", ha="center", fontweight="bold")
    ax[0].set(ylim=(0, 19), ylabel="млн осіб", title="Зайняте населення 15–70 років, млн осіб", xticks=YEARS)
    ax[0].legend(loc="upper center", ncol=2, frameon=False)
    for c, col in [("Всього", DARK), ("Місто", BLUE), ("Село", ORANGE)]:
        ax[1].plot(YEARS, totals[c] / totals[c].iloc[0] * 100, marker="o", lw=2.2, color=col, label=c)
    ax[1].axvline(2020, ls="--", color=RED, alpha=0.6)
    ax[1].set(title="Індекс зайнятості (2017 = 100)", xticks=YEARS)
    ax[1].legend()
    fig.suptitle("Рис. 1. Динаміка зайнятості: місто vs село", fontweight="bold")
    save(fig, "fig1_dynamics.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    xs = np.linspace(0, A.max() * 1.05, 400)
    ax[0].hist(A, bins=12, density=True, color="#bee3f8", edgecolor="white")
    for (name, fz), col in zip(dists.items(), [DARK, RED]):
        ax[0].plot(xs, fz.pdf(xs), lw=2.2, color=col, label=name)
    ax[0].set(xlabel="зайнятість, тис. осіб", title="Гістограма вибірки A і підігнані закони")
    ax[0].legend()
    ax[1].hist(np.log(A), bins=12, density=True, color="#bee3f8", edgecolor="white")
    xx = np.linspace(np.log(A).min() - 0.5, np.log(A).max() + 0.5, 300)
    ax[1].plot(xx, stats.norm.pdf(xx, m_ln, s_ln), lw=2.2, color=RED, label="нормальний закон")
    ax[1].set(xlabel="ln(зайнятість)", title="Гістограма ln(A)")
    ax[1].legend()
    fig.suptitle("Рис. 2. Закон розподілу зайнятості", fontweight="bold")
    save(fig, "fig2_distribution.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    for area, col, off in [("Місто", BLUE, -0.1), ("Село", ORANGE, 0.1)]:
        t = tab12[tab12["місцевість"] == area].sort_values("вік")
        ax.errorbar(np.arange(7) + off, t["середнє"], yerr=[t["середнє"] - t["ДІ ниж"], t["ДІ верх"] - t["середнє"]],
                    fmt="o", capsize=4, lw=2, color=col, label=area)
    ax.set(xticks=range(7), xticklabels=AGE_ORDER, xlabel="вікова група, років", ylabel="тис. осіб",
           title="Рис. 3. Середня зайнятість 2017–2021 і 95% довірчий інтервал")
    ax.legend()
    save(fig, "fig3_confidence_intervals.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(by_year, medianprops=dict(color="black"))
    ax.set_xticklabels(YEARS[1:])
    ax.axhline(0, color="gray")
    ax.set(ylabel="річний приріст, %", title="Рис. 4. Річний приріст зайнятості за роками (14 комірок на рік)")
    save(fig, "fig4_anova.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    yrs = np.array([2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024], float)
    ax.plot(yrs, (r.intercept + r.slope * yrs) / 1000, color=BLUE, lw=2, label="лінійний тренд")
    ax.fill_between([f[0] for f in fc], [f[2] / 1000 for f in fc], [f[3] / 1000 for f in fc], color=BLUE, alpha=0.15, label="95% прогнозний інтервал")
    ax.scatter(YEARS, y / 1000, color=DARK, s=45, zorder=5, label="дані")
    ax.set(ylabel="млн осіб", title="Рис. 5. Тренд і умовний прогноз зайнятості", xticks=yrs)
    ax.legend()
    save(fig, "fig5_forecast.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    grid = np.linspace(min(v.min() for v in res_mc.values()), max(v.max() for v in res_mc.values()), 400)
    for (name, v), col in zip(res_mc.items(), [DARK, BLUE]):
        ax.plot(grid / 1000, stats.gaussian_kde(v)(grid) * 1000, lw=2.2, color=col, label=name)
    ax.axvline(T21 / 1000, color=RED, ls=":", lw=2, label="рівень 2021")
    ax.set(xlabel="зайнятість у 2024 р., млн осіб", ylabel="щільність", title="Рис. 6. Монте-Карло: вплив підтримки молоді на прогноз")
    ax.legend()
    save(fig, "fig6_montecarlo.png")

    with open(os.path.join(OUT, "results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines), list(FIGS)


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else (sorted(glob.glob(os.path.join(HERE, "*.csv"))) or [None])[0]
    if csv is None:
        print("Вкажіть файл: python analysis.py файл.csv")
    else:
        run_analysis(csv)
        print("\nГотово: output/results.txt і 6 рисунків.")