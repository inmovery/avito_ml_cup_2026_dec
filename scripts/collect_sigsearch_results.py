#!/usr/bin/env python3
"""Собирает результаты стенда sigsearch из сырых логов в таблицы и графики. Только стандартная библиотека.

    python scripts/collect_sigsearch_results.py

Читает  docs/logs/runcrate_harness/search_*.log
Пишет   docs/results/sigsearch_runs.csv   каждый прогон, по строке
        docs/results/sigsearch_runs.md    средние по сидам и все прогоны
        docs/img/sets.svg, docs/img/levels.svg
"""
from __future__ import annotations

import csv
import re
from collections import OrderedDict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "docs/logs/runcrate_harness"
OUT = ROOT / "docs/results"
IMG = ROOT / "docs/img"
SIGMA = 0.00096  # шум разности двух обучений, пять баз с разными сидами

SCREEN = re.compile(
    r"SCREEN \| (\S+) \| (\d+) \| ([+-][\d.]+) \(([+-][\d.]+)\)(?: z'=[+-][\d.]+)? \| ([+-][\d.]+) \| ([+-][\d.]+)"
    r" \| ([+-][\d.]+) \([^)]*\) \| ([+-][\d.]+) \(([+-][\d.]+)\) \| ([+-][\d.]+) \|")
ARM = re.compile(r"arm (\S+): feats=(\d+) k=(\d+) val=([\d.]+) stale=([\d.]+) hold=([\d.]+)")

# префикс файла -> этап; порядок важен
STAGES = [
    ("null", "1. Калибровка шума"), ("c_", "2. Комбинации"), ("v_", "3. Повторы на других сидах"),
    ("n4_", "4. Новые сигналы"), ("o5_", "5. prandom и a3"), ("h6_", "6. Hold из случайных лент"),
    ("w7_", "7. Максимальные сборки"), ("w8", "8. Входы открытого рецепта"), ("", "1. Скрининг"),
]
BASE_951 = 0.36785  # база основного прогона: в логах с кэшем строка базы не печатается
CACHED_BASE = {"1951": 0.36839, "2951": 0.36844}
FIELDS = ["stage", "arm", "seed", "hold", "features", "trees", "d_val", "z_feeds", "z_model", "val", "d_early",
          "d_late", "d_stale", "d_hold", "z_hold", "d_cold", "valid", "log"]


def parse() -> tuple[list[dict], dict[str, float]]:
    rows, seen, nulls = [], set(), {}
    files = sorted(LOGS.glob("search_*.log"), key=lambda p: (p.stem == "search_final", p.stem))
    for path in files:
        tag = path.stem.removeprefix("search_")
        stage = next(s for pre, s in STAGES if tag.startswith(pre))
        m = re.search(r"_s(\d+)$", tag)
        seed = m[1] if m else "951"
        arms = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if a := ARM.search(line):
                arms[a[1]] = dict(k=int(a[3]), val=float(a[4]))
                if tag.startswith("null"):
                    nulls[tag] = float(a[4])
            s = SCREEN.search(line)
            if not s:
                continue
            arm, d, z = s[1], float(s[3]), float(s[4])
            key = (arm, seed, s[3], s[8])
            if key in seen:  # тот же прогон, перечитанный из кэша
                continue
            seen.add(key)
            se = abs(d / z) if z else None
            rows.append(dict(
                stage=stage, arm=arm + ("_600trees" if tag.endswith("r600") else ""), seed=seed,
                hold="random" if tag.startswith("h6_") else "production", features=int(s[2]),
                trees=arms.get(arm, {}).get("k", ""), d_val=d, z_feeds=z,
                z_model=round(d / (se**2 + SIGMA**2) ** 0.5, 1) if se else "",
                val=arms.get(arm, {}).get("val", ""), d_early=float(s[5]), d_late=float(s[6]),
                d_stale=float(s[7]), d_hold=float(s[8]), z_hold=float(s[9]), d_cold=float(s[10]),
                # в первом прогоне волны 8 входы открытого рецепта были перемешаны по строкам
                valid=0 if tag == "w8_s951" and arm in ("max_pos_old", "old_in34") else 1, log=path.name))
    # val для строк, взятых из кэша: значение Δ плюс база
    for r in rows:
        if r["val"] == "":
            if r["log"].startswith("search_w8"):
                r["val"] = round(0.36866 + r["d_val"], 5)
            else:
                r["val"] = round(BASE_951 + r["d_val"], 5)
    return rows, nulls


def f(x: float) -> str:
    return f"{x:+.5f}".replace("-", "−")


def summary(rows: list[dict]) -> list[dict]:
    g: OrderedDict[str, list[dict]] = OrderedDict()
    for r in rows:
        if r["valid"] and r["hold"] == "production":
            g.setdefault(r["arm"], []).append(r)
    out = []
    for arm, rs in g.items():
        out.append(dict(arm=arm, n=len(rs), seeds=len({r["seed"] for r in rs}), features=rs[0]["features"],
                        d=mean(r["d_val"] for r in rs), lo=min(r["d_val"] for r in rs),
                        hi=max(r["d_val"] for r in rs), val=mean(r["val"] for r in rs),
                        hold=mean(r["d_hold"] for r in rs), pts=[r["d_val"] for r in rs]))
    return sorted(out, key=lambda s: -s["d"])


def write_md(rows, summ, nulls) -> None:
    b = [0.36785, *nulls.values()]
    L = ["# Стенд sigsearch: все прогоны", "",
         "Файл создан скриптом [`scripts/collect_sigsearch_results.py`](../../scripts/collect_sigsearch_results.py) "
         "из сырых логов, вручную не правится. Те же строки в CSV: [`sigsearch_runs.csv`](sigsearch_runs.csv).", "",
         "Δ — изменение NDCG на val относительно базы из 134 признаков, обученной на тех же сидах. "
         "В скобках стоит само значение NDCG.", "",
         "## База с разными сидами", "",
         f"Пять одинаковых баз дали val {', '.join(f'{x:.5f}' for x in b)}: среднее {mean(b):.5f}. "
         "Этот разброс и есть шум обучения.", "",
         "## Средние по прогонам", "",
         "Сортировка по Δ. Наборы с одним прогоном оценены хуже остальных: "
         f"шум разности двух обучений {SIGMA}.", "",
         "| Набор | Признаков | Прогонов | Наборов сидов | Средний Δ val (NDCG) | Разброс Δ | Средний Δ hold |",
         "|---|---:|---:|---:|---|---|---:|"]
    for s in summ:
        rng = f"{f(s['lo'])} … {f(s['hi'])}" if s["n"] > 1 else "—"
        L.append(f"| `{s['arm']}` | {s['features']} | {s['n']} | {s['seeds']} | {f(s['d'])} ({s['val']:.5f}) | {rng} | {f(s['hold'])} |")
    L += ["", "## Все прогоны", "",
          "`z` считает только случайность лент. `z′` добавляет шум обучения, решения принимались по нему. "
          "Зачёркнутые строки недействительны: входы были перемешаны по строкам, прогон повторён.", ""]
    for stage in sorted({r["stage"] for r in rows}):
        L += [f"### {stage}", "",
              "| Набор | Сид | Деревьев | Δ val (NDCG) | z | z′ | Δ ранний | Δ поздний | Δ hold | Δ холодные |",
              "|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
        for r in (r for r in rows if r["stage"] == stage):
            x = "" if r["valid"] else "~~"
            L.append(f"| {x}`{r['arm']}`{x} | {r['seed']} | {r['trees'] or '—'} | {x}{f(r['d_val'])} ({r['val']:.5f}){x} | {r['z_feeds']:+.1f} | "
                     f"{r['z_model']:+.1f} | {f(r['d_early'])} | {f(r['d_late'])} | {f(r['d_hold'])} | {f(r['d_cold'])} |")
        L.append("")
    (OUT / "sigsearch_runs.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#2a78d6", "#eb6834"


def svg(w, h, title, body) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{title}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif" font-size="13">'
            f'<rect width="{w}" height="{h}" fill="#fff"/>{"".join(body)}</svg>\n')


def t(x, y, s, anchor="start", fill=INK, size=13, weight=400) -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{fill}" font-size="{size}" font-weight="{weight}">{s}</text>'


LABELS = {"max_pos_old": "max_pos + входы открытого рецепта", "max_pos": "max_pos: 11 групп вместе",
          "re_all": "re_all: 7 групп вместе", "core4_luo": "core4 + популярность", "core4": "core4: 4 группы",
          "pair_enc_l18": "кодировщик + геометрия ленты", "new_local18": "геометрия ленты",
          "re_encoder": "кодировщик истории", "re_comp": "конкуренция за историю",
          "old_prandom": "вероятность случайной ленты", "re_luo": "популярность без своего пользователя",
          "old_a3": "популярность a3", "placebo_noise": "плацебо: 8 колонок шума"}


def chart_sets(summ) -> str:
    by = {s["arm"]: s for s in summ}
    items = sorted((by[a] for a in LABELS), key=lambda s: -s["d"])
    W, L, R, top, row = 860, 290, 165, 76, 28
    H = top + row * len(items) + 44
    lo, hi = -0.002, 0.011
    X = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)
    bot = top + row * len(items)
    B = [t(16, 26, "Прирост NDCG на val от наборов признаков", size=16, weight=600),
         t(16, 47, "Точка — прогон на своих сидах, черта — среднее. Серая полоса — шум разности двух обучений, ±0.00096.", fill=INK2),
         f'<rect x="{X(-SIGMA):.1f}" y="{top-6}" width="{X(SIGMA)-X(-SIGMA):.1f}" height="{bot-top+6}" fill="#efefef"/>',
         t(W - 16, top - 10, "средний Δ (NDCG)", "end", INK2, 12)]
    for i in range(-1, 6):
        v = i * 0.002
        B += [f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top-6}" y2="{bot}" stroke="{"#9c9c9c" if i == 0 else GRID}"/>',
              t(X(v), bot + 20, "0" if i == 0 else f"{v:+.3f}".replace("-", "−"), "middle", INK2, 12)]
    for i, s in enumerate(items):
        y = top + row * i + row / 2
        B.append(t(L - 12, y + 4, LABELS[s["arm"]], "end"))
        for p in s["pts"]:
            B.append(f'<circle cx="{X(p):.1f}" cy="{y:.1f}" r="4.5" fill="{BLUE}" stroke="#fff" stroke-width="1.5"/>')
        B += [f'<line x1="{X(s["d"]):.1f}" x2="{X(s["d"]):.1f}" y1="{y-9:.1f}" y2="{y+9:.1f}" stroke="{INK}" stroke-width="2"/>',
              t(W - 16, y + 4, f"{f(s['d'])} ({s['val']:.4f})", "end")]
    return svg(W, H, "Прирост NDCG на val от наборов признаков", B)


def chart_levels(summ) -> str:
    best = max(s["val"] for s in summ)
    # полный val, 14 423 ленты; источники — docs/results.md
    items = [("T-B, трансформер", 0.35809, 0), ("T-C, HSTU + DCNv2 + SetRank", 0.37063, 0), ("T-D, деревья на всём train", 0.37282, 0),
             ("Бленд трёх моделей v2", 0.37581, 0), ("Деревья стенда, среднее 3 сидов", best, 0),
             ("Один учитель открытого рецепта, лучший", 0.39843, 1), ("Пул 8 учителей открытого рецепта", 0.40184, 1),
             ("Якорь: ансамбль студентов", 0.40225, 1)]
    W, L, R, top, row = 860, 300, 90, 92, 30
    H = top + row * len(items) + 44
    lo, hi = 0.35, 0.41
    X = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)
    bot = top + row * len(items)
    B = [t(16, 26, "Модели проекта на полном val (14 423 ленты)", size=16, weight=600),
         t(16, 47, "NDCG, больше — лучше. Ось начинается с 0.35.", fill=INK2)]
    for x, c, s in ((16, BLUE, "модели avito_v2"), (170, ORANGE, "открытый рецепт hivaze, наш запуск")):
        B += [f'<circle cx="{x+5}" cy="66" r="5" fill="{c}"/>', t(x + 16, 70, s, fill=INK2)]
    for i in range(7):
        v = 0.35 + i * 0.01
        B += [f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top-4}" y2="{bot}" stroke="{GRID}"/>',
              t(X(v), bot + 20, f"{v:.2f}", "middle", INK2, 12)]
    for i, (n, v, c) in enumerate(items):
        y = top + row * i + row / 2
        B += [t(L - 12, y + 4, n, "end"),
              f'<line x1="{X(lo):.1f}" x2="{X(v):.1f}" y1="{y}" y2="{y}" stroke="{ORANGE if c else BLUE}" stroke-width="2" opacity=".35"/>',
              f'<circle cx="{X(v):.1f}" cy="{y}" r="6" fill="{ORANGE if c else BLUE}"/>', t(X(v) + 13, y + 4, f"{v:.4f}")]
    return svg(W, H, "Модели проекта на полном val", B)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    rows, nulls = parse()
    summ = summary(rows)
    with open(OUT / "sigsearch_runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    write_md(rows, summ, nulls)
    (IMG / "sets.svg").write_text(chart_sets(summ), encoding="utf-8", newline="\n")
    (IMG / "levels.svg").write_text(chart_levels(summ), encoding="utf-8", newline="\n")
    print(f"{len(rows)} прогонов, {len(summ)} наборов, {sum(not r['valid'] for r in rows)} недействительных")


if __name__ == "__main__":
    main()
