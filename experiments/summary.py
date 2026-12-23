"""Check the saved CPU pairs and MMLU subject counts, then render the copy curve."""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("softmax", "sba")
STEPS = [0, 32, 64, 128, 256]


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def copy_totals(record):
    pairs = record["pairs"]
    n = record["test_strings_per_seed"]
    require(record["device"] == "cpu" and not record["smoke"], "expected the full CPU run")
    require(record["checkpoints"] == STEPS, "unexpected checkpoints")
    require([r["seed"] for r in pairs] == list(range(8)), "expected seeds 0 to 7")
    require(n == 256 and record["config"]["block_size"] == 16, "unexpected task size")
    rows = []
    for index, step in enumerate(STEPS):
        hits = {arm: [] for arm in ARMS}
        for pair in pairs:
            for arm in ARMS:
                label = f"seed {pair['seed']} / {arm} / step {step}"
                require(len(pair[arm]) == len(STEPS), label + " missing checkpoint")
                rec = pair[arm][index]
                strings, tokens = rec["strings_correct"], rec["tokens_correct"]
                require(rec["step"] == step, label + " wrong step")
                require(type(strings) is int and type(tokens) is int, label + " invalid counts")
                require(0 <= strings <= n, label + " invalid exact score")
                require(8 * strings <= tokens <= 7 * n + strings, label + " inconsistent token count")
                loss = rec["mean_token_loss"]
                require(math.isfinite(loss) and loss >= 0, label + " invalid loss")
                hits[arm].append(strings)
        paired = list(zip(hits["softmax"], hits["sba"]))
        rows.append({"step": step, "total": n * len(pairs),
                     **{k: sum(v) for k, v in hits.items()},
                     "softmax_wins": sum(a > b for a, b in paired),
                     "tied_seeds": sum(a == b for a, b in paired),
                     "sba_wins": sum(a < b for a, b in paired)})
    return rows


def quick_scores():
    counts = []
    for name in ("base", "b200"):
        path = HERE.parent / "sba_math_handoff" / f"mmlu_{name}_final_quick.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data["subject_results"]
        require(len(items) == 57, f"{name} expected 57 subjects")
        for key, val in items.items():
            c = val["correct"]
            require(type(c) is int and 0 <= c <= 5 and val["total"] == 5, key + " invalid counts")
            require(math.isclose(c / 5, val["accuracy"]), key + " accuracy mismatch")
        hits = {key: val["correct"] for key, val in items.items()}
        total = sum(hits.values())
        require(total == data["total_correct"] and data["total_questions"] == 285, name + " total mismatch")
        require(math.isclose(total / 285, data["overall_accuracy"]), name + " accuracy mismatch")
        counts.append(hits)
    base, converted = counts
    require(base.keys() == converted.keys(), "subject sets differ")
    delta = [converted[k] - base[k] for k in base]
    return {"base": sum(base.values()), "converted": sum(converted.values()), "total": 285,
            "lower": sum(d < 0 for d in delta), "same": delta.count(0), "higher": sum(d > 0 for d in delta)}


def chart(rows):
    blue, orange, ink = "#12589a", "#b33f12", "#142f43"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 410" width="940" height="410" role="img">',
        '<title>Exact copies at five training checkpoints</title>',
        '<rect width="940" height="410" rx="18" fill="#f6f9fb"/>',
        f'<g font-family="Arial, sans-serif" font-size="17" fill="{ink}">',
        '<text x="35" y="43" font-weight="bold" font-size="24">All eight predictions correct</text>',
        '<text x="35" y="71">8 seeds  ×  256 held-out strings per seed</text>',
        f'<text x="614" y="47" fill="{blue}" font-weight="bold">●  Softmax</text>',
        f'<text x="781" y="47" fill="{orange}" font-weight="bold">◆  SBA</text>',
    ]
    for tick in (0, 25, 50, 75, 100):
        y = 316 - 2.1 * tick
        parts += [f'<text x="76" y="{y+6:g}" text-anchor="end">{tick}%</text>',
                  f'<path d="M91 {y:g}H890" stroke="#ccd8e2"/>']
    for step in STEPS:
        x = 102 + step * 3
        parts.append(f'<text x="{x}" y="349" text-anchor="middle">{step}</text>')
    parts.append('<text x="486" y="387" text-anchor="middle">Optimizer steps</text>')
    for key, color in zip(ARMS, (blue, orange)):
        xy = [(102 + row["step"] * 3, 316 - 210 * row[key] / row["total"]) for row in rows]
        points = " ".join(f"{x},{y:.2f}" for x, y in xy)
        dash = ' stroke-dasharray="10 5"' if key == "sba" else ""
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3.5"{dash}/>')
        for x, y in xy:
            if key == "softmax":
                parts.append(f'<circle cx="{x}" cy="{y:.2f}" r="8" fill="{color}"/>')
            else:
                parts.append(f'<path d="M{x} {y-6:.2f}l6 6 -6 6 -6 -6Z" fill="{color}" stroke="white"/>')
        x, y = xy[2]
        label_y = y + (29 if key == "softmax" else 11)
        parts.append(f'<text x="{x+21}" y="{label_y:.2f}" fill="{color}" font-weight="bold">'
                     f'{rows[2][key]/rows[2]["total"]:.1%}</text>')
    return "\n".join(parts + ["</g>", "</svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true", help="print totals and paired counts")
    p.add_argument("--write", action="store_true", help="regenerate copy.svg from the saved run")
    p.add_argument("--input", type=Path, default=HERE / "copy_cpu.json",
                   help="full copy_task.py --json run to compare with the chart")
    args = p.parse_args()
    svg = HERE / "copy.svg"
    try:
        rows = copy_totals(json.loads(args.input.read_text(encoding="utf-8-sig")))
        scores = quick_scores()
        rendered = chart(rows)
        if args.write:
            svg.write_text(rendered, encoding="utf-8", newline="\n")
        require(svg.read_text(encoding="utf-8") == rendered, "chart differs, inspect results before --write")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as err:
        p.error(f"check {args.input} and the two MMLU quick files: {err}")
    if args.json:
        print(json.dumps({"copy": rows, "mmlu_quick": scores, "chart": svg.name}))
    else:
        print("Step    Softmax    SBA    Total   Softmax / tied / SBA seeds")
        for r in rows:
            print(f"{r['step']:4} {r['softmax']:10} {r['sba']:6} {r['total']:8}       "
                  f"{r['softmax_wins']} / {r['tied_seeds']} / {r['sba_wins']}")
        print(f"MMLU quick: {scores['base']} vs {scores['converted']} of {scores['total']}")
        print(f"Converted subjects: {scores['lower']} lower, {scores['same']} tied, {scores['higher']} higher")
        print("Verified experiments/copy.svg")


if __name__ == "__main__":
    main()
