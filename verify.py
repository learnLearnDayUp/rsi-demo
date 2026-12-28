"""核对采样决策、参数更新标识、测试统计和可选的同机精确复现。只需标准库。"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    # DictReader 按表头取值。保留原始字符串，最后可用 --exact 比较每个字段。
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metrics(row):
    # 反馈集和测试集各自都按四段均分。整体 MAE 取四段均值，最差段取当前模型的最大值。
    err = [float(row[f"e{k}"]) for k in range(4)]
    check(all(math.isfinite(x) and x >= 0 for x in err), str(row))
    check(math.isclose(mean(err), float(row["mae"])) and
          math.isclose(max(err), float(row["worst"])), str(row))
    return err


def quota(prob):
    # 独立复算 demo.allocate 的结果，避免训练和核验共用同一段分配代码。
    values = [p * 2048 for p in prob]
    counts = [int(v) for v in values]
    # counts - values 是小数部分的相反数。升序排列后，余数大的段先补 1 条，平局按段号。
    order = sorted(range(4), key=lambda k: counts[k] - values[k])
    for k in order[:2048 - sum(counts)]:
        counts[k] += 1
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", nargs="?", type=Path)
    ap.add_argument("--exact", action="store_true", help="与附带的 30 轮结果逐字段比较")
    args = ap.parse_args()
    # 默认按目录名选最后一个 run-*。使用自定义目录名时，可通过命令行明确指定。
    root = args.run or max((p for p in Path.cwd().glob("run-*") if p.is_dir()), default=None)
    check(root is not None, "请传入运行目录")
    print(root)
    rows, test = [read(root / name) for name in ("rounds.csv", "test.csv")]
    # 先核对网页回放的四条固定样本。每段一条，每条三帧，每帧 32 个三维点。
    cases = json.loads((root / "cases.json").read_text(encoding="utf-8"))
    check(len(cases) == 4, "missing samples")
    for k, c in enumerate(cases):
        check(len(c["points"]) == len(c["centers"]) == 3 and
              all(len(frame) == 32 and all(len(p) == 3 for p in frame) for frame in c["points"]), str(k))
        check(k*.2 <= c["speed"] < (k+1)*.2, str(k))
        # 用真实球心验证匀速运动的位移大小。带噪点云的观测质心会有偏差。
        for a, b in zip(c["centers"], c["centers"][1:]):
            check(math.isclose(math.dist(a, b), c["speed"]*.1, abs_tol=1e-12), str(k))

    # 以种子、策略、轮次定位每条记录。5 个种子 × 2 组，每个模型还有一条 R0 初始状态。
    seeds, groups = [11, 23, 37, 53, 71], ["uniform", "adaptive"]
    n = max(int(r["round"]) for r in rows)
    lookup = {(int(r["seed"]), r["group"], int(r["round"])): r for r in rows}
    check(n > 0 and len(lookup) == len(rows) == 10*(n+1), "missing or duplicate rows")
    decisions = 0
    for seed in seeds:
        for group in groups:
            # planned 保存根据上一轮误差推算的本轮应采数。R0 尚未训练，四段均为零。
            planned = [0]*4
            for i in range(n+1):
                row = lookup[seed, group, i]
                key = f"{seed} {group} R{i}"
                err = metrics(row)
                # 每轮 2048 条、每批 64 条，因此累计更新次数应为 32 × 轮次。
                check(int(row["updates"]) == 32*i and bool(row["model_id"]), key)
                actual = [int(row[f"n{k}"]) for k in range(4)]
                check(actual == planned, key + " quota")
                # 两组共享初始化和 R1 数据。自适应采样最早只能从 R2 开始影响参数。
                if i <= 1:
                    check(row["model_id"] == lookup[seed, "uniform", i]["model_id"], key)
                if i:
                    prev = lookup[seed, group, i-1]
                    check(prev["model_id"] != row["model_id"] and
                          0 <= float(row["train_mse"]) < math.inf, key + " update")
                    if group == "adaptive" and i > 1:
                        # 只数已执行的反馈决策。30 轮时，每个种子有 R2 到 R30 共 29 次。
                        decisions += 1
                        if seed == 11 and i == 2:
                            # 打印一个真实例子，逐段对照上轮误差、目标比例、本轮实采数与新误差。
                            print("seed 11 R1 -> R2:", prev["model_id"], "->", row["model_id"])
                            for j in range(4):
                                print("bin", j, "MAE", prev[f"e{j}"], "-> p", prev[f"p{j}"],
                                      "-> n", actual[j], "-> MAE", err[j])
                if i == n:
                    # 末轮只有评估结果，不应记录不会执行的下一轮计划。
                    check(all(row[f"p{k}"] == "" for k in range(4)), key + " stop")
                    break
                # 用本轮 e 重新推算 p，先核对日志里的计划，再在下一次循环核对实际配额。
                p = [.25]*4
                if i and group == "adaptive" and sum(err) > 0:
                    p = [.35/4 + .65*e/sum(err) for e in err]
                check(all(math.isclose(float(row[f"p{k}"]), p[k]) for k in range(4)), key + " p")
                planned = quota(p)

    # 第 6 轮与末轮分别测试。只跑 6 轮时二者重合，少于 6 轮时只检查末轮。
    checks = sorted({n, 6} if n >= 6 else {n})
    check(len(test) == len(checks)*10, "test rows")
    for r in test:
        metrics(r)
    for i in checks:
        a = {(int(r["seed"]), r["group"]): r for r in test if int(r["round"]) == i}
        for k in ("mae", "worst"):
            # u、v 按相同种子顺序配对。wins 统计自适应误差更小的对数，delta 比较两组均值。
            u, v = [[float(a[s, g][k]) for s in seeds] for g in groups]
            wins = sum(y < x for x, y in zip(u, v))
            print(f"R{i} {k} uniform {mean(u):.7f} adaptive {mean(v):.7f} "
                  f"delta {mean(v)/mean(u)-1:+.2%} wins {wins}/5")
    print("PASS:", len(rows), "states,", len(test), "tests,", decisions, "adaptive allocations")
    if args.exact:
        # 普通核验检查记录是否自洽。精确核验再比较两张表和样本内容，禁止拿样例与自身比较。
        ref = Path(__file__).resolve().parent / "example"
        check(root.resolve() != ref.resolve(), "请选择新训练目录")
        check(rows == read(ref / "rounds.csv") and test == read(ref / "test.csv") and
              cases == json.loads((ref / "cases.json").read_text(encoding="utf-8")), "results differ")
        print("PASS: all recorded values match example")


if __name__ == "__main__":
    main()
