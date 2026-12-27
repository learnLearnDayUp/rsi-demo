"""三帧合成点云速率回归。运行 python demo.py，所有数据均在本地生成。"""
import argparse
import copy
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

SEEDS = [11, 23, 37, 53, 71]
BUDGET, BATCH = 2048, 64
UNIFORM = np.full(4, 0.25)
DT = 0.1  # 秒


def direction(rng, shape):
    a = rng.normal(size=shape)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def samples(n_per_bin, split, seed=0, epoch=0, cases=None):
    """split 取 0、1、2，分别表示训练、反馈、测试。每条样本独立生成三帧。"""
    chunks = []
    for k, n in enumerate(n_per_bin):
        # 每段用独立随机流，两组在同种子、同轮、同段共享前缀。
        rng = [np.random.default_rng([2026, split, seed, epoch, k, j]) for j in range(6)]
        v = rng[0].uniform(0.2*k, 0.2*(k+1), n)
        start = rng[1].uniform(-0.5, 0.5, (n, 1, 3))
        vel = v[:, None, None] * direction(rng[2], (n, 1, 3))
        center = start + vel * np.arange(3)[None, :, None] * DT
        shape = (n, 3, 32, 3)
        cloud = center[:, :, None, :] + 0.04 * direction(rng[3], shape)
        cloud += rng[4].normal(0, 0.003, shape)
        # 每帧取质心，沿时间维做差。只把两个三维速度估计送入网络。
        x = np.diff(cloud.mean(axis=2), axis=1).reshape(n, 6) / DT
        if cases is not None:  # 固定取各段生成的第一条反馈样本，绝不按预测结果挑选
            cases.append(dict(points=cloud[0].tolist(), centers=center[0].tolist(),
                              speed=float(v[0]), index=sum(n_per_bin[:k])))
        chunks.append((x, v, np.full(n, k), rng[5].random(n)))
    x, y, k, shuffle = map(np.concatenate, zip(*chunks))
    idx = shuffle.argsort()
    assert np.array_equal(np.bincount(k, minlength=4), n_per_bin)
    if cases is not None:
        for c in cases:
            c["index"] = int(np.flatnonzero(idx == c["index"])[0])
    return torch.Tensor(x[idx]), torch.Tensor(y[idx]), k[idx]


def allocate(p):
    """按最大余数法分配，确保总数严格等于 BUDGET。"""
    target = BUDGET * p
    n = np.floor(target).astype(int)
    n[np.argsort(n - target, kind="stable")[:BUDGET - n.sum()]] += 1
    return n


@torch.no_grad()
def evaluate(net, data):
    x, y, k = data
    residual = (net(x).flatten() - y).double().numpy()
    errors = np.array([np.abs(residual[k == i]).mean() for i in range(4)])
    return errors, [residual[k == i].mean() for i in range(4)]


def train(seed, group, feedback, log, rounds, cases, frozen):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 16),
                        nn.ReLU(), nn.Linear(16, 1), nn.Softplus())
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    p = UNIFORM
    for r in range(rounds + 1):
        losses = []
        n = allocate(p) if r else np.zeros(4, dtype=int)
        if r:
            x, y, _ = samples(n, 0, seed, r)
            for xb, yb in zip(x.split(BATCH), y.split(BATCH)):
                opt.zero_grad()
                loss = (net(xb).flatten() - yb).square().mean()
                loss.backward()
                opt.step()
                losses.append(loss.detach().item())
        e, _ = evaluate(net, feedback)
        assert np.isfinite(e).all()
        # R0 只记录初值。两组 R1 数据完全一致，R2 起自适应组使用反馈。
        p = UNIFORM
        if group == "adaptive" and r > 0 and e.sum() > 0:
            p = 0.35 * UNIFORM + 0.65 * e / e.sum()
        state = torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy()
        tag = hashlib.sha256(state.tobytes()).hexdigest()[:16]
        nxt = p if r < rounds else [""] * 4
        mse = float(np.mean(losses)) if losses else ""
        with torch.no_grad():
            pred = net(feedback[0]).flatten()[[c["index"] for c in cases]].tolist()
        log.writerow([seed, group, r, tag, *n, *e, e.mean(), e.max(), *nxt,
                      r * (BUDGET // BATCH), mse, *pred])
        if r in (6, rounds):
            frozen[r, seed, group] = copy.deepcopy(net)
        if r in (1, 6, rounds) or (r and r % 10 == 0):
            print(f"seed {seed} {group:<8}  R{r:02}/{rounds}  MSE={mse:.6f}"
                  f"  feedback MAE={e.mean():.6f}", flush=True)


def make_view(out):
    """将本次记录嵌入静态页面，离线打开，无需 Web 服务器。"""
    template = Path(__file__).with_name("viewer.html")
    if not template.exists():
        print("viewer.html missing; training records kept.")
        return
    def read(name):
        with (out / name).open(encoding="utf8") as handle:
            return list(csv.DictReader(handle))
    data = dict(history=read("rounds.csv"), test=read("test.csv"),
                cases=json.loads((out / "cases.json").read_text(encoding="utf8")))
    payload = json.dumps(data).replace("<", "\\u003c")
    page = template.read_text(encoding="utf8").replace("/*REPORT_DATA*/null", payload)
    (out / "index.html").write_text(page, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--view-only", action="store_true", help="从已有目录重新生成网页")
    args = parser.parse_args()
    if args.view_only:
        if not args.output:
            parser.error("provide a run folder")
        make_view(args.output)
        return
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    out = args.output or Path("run-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    if out.exists():
        parser.error(f"{out} already exists. Choose a new folder.")
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases, frozen = [], {}
    feedback = samples([256]*4, 1, cases=cases)
    (out / "cases.json").write_text(json.dumps(cases), encoding="utf8")
    with (out / "rounds.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(("seed group round model_id n0 n1 n2 n3 e0 e1 e2 e3 mae worst "
                      "p0 p1 p2 p3 updates train_mse pred0 pred1 pred2 pred3").split())
        for seed in SEEDS:
            for group in ["uniform", "adaptive"]:
                train(seed, group, feedback, log, args.rounds, cases, frozen)

    # 训练全部完成后才测试固定检查点，不能用测试集反馈、调参或挑选最佳轮。
    test = samples([512]*4, 2)
    with (out / "test.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow("round seed group mae worst e0 e1 e2 e3 bias0 bias1 bias2 bias3".split())
        for (r, seed, group), net in sorted(frozen.items()):
            e, bias = evaluate(net, test)
            log.writerow([r, seed, group, e.mean(), e.max(), *e, *bias])
    make_view(out)
    print("Results:", out.resolve())


if __name__ == "__main__":
    main()
