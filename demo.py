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

SEEDS = [11, 23, 37, 53, 71]  # 每个种子配对训练 uniform 和 adaptive，便于同起点比较。
BUDGET, BATCH = 2048, 64  # 每个模型每轮训练 2048 条，分成 32 批更新参数。
UNIFORM = np.full(4, 0.25)  # 四个速率段各占 25%，即每段 512 条。
DT = 0.1  # 相邻两帧的时间间隔（秒），三帧共跨越 0.2 秒。


def direction(rng, shape):
    a = rng.normal(size=shape)  # 三维高斯向量归一化后方向均匀，分母设下限以避免除零。
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def samples(n_per_bin, split, seed=0, epoch=0, cases=None):
    """split 取 0、1、2，分别表示训练、反馈、测试。每条样本独立生成三帧。"""
    chunks = []
    for k, n in enumerate(n_per_bin):  # k 是速率段编号，n 是该段要生成的样本数。
        # 六种随机量各用独立的随机流。同种子、同轮、同段的两组即使样本数不同，前缀也相同。
        rng = [np.random.default_rng([2026, split, seed, epoch, k, j]) for j in range(6)]
        v = rng[0].uniform(0.2*k, 0.2*(k+1), n)  # 监督标签是标量速率（m/s）。
        start = rng[1].uniform(-0.5, 0.5, (n, 1, 3))
        vel = v[:, None, None] * direction(rng[2], (n, 1, 3))  # 三帧内速度向量不变。
        center = start + vel * np.arange(3)[None, :, None] * DT  # 三个时刻的真实球心。
        shape = (n, 3, 32, 3)  # 样本数 × 帧数 × 每帧点数 × 坐标维数。
        cloud = center[:, :, None, :] + 0.04 * direction(rng[3], shape)  # 半径 4 cm。
        cloud += rng[4].normal(0, 0.003, shape)  # 各坐标叠加标准差为 3 mm 的观测噪声。
        # 网络只看观测值。每帧 32 个点取均值得到质心，两次质心位移除以 DT 后拼成 6 维输入。
        x = np.diff(cloud.mean(axis=2), axis=1).reshape(n, 6) / DT
        if cases is not None:  # 固定取各段生成的第一条反馈样本，绝不按预测结果挑选
            cases.append(dict(points=cloud[0].tolist(), centers=center[0].tolist(),
                              speed=float(v[0]), index=sum(n_per_bin[:k])))
        chunks.append((x, v, np.full(n, k), rng[5].random(n)))  # 最后一项用来打乱样本顺序。
    x, y, k, shuffle = map(np.concatenate, zip(*chunks))
    idx = shuffle.argsort()  # 训练批次混合不同速率段。特征、标签和段号共用同一个排列。
    assert np.array_equal(np.bincount(k, minlength=4), n_per_bin)
    if cases is not None:
        for c in cases:  # 回放时要追踪同一条样本，先把原始行号换成打乱后的行号。
            c["index"] = int(np.flatnonzero(idx == c["index"])[0])
    return torch.Tensor(x[idx]), torch.Tensor(y[idx]), k[idx]  # 特征、速率真值、段号。


def allocate(p):
    """按最大余数法分配，确保总数严格等于 BUDGET。"""
    target = BUDGET * p
    n = np.floor(target).astype(int)  # 先向下取整，再按小数部分从大到小补齐剩余名额。
    n[np.argsort(n - target, kind="stable")[:BUDGET - n.sum()]] += 1
    return n


@torch.no_grad()  # 只测量当前模型的误差，评估过程不参与反向传播。
def evaluate(net, data):
    x, y, k = data
    residual = (net(x).flatten() - y).double().numpy()  # 预测减真值，正值表示高估。
    errors = np.array([np.abs(residual[k == i]).mean() for i in range(4)])  # 四段 MAE。
    return errors, [residual[k == i].mean() for i in range(4)]  # 后一项保留正负号，衡量偏差。

# RSI 闭环跨越两轮。沿着“本轮误差 e → 下轮比例 p → 实采数 n → 训练 → 新误差”追踪反馈。
def train(seed, group, feedback, log, rounds, cases, frozen):
    torch.manual_seed(seed)  # 每组单独重置种子，同一种子的两个模型从相同权重开始。
    net = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 16),
                        nn.ReLU(), nn.Linear(16, 1), nn.Softplus())  # MLP 输出一个非负速率。
    opt = torch.optim.Adam(net.parameters(), lr=0.003)  # 跨轮保留网络权重和 Adam 状态。
    p = UNIFORM  # 两组首轮均分预算。后续各轮沿用上轮末尾算出的 p。
    for r in range(rounds + 1):  # R0 只测初值，从 R1 开始训练。
        losses = []
        n = allocate(p) if r else np.zeros(4, dtype=int)  # 读取上轮的 p，得到本轮四段实采数。
        if r:
            x, y, _ = samples(n, 0, seed, r)  # 按配额生成新样本，反馈集样本不参与反向传播。
            for xb, yb in zip(x.split(BATCH), y.split(BATCH)):
                opt.zero_grad()  # 清除上一批的梯度，保留已经学到的参数。
                loss = (net(xb).flatten() - yb).square().mean()  # 训练损失为批内均方误差。
                loss.backward()  # 根据训练损失求梯度。
                opt.step()  # Adam 更新网络参数，两组使用相同的更新方法。
                losses.append(loss.detach().item())
        e, _ = evaluate(net, feedback)  # 两组都测四段 MAE，只有自适应组据此调整采样。
        assert np.isfinite(e).all()
        # 本轮配额已经用完。下轮默认均分，只有 adaptive 从 R1 结束时开始按误差调整。
        p = UNIFORM  # uniform 始终均分。若四段误差全为零，adaptive 也沿用均分。
        if group == "adaptive" and r > 0 and e.sum() > 0:
            p = 0.35 * UNIFORM + 0.65 * e / e.sum()

        # RSI 的反馈作用在采样上。35% 的预算均分给四段，65% 按误差占比分配。
        # 因此，即使某段 MAE 下降，只要其他段降得更快，它下轮也可能分到更多样本。
        # 例如种子 11 的自适应组，R1 的 p0 约为 0.3391，回到循环开头后 R2 的 n0 为 694。
        # 规则本身固定。模型训练后重新测量误差，再用同一规则决定下一轮的训练数据。

        # model_id 只用于比较参数是否变化，不能用它恢复模型权重。
        state = torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy()
        tag = hashlib.sha256(state.tobytes()).hexdigest()[:16]
        # n 和 e 记录本轮情况，nxt 记录下一轮计划。末轮没有后续采样，R0 没有训练损失。
        nxt = p if r < rounds else [""] * 4
        mse = float(np.mean(losses)) if losses else ""
        # 记录四条固定反馈样本的预测，供网页逐轮回放。分段误差用的是整个反馈集。
        with torch.no_grad():
            pred = net(feedback[0]).flatten()[[c["index"] for c in cases]].tolist()
        log.writerow([seed, group, r, tag, *n, *e, e.mean(), e.max(), *nxt,
                      r * (BUDGET // BATCH), mse, *pred])
        # 深拷贝确保后面的训练不会改变已留存的模型。训练结束后再统一测试。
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

    # 直接嵌入本次训练的两张表和四条样本，双击页面时无需再读取本地文件。
    def read(name):
        with (out / name).open(encoding="utf8") as handle:
            return list(csv.DictReader(handle))
    data = dict(history=read("rounds.csv"), test=read("test.csv"),
                cases=json.loads((out / "cases.json").read_text(encoding="utf8")))
    # 转义小于号，避免数据中的文本被浏览器当成脚本结束标签。
    payload = json.dumps(data).replace("<", "\\u003c")
    page = template.read_text(encoding="utf8").replace("/*REPORT_DATA*/null", payload)
    (out / "index.html").write_text(page, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--view-only", action="store_true", help="从已有目录重新生成网页")
    args = parser.parse_args()
    # --view-only 只重建网页，保留目录中的原始训练记录。
    if args.view_only:
        if not args.output:
            parser.error("provide a run folder")
        make_view(args.output)
        return
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    # 每次完整训练使用新目录，避免覆盖之前的实验。
    out = args.output or Path("run-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    if out.exists():
        parser.error(f"{out} already exists. Choose a new folder.")
    out.mkdir(parents=True)
    # 单线程配合确定性算法，便于在同一环境中逐字段复现结果。
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases, frozen = [], {}
    # 反馈集只生成一次，每段 256 条。所有种子和两种采样策略共用这 1024 条样本。
    feedback = samples([256]*4, 1, cases=cases)
    (out / "cases.json").write_text(json.dumps(cases), encoding="utf8")
    with (out / "rounds.csv").open("w", newline="") as f:
        log = csv.writer(f)
        # 同一模型内，比较本轮的 p 和下轮的 n 可追踪反馈。列名末尾的数字是速率段编号。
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
            # 测试集四段等量，所以分段 MAE 的均值等于整体 MAE。最差段在每个模型内求最大值。
            log.writerow([r, seed, group, e.mean(), e.max(), *e, *bias])
    make_view(out)
    print("Results:", out.resolve())


if __name__ == "__main__":
    main()
