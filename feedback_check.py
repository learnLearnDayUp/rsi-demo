"""仅诊断反馈是否影响训练。运行在内存中，不改正式 CSV，不评测测试集。"""
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import torch
import demo


# 同一种子、同一采样策略各跑两次。swap=True 时只改 R1 结束后传给采样规则的误差顺序。
def branch(seed, group, swap):
    cases, counts, ids = [], [], []
    feedback = demo.samples([256]*4, 1, cases=cases)
    # 先保存原函数。下方的临时替换仍需调用它们，以复用正式实验的数据和评估逻辑。
    evaluate, generate = demo.evaluate, demo.samples

    # 代替 CSV 写入器，只收集 R0、R1、R2 的模型参数摘要，不改动正式实验文件。
    class Recorder:
        def writerow(self, fields):
            ids.append(fields[3])  # 对应 rounds.csv 的 model_id

    def observe(*args):
        x, y, bins = generate(*args)
        # 从生成器实际返回的段号计数。这样能核实新比例是否真的改变了送入训练的数据。
        counts.append(tuple(map(int, np.bincount(bins, minlength=4))))
        return x, y, bins

    def signal(net, data):
        errors, bias = evaluate(net, data)
        # R0 只评估，没有生成训练批次。counts 长度为 1 时，R1 已训练完而 R2 还没开始。
        if swap and len(counts) == 1:
            # 对调最低两个速率段的 MAE，保留误差总和。样本、标签和模型权重都不在这里改动。
            errors = errors[[1, 0, 2, 3]]
        return errors, bias

    # 只在 with 内拦截两个函数，退出时自动恢复。两轮就能观察到第一次反馈的影响。
    with patch.object(demo, "evaluate", signal), patch.object(demo, "samples", observe):
        with redirect_stdout(StringIO()):
            demo.train(seed, group, feedback, Recorder(), 2, cases, {})
    return ids, counts


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in demo.SEEDS:
        for group in ("uniform", "adaptive"):
            # ids 和 changed 从 R0 开始，counts 和 alt 从 R1 开始，两类数组的下标相差 1。
            ids, counts = branch(seed, group, False)
            changed, alt = branch(seed, group, True)
            # 干预之前的初始权重、首轮配额和首轮训练后的参数都必须一致。
            if ids[:2] != changed[:2] or counts[0] != alt[0]:
                raise ValueError("initial state or first update differs")
            a, b, c, d = counts[1]
            # 在这五个种子上，adaptive 应交换 R2 的前两段配额，uniform 应保持原配额。
            expected = (b, a, c, d) if group == "adaptive" else counts[1]
            active = group == "adaptive"
            # 还要检查 R2 模型参数。若只改了统计表而训练没变，这里也会报错。
            if (alt[1] != expected or (counts[1] != alt[1]) != active
                    or (ids[2] != changed[2]) != active):
                raise ValueError((seed, group, counts, alt))
            print(seed, group, "R1", ids[1], "R2", counts[1], ids[2], "=>", alt[1], changed[2])
    # 通过说明反馈确实影响了训练。精度有无改善，需要另看独立测试集上的同轮对照。
    print("PASS: 5 paired seeds. Only adaptive allocations and models changed.")


if __name__ == "__main__":
    main()
