"""仅诊断反馈是否影响训练。运行在内存中，不改正式 CSV，不评测测试集。"""
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import torch
import demo


def branch(seed, group, swap):
    cases, counts, ids = [], [], []
    feedback = demo.samples([256]*4, 1, cases=cases)
    evaluate, generate = demo.evaluate, demo.samples

    class Recorder:
        def writerow(self, fields):
            ids.append(fields[3])  # 对应 rounds.csv 的 model_id

    def observe(*args):
        x, y, bins = generate(*args)
        counts.append(tuple(map(int, np.bincount(bins, minlength=4))))
        return x, y, bins

    def signal(net, data):
        errors, bias = evaluate(net, data)
        if swap and len(counts) == 1:  # 只在第一轮训练后交换反馈
            errors = errors[[1, 0, 2, 3]]
        return errors, bias

    with patch.object(demo, "evaluate", signal), patch.object(demo, "samples", observe):
        with redirect_stdout(StringIO()):
            demo.train(seed, group, feedback, Recorder(), 2, cases, {})
    return ids, counts


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in demo.SEEDS:
        for group in ("uniform", "adaptive"):
            ids, counts = branch(seed, group, False)
            changed, alt = branch(seed, group, True)
            if ids[:2] != changed[:2] or counts[0] != alt[0]:
                raise ValueError("initial state or first update differs")
            a, b, c, d = counts[1]
            expected = (b, a, c, d) if group == "adaptive" else counts[1]
            active = group == "adaptive"
            if (alt[1] != expected or (counts[1] != alt[1]) != active
                    or (ids[2] != changed[2]) != active):
                raise ValueError((seed, group, counts, alt))
            print(seed, group, "R1", ids[1], "R2", counts[1], ids[2], "=>", alt[1], changed[2])
    print("PASS: 5 paired seeds. Only adaptive allocations and models changed.")


if __name__ == "__main__":
    main()
