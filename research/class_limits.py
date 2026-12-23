"""Exploratory class-level comparison. No test images enter the selection rule."""
from collections import defaultdict
from pathlib import Path
import sys
from diagnostics import read, write

CLASSES = ('book', 'cell phone', 'cup')


def losses(rows, q):
    return {c: float(rows['q95'][c]) - float(rows[q][c]) for c in CLASSES}


def select(train, tolerance, rule):
    base = train['none']

    def bound(q):
        if rule == 'mean':
            return float(base['q95']['all']) - float(base[q]['all'])
        if rule == 'classes':
            return max(losses(base, q).values())
        if rule == 'classes_all_subsets':
            return max(max(losses(rows, q).values()) for rows in train.values())
        raise ValueError(rule)

    valid = [q for q in base if bound(q) <= tolerance + 1e-10]
    q = min(valid, key=lambda v: (int(base[v]['total_bytes']), -float(base[v]['all']), -int(v[1:])))
    return q, bound(q)


def main(report):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in read(report / 'class_resampling.csv'):
        groups[row['model'], row['split']][row['omitted']][row['variant']] = row
    refs = {(r['model'], int(r['tolerance_pp'])): r['variant']
            for r in read(report / 'choices.csv') if r['split'] == 'selection'}
    result = []
    for model in ('yolo11n', 'yolo26n'):
        train = groups[model, 'selection']
        assert len(train) == 16 and all(len(rows) == 6 for rows in train.values())
        for tolerance in (5, 2):
            for rule in ('mean', 'classes', 'classes_all_subsets'):
                q, limit = select(train, tolerance, rule)
                if rule == 'mean':
                    assert refs[model, tolerance] == q
                test = groups[model, 'check']['none']
                delta = losses(test, q)
                avg = float(test['q95']['all']) - float(test[q]['all'])
                assert abs(avg - sum(delta.values()) / 3) < 1e-8
                result.append(dict(model=model, tolerance_pp=tolerance, rule=rule,
                                   variant=q, selection_bound_pp=limit,
                                   check_bytes=test[q]['total_bytes'], check_mean_pp=avg,
                                   **{c + '_drop_pp': d for c, d in delta.items()},
                                   worst_class=max(delta, key=delta.get),
                                   all_pass=max(delta.values()) <= tolerance + 1e-10))
    write(report / 'class_limits.csv', result)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
