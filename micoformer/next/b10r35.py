"""B10R35. 仅在打包时使用 NumPy 排批，训练时按绝对轮读取。"""
from collections import defaultdict

import numpy as np


def partition(rows, keys):
    if len(rows):
        ordered = rows[np.argsort(keys[rows], kind="stable")]
        for group in np.split(ordered, np.flatnonzero(np.diff(keys[ordered])) + 1):
            yield int(keys[group[0]]), group


def study_cost(study):
    ordered = np.sort(study, axis=1)
    cuts = np.flatnonzero(np.column_stack([np.ones(len(ordered), bool),
                                          ordered[:, :-1] != ordered[:, 1:]]))
    counts = np.diff(np.r_[cuts, ordered.size])
    return int((counts * (counts - 1) // 2).sum())


class Planner:
    """每个实例顺序生成各轮。数组内部为训练子集下标，导出时转为 H5AD 行号。"""

    def __init__(self, cohort):
        self.rows = cohort["t"]
        self.n = len(self.rows)
        self.g = cohort["gold"]
        self.study = cohort["study"]
        self.length = cohort["length"]
        self.human = cohort["human"]
        self.depth = cohort["depth"]
        self.p2 = cohort["p2"]
        self.p3 = cohort["p3"]
        self.parent = np.where(self.human, self.p3 + 10000, self.p2)
        self.grand = np.where(self.human, self.p2 + 10000, cohort["p1"])
        self.prefix = np.where(self.depth == 3, self.p3 + 10000, self.p2)
        self.band = np.floor(np.log(self.length.astype(float)) / np.log(1.25)).astype("i2")
        self.cell = self.g * 100 + self.band
        self.counts = np.bincount(self.g[self.g >= 0])
        self.hist = np.zeros((4, self.n), "i2")
        self.epoch = 0

    def bad_study(self, rows):
        ordered = np.sort(self.study[rows], axis=-1)
        return (ordered[..., 96:] == ordered[..., :-96]).any(-1)

    def _reference_draws(self, eligible, rng):
        """复现组批实验在匹配 P 之前的抽签及成功批数，只用于对齐随机流。"""
        pools = defaultdict(dict)
        for _, rows in partition(eligible, self.cell):
            key = int(self.grand[rows[0]]), int(self.band[rows[0]])
            pools[key][int(self.g[rows[0]])] = list(rows[:len(rows) // 96 * 96].reshape(-1, 96))

        def order(stock, size):
            ids = [i for i, items in stock.items() if len(items) >= size]
            rng.shuffle(ids)
            return sorted(ids, key=lambda i: -len(stock[i]))

        def same_parent(stock, i, j):
            return self.parent[stock[i][0][0]] == self.parent[stock[j][0][0]]

        bundles = singles = 0
        for key in sorted(pools):
            stock = pools[key]
            while True:
                first, last = order(stock, 3), order(stock, 2)
                triple = next(((i, j, k) for pos, i in enumerate(first) for j in first[pos+1:]
                               if same_parent(stock, i, j) for k in last
                               if not same_parent(stock, i, k)), None)
                if triple is None:
                    break
                i, j, k = triple
                x, y, w = [np.concatenate([stock[z].pop() for _ in range(count)])
                           for z, count in ((i, 3), (j, 3), (k, 2))]
                check = [np.r_[x[:96], y[:96]], np.r_[x[96:192], y[96:192]],
                         np.r_[x[192:], w[:96]], np.r_[y[192:], w[96:]],
                         np.r_[x[:96], y[192:240], w[:48]], np.r_[x[96:192], y[240:], w[48:96]],
                         np.r_[y[:96], x[192:240], w[96:144]], np.r_[y[96:192], x[240:], w[144:]]]
                if not self.bad_study(np.stack(check)).any():
                    bundles += 1
        for key in sorted(pools):
            stock = pools[key]
            for near in (True, False):
                while True:
                    available = order(stock, 1)
                    pair = next(((i, j) for pos, i in enumerate(available) for j in available[pos+1:]
                                 if same_parent(stock, i, j) == near), None)
                    if pair is None:
                        break
                    if not self.bad_study(np.concatenate([stock[i].pop() for i in pair])):
                        singles += 1
        return bundles, singles

    def _spread(self, groups, rng):
        """在相同前缀和长度带内交错研究，保留研究内配对更少的排法。"""
        key = self.prefix[groups[:, 0]] * 100 + self.band[groups[:, 0]]
        for code in np.unique(key):
            idx = np.flatnonzero(key == code)
            if len(idx) < 2:
                continue
            original = groups[idx]
            best = study_cost(self.study[original])

            def disperse(matrix):
                flat = matrix.ravel()
                _, inverse = np.unique(self.study[flat], return_inverse=True)
                order = np.argsort(rng.permutation(inverse.max() + 1)[inverse], kind="stable")
                return flat[order].reshape(-1, len(idx)).T

            left, right = disperse(original[:, :48]), disperse(original[:, 48:])
            for shift in range(len(idx)):
                alt = np.column_stack([left, np.roll(right, shift, axis=0)])
                score = study_cost(self.study[alt])
                if score < best and not self.bad_study(alt).any():
                    groups[idx] = alt
                    best = score

    def _fixed(self, e):
        rng = np.random.default_rng([42, e, 192])
        perm = np.random.default_rng([42, e, 0]).permutation(self.n).astype("i4")
        pure, eligible, reserve = [], [], []
        for _, rows in partition(perm[self.g[perm] >= 0], self.g):
            n = len(rows)
            chosen = rows[:n // 480 * 192]
            pure.extend(chosen[np.argsort(self.length[chosen], kind="stable")].reshape(-1, 192))
            cut = n - n // 4
            eligible.append(rows[cut:])
            reserve.append(rows[cut - n // 12:cut])
        bundles, singles = self._reference_draws(np.concatenate(eligible), rng)
        known = np.concatenate(reserve)
        rng.shuffle(known)
        target = np.where(self.human[known] & (rng.random(len(known)) < .72),
                          self.p3[known] + 10000, self.p2[known])
        keys = np.full(self.n, -1, "i4")
        keys[known] = target * 100 + self.band[known]
        weak = perm[(self.g[perm] < 0) & (self.depth[perm] >= 2)]
        weak = np.concatenate([r[:len(r)//10] for _, r in partition(weak, self.prefix)])
        keys[weak] = self.prefix[weak] * 100 + self.band[weak]
        available = dict(partition(known, keys))
        partial = []
        for code, r in partition(weak, keys):
            other = available.get(code, ())
            for j in range(min(len(r) // 48, len(other) // 144)):
                group = np.r_[r[j*48:j*48+48], other[j*144:j*144+144]]
                if not self.bad_study(group):
                    partial.append(group)

        # 保留参考实验中 F/P 的相对顺序和 P 的研究分散随机流。
        count = len(pure) + 4 * bundles + singles + len(partial)
        order = self._order(count, [42, e, 192, 1])
        order = order[(order < len(pure)) | ((order >= count - len(partial)) & (order < count))]
        order[order >= len(pure)] -= 4 * bundles + singles
        groups = np.stack(pure + partial)[order]
        is_partial = order >= len(pure)
        rng = np.random.default_rng([42, e, 64])
        for _ in range(bundles // 2):
            for size in (288, 288, 192):
                rng.permutation(size)
        p = groups[is_partial]
        self._spread(p, rng)
        groups[is_partial] = p
        return groups, np.where(is_partial, "partial", "leaf")

    def _order(self, count, seed):
        rng = np.random.default_rng(seed)
        rng.permutation(self.n - count * 192)
        return rng.permutation(self.n // 192)

    def _direct(self, e, fixed):
        mask = self.g >= 0
        mask[fixed] = False
        rng = np.random.default_rng([42, e, 311])
        rows = rng.permutation(np.flatnonzero(mask)).astype("i4")
        cells = defaultdict(dict)
        for _, r in partition(rows, self.cell):
            cells[self.grand[r[0]], self.band[r[0]]][self.g[r[0]]] = r

        # 两个同父叶与一个同祖异父叶。先模拟库存，再打散选取整批。
        triples = []
        for key, stock in cells.items():
            left = {i: len(v) for i, v in stock.items()}
            parents = {i: self.parent[v[0]] for i, v in stock.items()}
            while True:
                ids = sorted((i for i in stock if left[i] >= 64), key=lambda i: -left[i])
                triple = next(((i, j, k) for pos, i in enumerate(ids) for j in ids[pos+1:]
                               if parents[i] == parents[j] for k in ids
                               if parents[k] != parents[i]), None)
                if triple is None:
                    break
                triples.append((key, triple))
                for i in triple:
                    left[i] -= 64
        rng.shuffle(triples)
        batches = []
        for key, triple in triples:
            stock = cells[key]
            group = np.concatenate([stock[i][:64] for i in triple])
            if self.bad_study(group):
                continue
            batches.append(group)
            for i in triple:
                stock[i] = stock[i][64:]
            if len(batches) == 819:
                break
        if len(batches) != 819:
            raise ValueError("insufficient B groups")

        pairs = {True: [], False: []}
        for stock in cells.values():
            while True:
                ids = sorted((i for i in stock if len(stock[i]) >= 96), key=lambda i: -len(stock[i]))
                if len(ids) < 2:
                    break
                i, j = ids[:2]
                row = np.r_[stock[i][:96], stock[j][:96]]
                stock[i], stock[j] = stock[i][96:], stock[j][96:]
                if not self.bad_study(row):
                    pairs[self.parent[row[0]] == self.parent[row[-1]]].append(row)
        for pool in pairs.values():
            rng.shuffle(pool)
        near = min(len(pairs[True]), max(round(574 * 4/9), 574 - len(pairs[False])))
        wide = 574 - near
        if len(pairs[False]) < wide:
            raise ValueError("insufficient A groups")
        return (np.stack(batches + pairs[True][:near] + pairs[False][:wide]),
                np.array(["balanced"] * 819 + ["near"] * near + ["wide"] * wide))

    def _roles(self, groups, kinds):
        role = np.zeros(self.n, "i1")
        role[groups[kinds != "balanced"]] = 1
        triples = groups[kinds == "balanced"]
        role[triples[:, :128]] = 2
        role[triples[:, 128:]] = 3
        return role

    def _rotate(self, e, fixed, groups, kinds):
        """同叶、同长度带内优先替换参与次数最少者，保留 F/P。"""
        if e:
            role = self._roles(groups, kinds)
            mask = self.g >= 0
            mask[fixed] = False
            rng = np.random.default_rng([42, e, 312])
            rows = rng.permutation(np.flatnonzero(mask)).astype("i4")
            swap = np.arange(self.n, dtype="i4")
            for _, pool in partition(rows, self.cell):
                if not np.any(role[pool]):
                    continue
                left = pool
                for j in (3, 2, 1):
                    dst = pool[role[pool] == j]
                    if not len(dst):
                        continue
                    visits = self.hist[2, left] + self.hist[3, left]
                    score = (visits * 16 + self.hist[j, left] if j > 1
                             else self.hist[1, left] * 16 + visits)
                    order = np.argsort(score, kind="stable")
                    swap[dst] = left[order[:len(dst)]]
                    left = left[order[len(dst):]]
            while True:
                bad = self.bad_study(swap[groups])
                if not bad.any():
                    break
                cells = np.unique(self.cell[groups[bad]])
                undo = rows[np.isin(self.cell[rows], cells)]
                if not np.any(swap[undo] != undo):
                    raise ValueError("cannot resolve Study concentration")
                swap[undo] = undo
            groups = swap[groups]
        self.hist[self._roles(groups, kinds), np.arange(self.n)] += 1
        return groups

    def build(self, e):
        if e != self.epoch:
            raise ValueError("B10R35 requires sequential history")
        fixed, fk = self._fixed(e)
        groups, kinds = self._direct(e, fixed)
        groups = self._rotate(e, fixed, groups, kinds)
        x = np.vstack([fixed, groups])
        k = np.concatenate([fk, kinds])
        # 参考 B10 顺序。轮换后重新打散结构批，再按叶删减 F 到 35%。
        order = self._order(len(x), [42, e, 310])
        rank = order[order < len(x)]
        if e:
            rank = rank[rank]
        x, k = x[rank], k[rank]
        leaves = np.flatnonzero(k == "leaf")
        # permutation 的输入数目与批间空隙无关。
        ranked = np.random.default_rng([42, e, 315]).permutation(leaves)
        keep = k != "leaf"
        for code, idx in partition(ranked, self.g[x[:, 0]]):
            keep[idx[:self.counts[code] * 35 // 19200]] = True
        x, k = x[keep], k[keep]
        rng = np.random.default_rng([42, e, 310])
        unused = np.ones(self.n, bool)
        unused[x] = False
        rest = rng.permutation(np.flatnonzero(unused)).astype("i4")
        rest = rest[np.argsort(self.length[rest], kind="stable")]
        m, tail = divmod(len(rest), 192)
        order = rng.permutation(len(x) + m)
        groups = np.vstack([x, rest[:m*192].reshape(m, 192)])[order]
        kinds = np.concatenate([k, np.repeat("mix", m)])[order]
        if tail:
            groups = np.vstack([groups, np.pad(rest[-tail:], (0, 192-tail), constant_values=-1)])
            kinds = np.append(kinds, "mix")
        self._validate(groups, kinds)
        self.epoch += 1
        return np.where(groups < 0, -1, self.rows[groups]).astype("<i4"), kinds

    def _validate(self, rows, kinds):
        valid = rows.ravel()[:self.n]
        if (rows.shape != (8195, 192) or (valid < 0).any() or
                not (rows.ravel()[self.n:] == -1).all() or
                not (np.bincount(valid, minlength=self.n) == 1).all()):
            raise ValueError("incomplete or overlapping epoch")
        for name in ("leaf", "near", "wide", "balanced", "partial"):
            x = rows[kinds == name]
            g = self.g[x]
            if name == "leaf":
                if len(x) != 1681 or (g < 0).any() or not (g == g[:, :1]).all():
                    raise ValueError("invalid F")
                continue
            if self.bad_study(x).any() or not (self.band[x] == self.band[x[:, :1]]).all():
                raise ValueError("Study or length constraint")
            if name == "partial":
                depth = self.depth[x[:, :48]]
                prefix = np.where(depth[:, :1] == 3, self.p3[x] + 10000, self.p2[x])
                if ((g[:, :48] >= 0).any() or (g[:, 48:] < 0).any() or (depth < 2).any()
                        or (depth != depth[:, :1]).any() or (prefix != prefix[:, :1]).any()):
                    raise ValueError("invalid P")
                continue
            width = 64 if name == "balanced" else 96
            blocks = g.reshape(-1, width)
            parent = self.parent[x]
            if ((g < 0).any() or (blocks != blocks[:, :1]).any() or (g[:, 0] == g[:, width]).any()
                    or (self.grand[x] != self.grand[x[:, :1]]).any()
                    or ((parent[:, 0] == parent[:, width]) != (name != "wide")).any()
                    or (width == 64 and (parent[:, 0] == parent[:, 128]).any())):
                raise ValueError("invalid A/B")
