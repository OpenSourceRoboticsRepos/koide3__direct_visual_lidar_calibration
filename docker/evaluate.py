"""Independent numpy evaluation of a LiDAR-camera calibration (no upstream code is used).

evaluate.py setinit  DIR SRC [--seed N --max-t M --max-r DEG]  write the start pose into DIR/calib.json
evaluate.py compare  POSE_A POSE_B                              distance in m and deg
evaluate.py score    DIR POSE [--start POSE]                    NID and edge scores against perturbed poses
evaluate.py overlay  DIR POSE BAG_INDEX OUT.png                 points drawn on the image
A POSE is "ref", "refinit" (values of docs/example.md) or a calib.json, optionally with :key.
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

DOCS = {
    "ref": [0.023215513184544914, -0.049304803782681345, -0.0010268378243773314, 0.002756788930227678,
            0.7121675520572427, 0.0038417302647440915, 0.7019936032615696],
    "refinit": [0.01329274206061581, -0.055999414521382934, 0.0033183505131586903, 0.002471267432195032,
                0.7121558216581672, 0.0030750358632291534, 0.7020103437059168],
}
BINS = 16


def pose(spec):
    if spec in DOCS:
        v = DOCS[spec]
    else:
        path, _, key = spec.partition(":")
        with open(path) as f:
            v = json.load(f)["results"][key or "T_lidar_camera"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(v[3:]).as_matrix()
    T[:3, 3] = v[:3]
    return T


def to_values(T):
    return T[:3, 3].tolist() + Rotation.from_matrix(T[:3, :3]).as_quat().tolist()


def distance(A, B):
    rot = Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude()
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3])), float(np.degrees(rot))


def unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def perturb(T, t, deg, rng):
    P = T.copy()
    P[:3, 3] += t * unit(rng)
    P[:3, :3] = T[:3, :3] @ Rotation.from_rotvec(np.radians(deg) * unit(rng)).as_matrix()
    return P


def load_ply(path):
    types = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}
    with open(path, "rb") as f:
        fields, n = [], 0
        for raw in iter(f.readline, b""):
            w = raw.decode().split()
            if w[:2] == ["element", "vertex"]:
                n = int(w[2])
            elif w[0] == "property":
                fields.append((w[2], types[w[1]]))
            elif w[0] == "end_header":
                break
        d = np.fromfile(f, dtype=np.dtype(fields), count=n)
    name = "intensity" if "intensity" in d.dtype.names else d.dtype.names[-1]
    return np.stack([d["x"], d["y"], d["z"]], 1).astype(float), d[name].astype(float)


class Data:
    def __init__(self, path):
        with open(os.path.join(path, "calib.json")) as f:
            c = json.load(f)
        self.k, self.dist = c["camera"]["intrinsics"], c["camera"]["distortion_coeffs"]
        self.names = c["meta"]["bag_names"]
        self.bags = []
        for n in self.names:
            base = os.path.join(path, n)
            img = cv2.imread(base + ".png", 0)
            pts, inten = load_ply(base + ".ply")
            idx = cv2.imread(base + "_lidar_indices.png", -1)
            idx = np.frombuffer(idx.tobytes(), "<i4").reshape(idx.shape[:2])
            self.bags.append((img, pts, inten, self.gradient(img), pts[self.depth_edges(pts, idx)]))

    @staticmethod
    def gradient(img):
        g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5)
        m = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        return cv2.GaussianBlur(np.minimum(m, np.percentile(m, 95)), (0, 0), 3)

    @staticmethod
    def depth_edges(pts, idx):
        """Points clearly nearer than something within 2 pixels of the LiDAR image."""
        r = np.where(idx >= 0, np.linalg.norm(pts[np.maximum(idx, 0)], axis=2), 0).astype(np.float32)
        far = cv2.dilate(r, np.ones((5, 5), np.uint8))
        return idx[(idx >= 0) & (far > 1.1 * r + 0.3)]

    def project(self, pts, T_lidar_camera):
        p = (pts - T_lidar_camera[:3, 3]) @ T_lidar_camera[:3, :3]
        z = np.where(p[:, 2] > 0.1, p[:, 2], np.inf)
        x, y = p[:, 0] / z, p[:, 1] / z
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        ok = np.isfinite(z) & (r2 < 1.5)
        a = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        u = self.k[0] * (x * a + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + self.k[2]
        v = self.k[1] * (y * a + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + self.k[3]
        return u, v, np.linalg.norm(p, axis=1), ok

    def visible(self, bag, T):
        img, pts = bag[0], bag[1]
        h, w = img.shape
        u, v, d, ok = self.project(pts, T)
        ok &= (u >= 0) & (v >= 0) & (u < w) & (v < h)
        i = np.flatnonzero(ok)
        pix = v[i].astype(int) * w + u[i].astype(int)
        near = np.full(h * w, np.inf)
        np.minimum.at(near, pix, d[i])
        keep = d[i] <= near[pix] + 0.1
        return i[keep], u[i[keep]], v[i[keep]], d[i[keep]]

    def nid(self, T):
        total = 0.0
        for bag in self.bags:
            i, u, v, _ = self.visible(bag, T)
            a = np.minimum((bag[2][i] * BINS).astype(int).clip(0), BINS - 1)
            b = bag[0][v.astype(int), u.astype(int)].astype(int) * BINS // 256
            h = np.histogram2d(a, b, bins=BINS, range=[[0, BINS]] * 2)[0]
            h /= h.sum()
            ent = [-(q[q > 0] * np.log(q[q > 0])).sum() for q in (h.sum(1), h.sum(0), h)]
            total += (2 * ent[2] - ent[0] - ent[1]) / ent[2]
        return total

    def edge(self, T):
        s = []
        for _, _, _, grad, epts in self.bags:
            u, v, _, ok = self.project(epts, T)
            ok &= (u >= 0) & (v >= 0) & (u < grad.shape[1]) & (v < grad.shape[0])
            s.append(grad[v[ok].astype(int), u[ok].astype(int)].mean() / grad.mean())
        return float(np.mean(s))


def score(a):
    data, T = Data(a.dir), pose(a.pose)
    out = {"nid": data.nid(T), "edge": data.edge(T), "edge_points": [len(b[4]) for b in data.bags]}
    if a.start:
        S = pose(a.start)
        out.update(nid_start=data.nid(S), edge_start=data.edge(S))
    r1, r2 = np.random.default_rng(100), np.random.default_rng(200)
    out["nid_perturbed_0.05m_0.5deg"] = [data.nid(perturb(T, 0.05, 0.5, r1)) for _ in range(30)]
    out["edge_perturbed_0.10m_1.0deg"] = [data.edge(perturb(T, 0.10, 1.0, r2)) for _ in range(30)]
    out["nid_lower_than"] = int(sum(x > out["nid"] for x in out["nid_perturbed_0.05m_0.5deg"]))
    out["edge_higher_than"] = int(sum(x < out["edge"] for x in out["edge_perturbed_0.10m_1.0deg"]))
    print(json.dumps(out, indent=1))


def overlay(a):
    data = Data(a.dir)
    bag = data.bags[a.bag]
    _, u, v, d = data.visible(bag, pose(a.pose))
    c = cv2.applyColorMap((255 * np.clip(d / np.percentile(d, 95), 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO)[:, 0]
    img = cv2.cvtColor(bag[0], cv2.COLOR_GRAY2BGR)
    big = img.copy()
    for dy in (0, 1):
        for dx in (0, 1):
            big[np.minimum(v.astype(int) + dy, img.shape[0] - 1), np.minimum(u.astype(int) + dx, img.shape[1] - 1)] = c
    cv2.imwrite(a.out, cv2.resize(np.hstack([img, big]), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA))


def setinit(a):
    T = pose(a.src)
    if a.seed is not None:
        rng = np.random.default_rng(a.seed)
        T = perturb(T, rng.uniform(0, a.max_t), rng.uniform(0, a.max_r), rng)
    path = os.path.join(a.dir, "calib.json")
    with open(path) as f:
        c = json.load(f)
    c["results"] = {"init_T_lidar_camera": to_values(T)}
    with open(path, "w") as f:
        json.dump(c, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("setinit")
    q.add_argument("dir")
    q.add_argument("src")
    q.add_argument("--seed", type=int)
    q.add_argument("--max-t", type=float, default=0.5)
    q.add_argument("--max-r", type=float, default=1.0)
    q = s.add_parser("compare")
    q.add_argument("a")
    q.add_argument("b")
    q = s.add_parser("score")
    q.add_argument("dir")
    q.add_argument("pose")
    q.add_argument("--start")
    q = s.add_parser("overlay")
    q.add_argument("dir")
    q.add_argument("pose")
    q.add_argument("bag", type=int)
    q.add_argument("out")
    a = p.parse_args()
    if a.cmd == "compare":
        print("%.4f %.4f" % distance(pose(a.a), pose(a.b)))
    else:
        {"setinit": setinit, "score": score, "overlay": overlay}[a.cmd](a)


if __name__ == "__main__":
    main()
