"""STAND-IN for scripts/find_matches_superglue.py: OpenCV SIFT matches between the camera image and the
LiDAR intensity image, saved in the file format that initial_guess_auto reads. Not the paper's matcher.

sift_matches.py DIR [livox|ouster]: with a second argument, matches are searched only near where the nominal mounting
(camera axes parallel to the LiDAR axes, zero offset, a hand-written prior of this replication) predicts them."""
import json
import os
import sys

import cv2
import numpy as np

from evaluate import Data

# columns: camera x, y, z axes in the LiDAR frame
NOMINAL = {"livox": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),
           "ouster": np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)}
GATE = 200  # pixels in the camera image


def prepare(img, fill):
    if fill:
        blur = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.2)
        weight = cv2.GaussianBlur((img > 0).astype(np.float32), (0, 0), 1.2)
        img = (blur / np.maximum(weight, 0.05)).clip(0, 255).astype(np.uint8)
    return cv2.createCLAHE(3.0, (8, 8)).apply(img)


def main():
    path = sys.argv[1]
    data = Data(path) if len(sys.argv) > 2 else None
    with open(os.path.join(path, "calib.json")) as f:
        names = json.load(f)["meta"]["bag_names"]
    for b, n in enumerate(names):
        cam = cv2.imread(f"{path}/{n}.png", 0)
        lid = cv2.imread(f"{path}/{n}_lidar_intensities.png", 0)
        scale = 0.5
        small = cv2.resize(cam, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        sift = cv2.SIFT_create(8000, contrastThreshold=0.02)
        k0, d0 = sift.detectAndCompute(prepare(small, False), None)
        k1, d1 = sift.detectAndCompute(prepare(lid, True), None)
        d0, d1 = (np.sqrt(d / d.sum(1, keepdims=True)) for d in (d0, d1))
        dist = 2 - 2 * d0 @ d1.T
        if data:
            T = np.eye(4)
            T[:3, :3] = NOMINAL[sys.argv[2]]
            idx = cv2.imread(f"{path}/{n}_lidar_indices.png", -1)
            idx = np.frombuffer(idx.tobytes(), "<i4").reshape(idx.shape[:2])
            i1 = np.array([idx[int(k.pt[1]), int(k.pt[0])] for k in k1])
            u, v, _, ok = data.project(data.bags[b][1][np.maximum(i1, 0)], T)
            p0 = np.array([k.pt for k in k0]) / scale
            far = np.hypot(p0[:, :1] - u, p0[:, 1:] - v) > GATE
            dist[far | ~(ok & (i1 >= 0))] = 4
        two = np.partition(dist, 1, axis=1)[:, :2]
        best, back = dist.argmin(1), dist.argmin(0)
        good = (two[:, 0] < 0.9 * two[:, 1]) & (two[:, 0] < 2) & (back[best] == np.arange(len(k0)))
        matches = np.where(good, best, -1).tolist()
        conf = np.where(good, 1 - two[:, 0] / np.maximum(two[:, 1], 1e-9), 0).tolist()
        out = {"kpts0": [int(c / scale) for k in k0 for c in k.pt], "kpts1": [int(c) for k in k1 for c in k.pt],
               "matches": matches, "confidence": conf}
        with open(f"{path}/{n}_matches.json", "w") as f:
            json.dump(out, f)
        print(n, "keypoints", len(k0), len(k1), "matches", sum(m >= 0 for m in matches))


if __name__ == "__main__":
    main()
