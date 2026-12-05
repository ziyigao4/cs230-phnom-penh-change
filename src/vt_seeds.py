"""Multi-seed Vientiane transfer test.
1) train the ladder on Phnom Penh weak labels for --seeds (default 1,2), saving weights of every seed;
2) for every seed (incl. seed 0 from the export artifacts) score the human-labelled Vientiane patches with predict.py.
Channels: raw (PP zips + labels.csv), new (Vientiane zip + labels csv), artifacts (export bundle: norm_stats + *_s0).
Outputs (synced to S3): train/ (run_all outputs), vientiane_s{seed}/ (preds_<model>.csv, metrics.json, METRICS.md).
"""
import argparse, glob, os, shutil, subprocess, sys
p = argparse.ArgumentParser()
p.add_argument("--seeds", default="1,2")
p.add_argument("--only", default="")
p.add_argument("--labels", default="vientiane_gold.csv")
p.add_argument("--out", default="/opt/ml/checkpoints")
a, _ = p.parse_known_args()
H = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get("SM_CHANNEL_RAW", "/opt/ml/input/data/raw")
NEW = os.environ["SM_CHANNEL_NEW"]
ART = os.environ["SM_CHANNEL_ARTIFACTS"]
tr_out = os.path.join(a.out, "train")
env = dict(os.environ, SAVE_ALL_SEEDS="1")
cmd = [sys.executable, os.path.join(H, "run_all.py"), "--raw", RAW, "--out", tr_out, "--seeds", a.seeds]
if a.only:
    cmd += ["--only", a.only]
print("RUN", cmd, flush=True)
subprocess.run(cmd, env=env, check=True)


def predict(seed, art_dir):
    out = os.path.join(a.out, f"vientiane_s{seed}")
    if os.path.exists(os.path.join(out, "metrics.json")):
        print("skip", out, flush=True)
        return
    c = [sys.executable, os.path.join(H, "predict.py"), "predict", "--data", NEW, "--labels", a.labels,
         "--artifacts", art_dir, "--out", out, "--work", f"/tmp/work_pred_s{seed}"]
    if a.only:
        c += ["--models", a.only]
    print("RUN", c, flush=True)
    subprocess.run(c, check=True)


predict(0, ART)  # re-score seed 0 with the same code path (should reproduce results/vientiane)
for s in [int(x) for x in a.seeds.split(",")]:
    st = f"/tmp/art_s{s}"
    os.makedirs(st, exist_ok=True)
    shutil.copy(os.path.join(ART, "norm_stats.json"), st)
    n = 0
    for f in glob.glob(os.path.join(tr_out, f"*_s{s}.pt")):
        shutil.copy(f, os.path.join(st, os.path.basename(f)[:-len(f"_s{s}.pt")] + "_s0.pt")); n += 1
    for f in glob.glob(os.path.join(tr_out, f"M0_*_s{s}.joblib")):
        shutil.copy(f, os.path.join(st, os.path.basename(f)[:-len(f"_s{s}.joblib")] + ".joblib")); n += 1
    print(f"seed {s}: staged {n} models", flush=True)
    predict(s, st)
print("VT_SEEDS DONE", flush=True)
