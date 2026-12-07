"""录制数据 (vla.recorder 格式) -> LeRobotDataset, 供 lerobot-train 微调。工作站运行, 需要 lerobot + Pillow。

  python3 -m vla.convert_lerobot --root /data/touchr1_demos --repo-id local/touch_r1_pick_place \
      --out /data/lerobot/touch_r1_pick_place

之后:
  lerobot-train --policy.path=lerobot/smolvla_base --policy.push_to_hub=false \
      --dataset.repo_id=local/touch_r1_pick_place --dataset.root=/data/lerobot/touch_r1_pick_place \
      --batch_size=64 --steps=20000 --output_dir=outputs/train/touch_r1_smolvla
"""
import argparse, json, os

from . import spec


def iter_episodes(root, only_success=True):
    """按目录名顺序产出 (meta, steps, ep_dir)。only_success 时只要 meta.success 为 true 的; 空 episode 跳过。"""
    base = os.path.join(root, "episodes")
    for name in sorted(os.listdir(base)):
        ep = os.path.join(base, name)
        mp = os.path.join(ep, "meta.json")
        if not os.path.isfile(mp):
            continue   # 没正常收尾的录制
        with open(mp) as f:
            meta = json.load(f)
        if only_success and meta.get("success") is not True:
            continue
        with open(os.path.join(ep, "steps.jsonl")) as f:
            steps = [json.loads(line) for line in f if line.strip()]
        if not steps:
            continue
        yield meta, steps, ep


def features(use_videos=True):
    h, w = spec.IMAGE_HW
    vec = lambda names: {"dtype": "float32", "shape": (len(names),), "names": list(names)}
    return {
        spec.STATE_KEY: vec(spec.STATE_NAMES),
        spec.ACTION_KEY: vec(spec.ACTION_NAMES),
        spec.IMAGE_KEY: {"dtype": "video" if use_videos else "image", "shape": (h, w, 3),
                         "names": ["height", "width", "channels"]},
    }


def convert(root, repo_id, out, only_success=True, use_videos=True, task_override=None):
    import numpy as np
    from PIL import Image
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset.create(repo_id=repo_id, fps=spec.FPS, features=features(use_videos), root=out,
                               robot_type=spec.ROBOT_TYPE, use_videos=use_videos)
    n_ep = n_fr = 0
    for meta, steps, ep in iter_episodes(root, only_success):
        if meta.get("fps", spec.FPS) != spec.FPS:
            raise ValueError(f"{ep}: fps {meta.get('fps')} != {spec.FPS}")
        task = task_override or meta["task"]
        for s in steps:
            img = np.asarray(Image.open(os.path.join(ep, "frames", "%06d.jpg" % s["i"])).convert("RGB"))
            ds.add_frame({spec.STATE_KEY: np.asarray(s["state"], dtype=np.float32),
                          spec.ACTION_KEY: np.asarray(s["action"], dtype=np.float32),
                          spec.IMAGE_KEY: img, "task": task})
        ds.save_episode()
        n_ep += 1
        n_fr += len(steps)
    ds.finalize()
    return n_ep, n_fr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="录制目录 (含 episodes/)")
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--out", required=True, help="LeRobotDataset 输出目录 (不能已存在)")
    ap.add_argument("--include-unlabeled", action="store_true",
                    help="也转换未标记成功的 episode (失败的、VLA 执行时录的); 默认只转 success=true 的")
    ap.add_argument("--images", action="store_true", help="存成逐帧图片而不是视频")
    ap.add_argument("--task", help="统一覆盖任务描述")
    a = ap.parse_args(argv)
    n_ep, n_fr = convert(a.root, a.repo_id, a.out, not a.include_unlabeled, not a.images, a.task)
    print(f"converted {n_ep} episodes / {n_fr} frames -> {a.out}")


if __name__ == "__main__":
    main()
