"""Put the class list and advice thresholds back into config.json of MHkhan50/plantdoc-efficientnet-b0-selective-advice.

A later config.json (added so the Hub counts downloads) replaced the original one, so code that reads
cfg["classes"] and cfg["advice_thresholds"] failed. The same values are in the browser demo's meta.js
(Space MHkhan50/leaf-check), exported from these weights. This keeps the current keys and adds the original ones.

    python3 hf/restore_config.py            # dry run: print the new config
    python3 hf/restore_config.py --apply    # upload (needs `hf auth login`)
"""
import argparse
import json

from huggingface_hub import HfApi, hf_hub_download

MODEL = "MHkhan50/plantdoc-efficientnet-b0-selective-advice"
SPACE = "MHkhan50/leaf-check"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    cur = json.load(open(hf_hub_download(MODEL, "config.json", force_download=True)))
    js = open(hf_hub_download(SPACE, "meta.js", repo_type="space", force_download=True)).read()
    meta = json.loads(js.split("=", 1)[1].strip().rstrip(";"))
    new = dict(cur)
    new.update({"architecture": "timm efficientnet_b0", "classes": meta["classes"],
                "healthy_classes": meta["healthy"], "input": "RGB, resize 288, centre crop 256, ImageNet mean/std",
                "ensemble": "average the softmax of the 3 seeds", "advice_thresholds": meta["thresholds"],
                "policies": meta["policies"]})
    print(f"{len(new['classes'])} classes; thresholds {new['advice_thresholds']}; keys {sorted(new)}")
    if not a.apply:
        print("dry run (add --apply to upload)")
        return
    HfApi().upload_file(path_or_fileobj=json.dumps(new, indent=1).encode(), path_in_repo="config.json", repo_id=MODEL,
                        commit_message="config.json: restore the class list and advice thresholds")
    print(f"done: https://huggingface.co/{MODEL}")


if __name__ == "__main__":
    main()
