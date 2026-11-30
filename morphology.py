"""Run the planned validation-only follow-up when velocity improves stain but loses texture."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from statistics import mean
import torch
from evaluate import Evaluator
from train import run, write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=Path("morphology"))
    args=parser.parse_args()
    main_result=json.loads((args.study/"evaluation/decision.json").read_text())
    assert main_result["gates"]["color"] and not main_result["gates"]["texture"]
    initial=args.study/"training"/f"ema_{main_result['velocity_checkpoint']}.pt"
    args.out.mkdir(exist_ok=True,parents=True)
    seeds=[31001,31002,31003]
    policy=dict(initial_step=main_result["velocity_checkpoint"],extra_updates=1500,
                seeds=seeds,draw_seed=32004,scope="validation only",
                primary="lower mean texture Wasserstein distance versus equally continued uniform velocity",
                p2="unit-mean alpha_bar * (1-alpha_bar), equivalent to epsilon-space P2 with k=gamma=1")
    write_json(policy,args.out/"protocol.json")
    all_records={}
    evaluator=None
    for arm in ("uniform","p2"):
        folder=args.out/arm
        run(SimpleNamespace(data=args.data,output=folder,device="cuda",prediction_type="v",steps=1500,
                            microbatch=16,init_ema=initial,weighting=arm))
        torch.set_float32_matmul_precision("highest")
        if evaluator is None:
            evaluator=Evaluator(SimpleNamespace(data=args.data,run=folder,output=folder/"validation",
                                                device="cuda",batch=16))
        evaluator.root=folder
        evaluator.out=folder/"validation"
        all_records[arm]=[evaluator.run(1500,50,"validation",s) for s in seeds]
        torch.cuda.empty_cache()
    means={arm:{key:mean(r[key] for r in records) for key in
                ("color_w1","texture_w1","flat_error","fid_pool3","fid_ignite","is_generated")}
           for arm,records in all_records.items()}
    write_json(dict(protocol=policy,means=means,records=all_records),args.out/"results.json")
    print("Morphology follow-up complete",means,flush=True)


if __name__=="__main__":
    main()
