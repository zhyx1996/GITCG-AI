"""Evaluate all five ablation checkpoints on fresh paired seeds."""
from .scale_train import ROOT, WEIGHTS
from .recheck import main
from .audit_recheck import audit


if __name__=="__main__":
    models = dict(gpu500="runs/gpu500/best.pt")
    models.update({label:(ROOT/label/"best.pt").as_posix() for label in WEIGHTS})
    out = ROOT/"arena"
    main(out,models,base=31762001,workers=8)
    audit(out,models)
