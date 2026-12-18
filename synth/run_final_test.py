"""Evaluate frozen models once on the locked H7 final test. No tuning flags."""
import argparse
from pathlib import Path
from synth_v0.locked_test import run_final

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,default=Path('../analysis'))
    parser.add_argument('--out',type=Path,default=Path('../analysis/final_test_h7'))
    args = parser.parse_args()
    run_final(args.analysis,args.out,Path(__file__).parent)
