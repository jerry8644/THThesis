"""Stage the six fixed-offset GELU comparisons in both formal overviews."""
import argparse
from pathlib import Path
from finish_random_output_error import stage

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    stage(args.output.resolve(),fixed=True)
