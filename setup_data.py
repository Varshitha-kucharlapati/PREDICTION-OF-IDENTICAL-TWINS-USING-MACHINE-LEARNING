"""Download the documented OpenMx teaching dataset, then train locally."""
import argparse, subprocess, sys, urllib.request
from pathlib import Path
from train import prepare, fit
ROOT=Path(__file__).resolve().parent
URL='https://csvbase.com/rmirror/twinData.csv'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv',type=Path); p.add_argument('--confirm-terms',action='store_true'); args=p.parse_args()
    if not args.confirm_terms: p.error('Review data/SOURCES.md first, then pass --confirm-terms.')
    target=args.csv or ROOT/'data'/'twinData.csv'
    if args.csv is None and not target.exists():
        target.parent.mkdir(exist_ok=True); temp=target.with_suffix('.tmp')
        try:
            with urllib.request.urlopen(urllib.request.Request(URL,headers={'User-Agent':'TwinZygosityResearch/1.0'}),timeout=60) as resp:
                payload=resp.read(10_000_001)
            if len(payload)>10_000_000: raise ValueError('Unexpected download size')
            temp.write_bytes(payload); prepare(temp); temp.replace(target)
        except Exception as exc:
            temp.unlink(missing_ok=True)
            raise SystemExit(f'Download failed: {exc}\nUse R export instructions in data/SOURCES.md, then run setup_data.py --confirm-terms --csv PATH.')
    fit(target,ROOT/'models'/'real',source='Imported CSV (verify provenance)' if args.csv else 'OpenMx twinData via CSV mirror (source checked by user)')
if __name__=='__main__': main()
