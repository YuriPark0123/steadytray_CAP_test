"""Recreate missing slip poses and check both force trials against the run logs."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from slip_trial import trial
from transport import carry

results=ROOT/'results'
on=int(sys.argv[1])
folder=results/'film'/f'grip{on}'
trial(folder,3.,bool(on),record=True)
assert json.loads((folder/'load.json').read_text())==json.loads((results/f'feedback/grip/{on}-3/load.json').read_text())
ref=results/f'feedback/carry/{on},8,4.5'
out=results/'film'/f'walk{on}'
out.mkdir(exist_ok=True)
carry(results/'exchange',output=out,enabled=bool(on),push=8,onset=4.5)
assert (out/'transport.csv').read_bytes()==(ref/'transport.csv').read_bytes()
print('verified',on)
