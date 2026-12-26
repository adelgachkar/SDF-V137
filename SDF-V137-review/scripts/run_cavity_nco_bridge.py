#!/usr/bin/env python3
"""Run a cavity/NCO bridge example and print event rows."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sdf_v137_cavity_nco_bridge import CavityNCOBridge, CavityNCOConfig
p=argparse.ArgumentParser(); p.add_argument('--ticks',type=int,default=150); p.add_argument('--omega',type=float,default=2*3.141592653589793); p.add_argument('--delay',type=float,default=0.0)
a=p.parse_args(); bridge=CavityNCOBridge(CavityNCOConfig(a.omega,a.delay))
for row in bridge.run(a.ticks):
 if row['triggered'] or row['delivered']: print(json.dumps(row))
