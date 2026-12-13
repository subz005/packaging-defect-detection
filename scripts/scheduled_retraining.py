#!/usr/bin/env python3
"""Optional weekly retraining scheduler. Run as a separate service, not inside Flask."""
from pathlib import Path
import subprocess, sys
from apscheduler.schedulers.blocking import BlockingScheduler
ROOT=Path(__file__).resolve().parents[1]

def retrain():
    subprocess.run([sys.executable,str(ROOT/'scripts/retrain_and_promote.py')],cwd=ROOT,check=False)

scheduler=BlockingScheduler(timezone='Asia/Karachi')
scheduler.add_job(retrain,'cron',day_of_week='sun',hour=2,minute=0,id='weekly_qc_retrain',replace_existing=True)
if __name__=='__main__': scheduler.start()
