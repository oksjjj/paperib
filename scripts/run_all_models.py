"""논문 대상 사업자의 전체 모델을 학습하고 VALID 평가를 실행한다."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.features import PAPER_PLMNS


def execute(module: str, *args: str) -> None:
    # 현재 가상환경의 Python을 사용하고 실패하면 이후 평가를 진행하지 않는다.
    command = [sys.executable, "-m", module, *args]
    print("실행: " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plmn", choices=PAPER_PLMNS, help="생략하면 전체 사업자")
    args = parser.parse_args()
    plmns = (args.plmn,) if args.plmn else PAPER_PLMNS

    for plmn in plmns:
        print(f"===== {plmn} =====", flush=True)
        # ClusterAE의 HourAE 자동 비교는 생략하고 각각 정확히 한 번만 학습한다.
        execute("models.hourae.run_plmn", "--plmn", plmn)
        execute("models.clusterae.run_plmn", "--plmn", plmn, "--skip_hour24_compare")
        execute("models.timeae.run_plmn", "--plmn", plmn)
        execute("models.roca.run_plmn", "--plmn", plmn)
        execute("models.dualae.run_plmn", "--plmn", plmn)

    scope = ("--plmn", args.plmn) if args.plmn else ("--all",)
    execute("evaluation.eval_vus", *scope, "--reuse-own-metrics")
    execute("evaluation.eval_thresholds", *scope)


if __name__ == "__main__":
    main()
