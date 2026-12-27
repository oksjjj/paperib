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
        # 각 모델은 독립 실행된다. 전체 학습을 요청한 경우 각각 한 번씩 실행한다.
        execute("models.hourae.run_plmn", "--plmn", plmn)
        execute("models.clusterae.run_plmn", "--plmn", plmn)
        execute("models.timeae.run_plmn", "--plmn", plmn)
        execute("models.roca.run_plmn", "--plmn", plmn)
        execute("models.dualae.run_plmn", "--plmn", plmn)

    scope = ("--plmn", args.plmn) if args.plmn else ("--all",)
    # 방금 학습한 자체 AE의 VUS를 가능한 경우 재사용하며 prediction JSON을 갱신한다.
    # 전체 요약 파일을 갱신할 때는 학습 없이 evaluation.eval_metrics를 별도 실행한다.
    execute("evaluation.eval_vus", *scope, "--reuse-own-metrics")


if __name__ == "__main__":
    main()
