"""기존 모델 저장 경로의 paperib 하위 폴더를 제거한다(덮어쓰기 금지)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    # 모든 이동 대상의 충돌을 먼저 검사하여 기존 파일을 보호한다.
    folders = sorted((ROOT / "models").glob("*/model/*/paperib"))
    moves = [(src, folder.parent / src.name)
             for folder in folders if folder.is_dir()
             for src in folder.iterdir()]
    for src, dst in moves:
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(f"Destination already exists: {dst}")
    for src, dst in moves:
        src.rename(dst)
        print(f"{src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")
    for folder in folders:
        if folder.is_dir():
            folder.rmdir()
    print(f"Moved {len(moves)} entries.")


if __name__ == "__main__":
    main()
