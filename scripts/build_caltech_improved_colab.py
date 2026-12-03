"""Build a self-contained, source-hashed Colab GPU notebook for Caltech-101 Improved Two-Stage (B1-B5)."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def build():
    data = io.BytesIO()
    paths = sorted(p for p in (ROOT / "src/tacs").rglob("*.py") if "__pycache__" not in p.parts)
    paths.append(ROOT / "pyproject.toml")
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            info = zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), (2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())
    raw = data.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    cells = []

    def code(text):
        ast.parse(text)
        cells.append(
            dict(
                cell_type="code",
                metadata={},
                execution_count=None,
                outputs=[],
                source=text.splitlines(True),
            )
        )

    cells.append(
        dict(
            cell_type="markdown",
            metadata={},
            source=[
                "# TACS Caltech-101 — Improved Two-Stage (B1-B5), seed 44\n",
                "Bao gồm đầy đủ cải tiến huấn luyện selector:\n",
                "- **B1:** Live candidate gradients cho các mẫu context được chọn + làm mới bank định kỳ.\n",
                "- **B2:** Cosine similarity selector kèm nhiệt độ học được (`logit_scale`) + entropy regularization.\n",
                "- **B3:** RLOO (Leave-One-Out) advantage đa context trên cùng một query.\n",
                "- **B4:** Warmup `policy_weight` (0 → 1) + Cosine annealing nhiệt độ Gumbel-Softmax (1.0 → 0.1).\n",
                "- **B5:** Auxiliary query-only loss (`aux_query_weight=0.5`) + label smoothing (`0.1`).\n\n",
                "Yêu cầu GPU T4 trở lên trên Colab/Kaggle. Lưu checkpoint vào Drive sau mỗi epoch, không mở test.\n",
            ],
        )
    )
    code(
        """# 1. KIỂM TRA GPU & CÀI THƯ VIỆN
import os, subprocess, sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '2'
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Chọn GPU T4 trước khi chạy; không tự train CPU.')
print('GPU:', torch.cuda.get_device_name(0), 'torch:', torch.__version__, flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', 'timm==1.0.30', 'psutil>=5.9', 'setuptools>=68', 'wheel'], check=True)
"""
    )
    code(
        """# 2. MOUNT DRIVE & CHỌN THƯ MỤC OUTPUT RIÊNG (không ghi đè run cũ)
from google.colab import drive
drive.mount('/content/drive')
OUTPUT_ROOT = Path('/content/drive/MyDrive/TACS_Caltech101_Demo/seed44_improved_b1b5_v1')
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
print('Persistent output:', OUTPUT_ROOT, flush=True)
print('Existing entries:', sorted(p.name for p in OUTPUT_ROOT.iterdir()), flush=True)
"""
    )
    code(
        f"""# 3. GIẢI NÉN SOURCE NHÚNG SẴN (đã hash SHA256)
import base64, hashlib, io, zipfile
SOURCE_SHA256 = {sha!r}
raw = base64.b64decode({base64.b64encode(raw).decode()!r})
if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
    raise ValueError('Source bundle hash mismatch')
PROJECT_DIR = Path('/content/tacs_caltech101_improved')
PROJECT_DIR.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(raw)) as archive:
    if not all((PROJECT_DIR / n).resolve().is_relative_to(PROJECT_DIR.resolve()) for n in archive.namelist()):
        raise ValueError('Unsafe source path')
    archive.extractall(PROJECT_DIR)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '-e', str(PROJECT_DIR)], check=True)
os.chdir(PROJECT_DIR)
sys.path.insert(0, str(PROJECT_DIR / 'src'))
DATA_ROOT = PROJECT_DIR / 'data'
print('Source verified:', SOURCE_SHA256, flush=True)
"""
    )
    code(
        """# 4. TẢI CALTECH-101 & TẠO SPLIT CHUẨN
from tacs.caltech.data import atomic_json, prepare
inventory, split = prepare(DATA_ROOT, OUTPUT_ROOT / 'split.json', download=True)
atomic_json(OUTPUT_ROOT / 'inventory.json', inventory)
print('Classes:', len(inventory['classes']), 'Images:', len(inventory['items']), flush=True)
print({k: len(split[k]) for k in ('query_train', 'candidate_pool', 'validation', 'test')}, flush=True)
assert len(inventory['classes']) == 101
"""
    )
    code(
        """# 5. CẤU HÌNH HUẤN LUYỆN (improved_pilot = no_context + two_stage_improved)
EPOCHS = 100
BASELINE = 'improved_pilot'  # Chạy no_context để lấy reference encoder, rồi two_stage_improved (B1-B5)
STOP_AFTER = None  # Đặt ví dụ 30 nếu muốn dừng theo chặng và resume sau
print('Plan:', BASELINE, 'epochs:', EPOCHS, 'stop_after:', STOP_AFTER, flush=True)
"""
    )
    code(
        """# 6. HUẤN LUYỆN — CHỈ BẤM CELL NÀY KHI MUỐN BẮT ĐẦU TRAIN
import shlex
cmd = [
    sys.executable, '-u', '-m', 'tacs.caltech.run',
    '--data-root', str(DATA_ROOT),
    '--output-root', str(OUTPUT_ROOT),
    '--baseline', BASELINE,
    '--epochs', str(EPOCHS),
    '--aux-query-weight', '0.5',
]
if STOP_AFTER is not None:
    cmd += ['--stop-after', str(STOP_AFTER)]
print('Executing:', shlex.join(cmd), flush=True)
env = dict(os.environ, PYTHONUNBUFFERED='1')
with (OUTPUT_ROOT / 'train.log').open('a', encoding='utf-8', buffering=1) as log:
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
        status = process.wait()
if status:
    raise RuntimeError(f'Train stopped with code {status}')
"""
    )
    code(
        """# 7. XÁC MINH KẾT QUẢ VALIDATION (chưa mở test)
import json
from tacs.caltech.data import digest
for name in ('no_context', 'two_stage_improved'):
    folder = OUTPUT_ROOT / name
    report = json.loads((folder / 'result.json').read_text())
    metrics = json.loads((folder / 'metrics.json').read_text())
    assert report['status'] == 'complete' and not report['test_evaluated']
    assert len(metrics['history']) == EPOCHS
    assert report['checkpoint_sha256'] == digest(folder / 'checkpoint_best.pt')
    print(f'{name}: COMPLETE | best val acc = {report["best_val_accuracy"]:.2%}', flush=True)
"""
    )
    return dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata=dict(
            kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            accelerator="GPU",
            colab=dict(name="TACS_Caltech101_Improved_B1B5_seed44.ipynb"),
        ),
    )


def main():
    path = ROOT / "notebooks/TACS_Caltech101_Improved_B1B5_seed44.ipynb"
    nb = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Built notebook: {path}")


if __name__ == "__main__":
    main()
