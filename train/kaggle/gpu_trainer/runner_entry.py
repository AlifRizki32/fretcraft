"""Thin Bootstrap Runner for `johndoee32/fretcraft-gpu-trainer` (Tahap 04 T4x2 Cloud Runner)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

HF_CHECKPOINT_REPO = "Jamaludinnnnm/fretcraft-checkpoints"
HF_PUBLIC_ONNX_REPO = "Jamaludinnnnm/fretcraft-onnx"
KERNEL_EDITOR_URL = "https://www.kaggle.com/code/johndoee32/fretcraft-gpu-trainer/edit"
PILAR2_MODES = frozenset(
    {
        "07A_PILAR2_ACOUSTICPRO_6FOLD",
        "07B_PILAR2_STUDIOSYM_6FOLD",
        "07C_EXPORT_PILAR2_ONNX_AND_GATES",
    }
)
CPU_ONLY_EXPORT_MODES = frozenset(
    {
        "05_EXPORT_ONNX_AND_PARITY",
        "07C_EXPORT_PILAR2_ONNX_AND_GATES",
    }
)


def resolve_dispatcher_for_mode(bundle: Path, mode: str) -> Path:
    """Routes Stage 07 Pilar 2 modes lazily to `dispatch_pilar2.py` and legacy modes to `dispatch_gpu.py`."""
    mode_u = mode.strip().upper()
    if mode_u in PILAR2_MODES:
        return bundle / "train" / "kaggle" / "dispatch_pilar2.py"
    return bundle / "train" / "kaggle" / "dispatch_gpu.py"


def find_code_bundle() -> Path:
    root = Path("/kaggle/input")
    for p in root.rglob("kaggle_stage_mode.txt"):
        parent = p.parent
        if (parent / "train" / "kaggle" / "dispatch_gpu.py").exists():
            return parent
    raise FileNotFoundError(f"Could not locate fretcraft-code-bundle under {root}")


def inject_hf_secret_silently() -> str:
    if os.environ.get("HF_TOKEN"):
        os.environ["FRETCRAFT_HF_SECRET_SOURCE"] = "env"
        return "env"
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok and str(tok).strip():
            os.environ["HF_TOKEN"] = str(tok).strip()
            os.environ["FRETCRAFT_HF_SECRET_SOURCE"] = "kaggle_secrets"
            return "kaggle_secrets"
        os.environ["FRETCRAFT_HF_SECRET_SOURCE"] = "missing"
        os.environ["FRETCRAFT_HF_SECRET_ERR"] = "EmptySecret"
    except Exception as exc:
        os.environ["FRETCRAFT_HF_SECRET_SOURCE"] = "missing"
        os.environ["FRETCRAFT_HF_SECRET_ERR"] = type(exc).__name__
    return "missing"


def require_hf_token_write_guard(repo_id: str = HF_CHECKPOINT_REPO, out_dir: Path = Path("/kaggle/working")) -> dict[str, object]:
    """Verifies HF_TOKEN availability & write permission BEFORE starting GPU training (never prints token)."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    src = os.environ.get("FRETCRAFT_HF_SECRET_SOURCE", "missing")
    block_reason: str | None = None
    hf_user: str | None = None
    hf_role: str | None = None
    repo_private: bool | None = None

    if not tok:
        block_reason = f"HF_TOKEN tidak ditemukan (source={src}, err={os.environ.get('FRETCRAFT_HF_SECRET_ERR', 'unset')})."
    else:
        headers = {"Authorization": f"Bearer {tok}"}
        try:
            with urllib.request.urlopen(
                urllib.request.Request("https://huggingface.co/api/whoami-v2", headers=headers), timeout=15
            ) as resp:
                who = json.loads(resp.read().decode("utf-8"))
            hf_user = who.get("name")
            hf_role = (who.get("auth") or {}).get("accessToken", {}).get("role")
            if hf_role == "read":
                block_reason = f"HF_TOKEN untuk akun '{hf_user}' hanya berizin 'read', bukan 'write'."
        except Exception as exc:
            block_reason = f"Gagal memverifikasi HF_TOKEN via whoami-v2 ({type(exc).__name__})."

        if block_reason is None:
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(f"https://huggingface.co/api/models/{repo_id}", headers=headers), timeout=15
                ) as resp:
                    repo = json.loads(resp.read().decode("utf-8"))
                repo_private = repo.get("private")
            except urllib.error.HTTPError as exc:
                block_reason = f"Repo HF Private '{repo_id}' tidak dapat diakses (HTTP {exc.code})."
            except Exception as exc:
                block_reason = f"Gagal mengakses repo HF Private '{repo_id}' ({type(exc).__name__})."

        # Verify actual write capability if huggingface_hub is already installed
        if block_reason is None:
            try:
                from huggingface_hub import HfApi  # type: ignore

                HfApi(token=tok).create_repo(
                    repo_id=repo_id,
                    repo_type="model",
                    private=(repo_id == HF_CHECKPOINT_REPO),
                    exist_ok=True,
                )
            except ImportError:
                pass
            except Exception as exc:
                block_reason = f"HF_TOKEN tidak memiliki izin write ke '{repo_id}' ({type(exc).__name__})."

    if block_reason is not None:
        payload = {
            "blocked": True,
            "reason": block_reason,
            "hf_secret_source": src,
            "hf_repo_id": repo_id,
            "editor_url": KERNEL_EDITOR_URL,
            "action_required": "Buka editor Kaggle Web UI -> Add-ons > Secrets -> centang HF_TOKEN (izin write) -> Save & Run All.",
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "hf_guard_blocked.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            "\n" + "=" * 72 + "\n"
            "HALT GPU GUARD: HF_TOKEN tidak siap / tidak memiliki izin write!\n"
            f"Alasan : {block_reason}\n"
            f"Repo HF: {repo_id}\n"
            f"Editor : {KERNEL_EDITOR_URL}\n"
            "Tindakan: Centang HF_TOKEN di Add-ons -> Secrets pada Kaggle Web UI, lalu Save & Run All.\n"
            + "=" * 72,
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2)

    return {
        "blocked": False,
        "hf_secret_source": src,
        "hf_user": hf_user,
        "hf_role": hf_role or "write",
        "hf_repo_id": repo_id,
        "hf_repo_private": repo_private,
    }


def main() -> None:
    secret_src = inject_hf_secret_silently()
    bundle = Path(os.environ["FRETCRAFT_BUNDLE_DIR"]) if os.environ.get("FRETCRAFT_BUNDLE_DIR") else find_code_bundle()
    out_dir = Path(os.environ.get("FRETCRAFT_OUT_DIR", "/kaggle/working"))
    mode = (bundle / "kaggle_stage_mode.txt").read_text(encoding="utf-8").strip()
    mode_u = mode.strip().upper()
    dispatcher = resolve_dispatcher_for_mode(bundle, mode_u)
    is_cpu_export = mode_u in CPU_ONLY_EXPORT_MODES
    skip_hf_dry = (
        mode_u in PILAR2_MODES
        and os.environ.get("FRETCRAFT_PILAR2_SKIP_HF_UPLOAD", "0").strip().lower() in ("1", "true", "yes")
    )
    print(
        f"Thin Runner located bundle={bundle} | stage_mode={mode_u} | dispatcher={dispatcher.name} "
        f"| cpu_only={is_cpu_export} | hf_secret_source={secret_src}",
        flush=True,
    )
    if mode_u != "CHECK_ENV_AND_SECRET" and not skip_hf_dry:
        guard_info = require_hf_token_write_guard(HF_CHECKPOINT_REPO, out_dir)
        print(
            f"HF Write Guard PASSED | user={guard_info['hf_user']} | role={guard_info['hf_role']} | repo={guard_info['hf_repo_id']}",
            flush=True,
        )
        if mode_u == "07C_EXPORT_PILAR2_ONNX_AND_GATES":
            pub_info = require_hf_token_write_guard(HF_PUBLIC_ONNX_REPO, out_dir)
            print(
                f"HF Public ONNX Guard PASSED | user={pub_info['hf_user']} | repo={pub_info['hf_repo_id']}",
                flush=True,
            )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(bundle)
    if is_cpu_export:
        env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-u", str(dispatcher), "--mode", mode, "--bundle-dir", str(bundle), "--out-dir", str(out_dir)],
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
