# unity-3d-agent-harness

[![CI](https://github.com/dfy-graphics-lab/unity-3d-agent-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/dfy-graphics-lab/unity-3d-agent-harness/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Unity 2022.3 LTS](https://img.shields.io/badge/Unity-2022.3%20LTS-000000.svg)](unity/README.md)

Deterministic, zero-LLM verification harness and Unity Editor C# probe suite for long-horizon autonomous 3D asset, shader, and runtime pipelines (built for **Unity 2022.3 LTS · Built-in Render Pipeline · Linear Color Space · stylized alpha-blended shaders such as `lilToon` · `SpringBone` character rigs**).

Maintained by **DFY Graphics Lab** ([dafeiyu1127.xyz](https://dafeiyu1127.xyz)).

---

## Visual Demo: Zero-LLM Alpha-Halo Detection (Zero False Positives on Dark Hair)

Generated deterministically via `python examples/generate_demo_assets.py` (procedural 3D-shaded RGBA test subjects, zero external assets):

![Stage-0 Pixel Gate 3-Way Comparison Board](docs/assets/demo_comparison_board.png)

**4x nearest-neighbor edge ROI zoom** comparing a clean straight-alpha edge against a premultiplied/linear dark-fringe defect caught at zero LLM token cost:

![4x Alpha-Halo Edge Crop Comparison](docs/assets/demo_edge_crop_4x.png)

<details>
<summary>Inspect actual JSON failure telemetry emitted by <code>u3d-pixel-gate</code> (full report in <code>examples/sample_gate_failure.json</code>)</summary>

```json
{
  "id": "defect_dark_alpha_halo",
  "pass": false,
  "llm_tokens_used": 0,
  "candidate": "examples/renders/defect_dark_alpha_halo.png",
  "fail_reasons": [
    "alpha_dark_halo: halo_ratio=0.9954 > 0.25 (semi=0.9954, border=0.0)"
  ],
  "checks": {
    "non_blank": { "passed": true, "non_blank_pct": 27.403, "rgb_std": 102.588 },
    "resolution_match": { "passed": true, "candidate": [320, 320], "baseline": [320, 320] },
    "alpha_halo": {
      "passed": false,
      "halo_ratio": 0.9954,
      "max_halo_ratio": 0.25,
      "semi_pixels": 1726,
      "semi_dark_pixels": 1718
    }
  }
}
```

</details>

---

## Why This Harness Exists

When autonomous coding and multimodal agents iterate over multi-day 3D character or scene work orders (rigging, hair/garment assembly, shader parameter tuning, and C# runtime controllers), standard compilation checks miss three critical failure modes:

1. **Silent asset drift**: edits leaking into frozen factory roots, vendor packages, or out-of-scope prefabs.
2. **Silent visual regressions**: blank/flat renders, resolution drift against baseline cameras, and dark alpha-halo fringes on semi-transparent hair/garment edges that stall open-ended visual debugging loops.
3. **Silent dynamics / prefab breakage**: missing scripts, forbidden external SDK dependencies, broken shader slots, or diverging/oscillating spring bone chains.

`unity-3d-agent-harness` pairs drop-in **Unity 2022.3 LTS Editor C# probes** with **deterministic Python CLI gates** so every work order produces machine-readable JSON telemetry before multimodal or human QA.

---

## Architecture & Components

```text
Unity 2022.3 LTS (-batchmode)
  ├─► unity/Editor/TurntableCaptureProbe.cs
  │     Asset health audit (Missing Scripts, forbidden SDK namespaces, error shaders)
  │     + Isolated Layer-30 RGBA turntable renders (Linear R16G16B16A16_SFloat -> sRGB PNG)
  │     + Emits turntable_manifest.json & pixel_gate_jobs.json
  │
  └─► unity/Editor/SpringDynamicsTelemetryProbe.cs
        Fixed-dt (1/60s) bone-chain replay telemetry (displacement, swing angle,
        tip speed, settle convergence, NaN/Inf & quaternion norm checks)

Deterministic Zero-LLM Python Gates
  ├─► u3d-scope-guard   (src/unity_3d_agent_harness/scope_guard.py)
  ├─► u3d-pixel-gate    (src/unity_3d_agent_harness/pixel_gate.py)
  └─► u3d-board         (src/unity_3d_agent_harness/board.py)
```

| Layer | Component | Entry Point | What It Verifies |
|---|---|---|---|
| **Unity C#** | **Headless Turntable & Asset Audit** | `TurntableCaptureProbe.RunFromCommandLine` | Missing scripts, forbidden external SDK namespaces (e.g., `VRC.*`), null/error shader slots, isolated Layer-30 RGBA turntable captures, atomic `pixel_gate_jobs.json` export. |
| **Unity C#** | **Spring Dynamics Telemetry** | `SpringDynamicsTelemetryProbe.RunSyntheticAudit` / `SampleBoneChain` | Fixed-step (`1/60s`) bone-chain displacement (`mm`), swing angle (`deg`), linear tip speed (`mm/s`), post-excitation settle convergence (`< 35 mm/s` for `>= 0.16s`), quaternion norm & divergence bounds. |
| **Python CLI** | **Stage-0 Pixel Pre-Gate** | `u3d-pixel-gate` | Non-blank / non-flat check, exact baseline resolution parity, and $O(H \cdot W)$ 2D prefix-sum local-contrast alpha-halo dark-fringe detection (zero false positives on legitimate dark hair/garments). |
| **Python CLI** | **TOCTOU-Safe Scope Guard** | `u3d-scope-guard` | Entry/exit SHA-256 content snapshots with pinned snapshot-hash verification, symlink/reparse-point refusal, frozen-root write blocking, and modified/missing/extra drift reporting. |
| **Python CLI** | **Lossless Board & ROI Builder** | `u3d-board` | Multi-angle side-by-side PNG comparison grids (`dark` / `light` / `checker` backdrops) and nearest-neighbor 1:1 / Nx ROI crops for edge inspection. |

See [`unity/README.md`](unity/README.md) for full Unity `-batchmode` CLI flags and C# integration examples.

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -v
```

### Reproduce the Procedural Visual Demo

```bash
python examples/generate_demo_assets.py
```

### Pipe Unity Turntable Output Directly into Python Gates

```bash
# 1. Zero-LLM Stage-0 pixel pre-gate (exit code 0 if all pass, 1 on gate failure)
u3d-pixel-gate --batch-stdin < ./artifacts/turntable/pixel_gate_jobs.json

# 2. Entry/exit SHA-256 scope guard
u3d-scope-guard snapshot --root ./unity_project --target Assets/Characters --out ./entry_snapshot.json
u3d-scope-guard verify --snapshot ./entry_snapshot.json --expected-snapshot-sha256 <64-hex-sha256> --check-roster

# 3. Multi-angle comparison board & zoomed edge crop
u3d-board grid --inputs base.png,cand.png --labels "Baseline,Candidate" --cols 2 --bg checker --out board.png
u3d-board crop --input cand.png --box 240,120,160,160 --scale 4 --out edge_zoom.png
```

## License

MIT © 2026 DFY Graphics Lab
