# Unity Editor Probes (`unity-3d-agent-harness`)

Drop-in, zero-dependency C# Editor probes for **Unity 2022.3 LTS (Built-in Render Pipeline + Linear Color Space)**.

Both scripts live under the `DfyGraphicsLab.AgentHarness.Editor` namespace and rely solely on standard `UnityEngine`, `UnityEditor`, and `System` assemblies—no VRChat SDK, URP/HDRP packages, or third-party plugins are required to compile.

## Installation

Copy the `Editor/` scripts into any Unity 2022.3 LTS project under an `Editor` folder:

```text
<UnityProject>/
└── Assets/
    └── Editor/
        └── AgentHarness/
            ├── TurntableCaptureProbe.cs
            └── SpringDynamicsTelemetryProbe.cs
```

## 1. Headless Turntable Capture & Asset Health Probe

`TurntableCaptureProbe` runs in `-batchmode` to:

1. Force deterministic synchronous shader compilation (`ShaderUtil.allowAsyncCompilation = false`) and disable VSync.
2. Instantiate the target prefab and run an **Asset Health Audit**:
   - Missing script count
   - Forbidden external SDK namespace components via reflection prefix check (default: `VRC.,VRCSDK`)
   - Null material slots & `Hidden/InternalErrorShader` detection
   - Deduplicated material `render_queue` and sorted `shader_keywords` inventory
3. Render isolated multi-angle transparent RGBA frames on dedicated **Layer 30** (masking scene lights, setting flat ambient + no fog, restoring all scene/editor state in `finally`):
   - One-shot rest-pose bounding-box framing (`SkinnedMeshRenderer.BakeMesh` + static `Renderer.bounds`)
   - Linear `R16G16B16A16_SFloat` offscreen target with safe unpremultiply protection and Linear-to-sRGB conversion
   - Atomic PNG writes (`.tmp` + replace/move) and non-blank pixel telemetry
4. Atomically emit:
   - `turntable_manifest.json` (Unity/GPU/ColorSpace fingerprint, asset health report, per-view metrics)
   - `pixel_gate_jobs.json` (ready to pipe directly into `u3d-pixel-gate --batch-stdin`)

### CLI Invocation

```bash
# Replace <UNITY_EDITOR> with your Unity 2022.3 LTS executable path
<UNITY_EDITOR> \
  -batchmode -quit \
  -projectPath ./my_unity_project \
  -executeMethod DfyGraphicsLab.AgentHarness.Editor.TurntableCaptureProbe.RunFromCommandLine \
  -u3dTargetAsset Assets/Prefabs/SampleCharacter.prefab \
  -u3dOutDir ./artifacts/turntable \
  -u3dWidth 1024 \
  -u3dHeight 1024 \
  -u3dAngles 0,45,90,180,270 \
  -u3dPitch 8 \
  -u3dFov 30 \
  -u3dForbiddenNamespaces VRC.,VRCSDK \
  -logFile ./artifacts/turntable/unity_capture.log
```

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `-u3dTargetAsset` | *(required)* | Unity project-relative prefab asset path (`Assets/.../*.prefab`) |
| `-u3dOutDir` | *(required)* | Output directory for RGBA PNGs, `turntable_manifest.json`, and `pixel_gate_jobs.json` |
| `-u3dBaselineDir` | *(optional)* | Directory of baseline PNGs with matching filenames; populates `"baseline"` in `pixel_gate_jobs.json` when found |
| `-u3dWidth` | `1024` | Output frame width in pixels (`64`–`4096`) |
| `-u3dHeight` | `1024` | Output frame height in pixels (`64`–`4096`) |
| `-u3dAngles` | `0,45,90,180,270` | Comma-separated yaw orbit angles in degrees |
| `-u3dPitch` | `8` | Camera elevation pitch in degrees |
| `-u3dFov` | `30` | Vertical field of view in degrees |
| `-u3dPadding` | `1.15` | Framing safety margin multiplier |
| `-u3dForbiddenNamespaces` | `VRC.,VRCSDK` | Comma-separated component namespace/type prefixes flagged during asset health audit |

## 2. Deterministic Spring Dynamics Telemetry Probe

`SpringDynamicsTelemetryProbe` samples any articulated bone chain at fixed `dt = 1 / 60 s` and verifies:

- Tip local position (`rootAnchor.InverseTransformPoint(tip.position)`), zero-frame displacement (`mm`), and chain maximum swing angle (`deg`)
- Tip linear speed (`mm/s`) and post-excitation settle convergence (`< 35 mm/s` continuously sustained for `>= 0.16 s`)
- Numerical stability: `NaN`/`Infinity` detection, quaternion normalization error `|dot(q, q) - 1| < 0.02`, and maximum anchor radius bound
- Atomic structured JSON report containing environment fingerprint, pass/fail summary, and per-frame `ticks[]`

### Synthetic Self-Audit CLI Invocation

```bash
<UNITY_EDITOR> \
  -batchmode -quit \
  -projectPath ./my_unity_project \
  -executeMethod DfyGraphicsLab.AgentHarness.Editor.SpringDynamicsTelemetryProbe.RunSyntheticAudit \
  -u3dOutPath ./artifacts/spring_dynamics_telemetry.json \
  -u3dSteps 180 \
  -u3dExcitationSteps 36 \
  -u3dBoneCount 4 \
  -logFile ./artifacts/spring_audit.log
```

### Programmable C# API

Hook any runtime or custom spring solver into `SampleBoneChain`:

```csharp
using DfyGraphicsLab.AgentHarness.Editor;

var cfg = new SpringDynamicsTelemetryProbe.SamplingConfig
{
    totalSteps = 180,
    excitationSteps = 36,
    settleSpeedMmPerSec = 35f,
    settleHoldSec = 0.16f,
    maxRadiusMm = 600f
};

var report = SpringDynamicsTelemetryProbe.SampleBoneChain(
    rootAnchor,
    boneChain,
    (tick, dt) => mySpringSolver.Step(dt),
    cfg
);
SpringDynamicsTelemetryProbe.WriteReportAtomic("./artifacts/rig_telemetry.json", report);
```

## 3. End-to-End Wiring with `u3d-pixel-gate` & `u3d-board`

Once `TurntableCaptureProbe` finishes, pipe `pixel_gate_jobs.json` straight into the Stage-0 deterministic pixel pre-gate and assemble a lossless multi-angle review board:

```bash
# 1. Run zero-LLM Stage-0 pixel pre-gate (non-blank, resolution parity, alpha-halo fringe check)
u3d-pixel-gate --batch-stdin < ./artifacts/turntable/pixel_gate_jobs.json

# PowerShell equivalent:
# Get-Content -Raw ./artifacts/turntable/pixel_gate_jobs.json | u3d-pixel-gate --batch-stdin

# 2. Build a lossless multi-angle comparison grid on a checkerboard alpha backdrop
u3d-board grid \
  --inputs ./artifacts/turntable/turntable_yaw_000.png,./artifacts/turntable/turntable_yaw_045.png,./artifacts/turntable/turntable_yaw_090.png,./artifacts/turntable/turntable_yaw_180.png,./artifacts/turntable/turntable_yaw_270.png \
  --labels "0 deg,45 deg,90 deg,180 deg,270 deg" \
  --cols 3 \
  --bg checker \
  --out ./artifacts/turntable/turntable_board.png

# 3. Extract a 1:1 nearest-neighbor zoomed ROI crop for alpha-edge inspection
u3d-board crop \
  --input ./artifacts/turntable/turntable_yaw_000.png \
  --box 320,160,200,200 \
  --scale 3 \
  --out ./artifacts/turntable/edge_roi_zoom.png
```
