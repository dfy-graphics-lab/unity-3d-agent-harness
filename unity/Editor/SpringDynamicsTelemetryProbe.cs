using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;

namespace DfyGraphicsLab.AgentHarness.Editor
{
    public static class SpringDynamicsTelemetryProbe
    {
        public const float FixedDt = 1f / 60f;
        public const float DefaultSettleSpeedMmPerSec = 35f;
        public const float DefaultSettleHoldSec = 0.16f;
        public const float DefaultQuatNormTolerance = 0.02f;

        [Serializable]
        public sealed class SamplingConfig
        {
            public float dt = FixedDt;
            public int totalSteps = 180;
            public int excitationSteps = 36;
            public float settleSpeedMmPerSec = DefaultSettleSpeedMmPerSec;
            public float settleHoldSec = DefaultSettleHoldSec;
            public float quatNormTolerance = DefaultQuatNormTolerance;
            public float maxRadiusMm = 600f;
            public bool requireSettle = true;
        }

        [Serializable]
        public sealed class TickSample
        {
            public int tick;
            public float time_sec;
            public Vector3 tip_local_m;
            public float displacement_mm;
            public float max_swing_deg;
            public float tip_speed_mm_per_sec;
            public float radius_mm;
            public float max_quat_norm_error;
            public bool is_excitation;
            public bool is_stable;
        }

        [Serializable]
        public sealed class EnvironmentInfo
        {
            public string unity_version;
            public string operating_system;
            public float fixed_dt;
            public string captured_utc;
        }

        [Serializable]
        public sealed class TelemetrySummary
        {
            public int total_ticks;
            public int excitation_ticks;
            public bool settled;
            public float settle_time_sec;
            public float peak_displacement_mm;
            public float peak_swing_deg;
            public float peak_speed_mm_per_sec;
            public float peak_radius_mm;
            public float max_quat_norm_error;
            public bool nan_or_inf_detected;
            public int quat_norm_violation_count;
            public int radius_violation_count;
        }

        [Serializable]
        public sealed class TelemetryReport
        {
            public bool pass;
            public List<string> fail_reasons = new List<string>();
            public EnvironmentInfo environment;
            public SamplingConfig config;
            public TelemetrySummary summary;
            public List<TickSample> ticks = new List<TickSample>();
        }

        public static void RunSyntheticAudit()
        {
            int exitCode = 1;
            GameObject rootGo = null;
            try
            {
                string[] args = Environment.GetCommandLineArgs();
                string outPath = GetArg(args, "-u3dOutPath", "spring_dynamics_telemetry.json");
                int boneCount = Mathf.Clamp(GetIntArg(args, "-u3dBoneCount", 4), 2, 16);
                float segLen = Mathf.Clamp(GetFloatArg(args, "-u3dSegmentLength", 0.12f), 0.02f, 1.0f);
                float stiffness = Mathf.Clamp(GetFloatArg(args, "-u3dStiffness", 22f), 1f, 200f);
                float damping = Mathf.Clamp(GetFloatArg(args, "-u3dDamping", 7.5f), 0.1f, 100f);

                var cfg = new SamplingConfig
                {
                    dt = FixedDt,
                    totalSteps = Mathf.Clamp(GetIntArg(args, "-u3dSteps", 180), 30, 3600),
                    excitationSteps = Mathf.Clamp(GetIntArg(args, "-u3dExcitationSteps", 36), 1, 1800),
                    maxRadiusMm = Mathf.Clamp(GetFloatArg(args, "-u3dMaxRadiusMm", boneCount * segLen * 1000f * 1.25f), 50f, 5000f)
                };

                rootGo = new GameObject("__U3D_SyntheticSpringRoot");
                rootGo.hideFlags = HideFlags.HideAndDontSave;
                var bones = new List<Transform>(boneCount);
                Transform parent = rootGo.transform;
                for (int i = 0; i < boneCount; i++)
                {
                    var boneGo = new GameObject("Bone_" + i);
                    boneGo.hideFlags = HideFlags.HideAndDontSave;
                    boneGo.transform.SetParent(parent, false);
                    boneGo.transform.localPosition = new Vector3(0f, -segLen, 0f);
                    boneGo.transform.localRotation = Quaternion.identity;
                    bones.Add(boneGo.transform);
                    parent = boneGo.transform;
                }

                float[] angleZ = new float[boneCount];
                float[] velZ = new float[boneCount];
                float[] angleX = new float[boneCount];
                float[] velX = new float[boneCount];

                Action<int, float> stepper = (tick, dt) =>
                {
                    float t = tick * dt;
                    float driveZ = tick < cfg.excitationSteps ? 16f * Mathf.Sin(2f * Mathf.PI * 1.6f * t) : 0f;
                    float driveX = tick < cfg.excitationSteps ? 6f * Mathf.Cos(2f * Mathf.PI * 1.1f * t) : 0f;
                    for (int i = 0; i < boneCount; i++)
                    {
                        float weight = 1f - 0.12f * i;
                        float accZ = driveZ * weight - stiffness * angleZ[i] - damping * velZ[i];
                        float accX = driveX * weight - stiffness * angleX[i] - damping * velX[i];
                        velZ[i] += accZ * dt;
                        angleZ[i] += velZ[i] * dt;
                        velX[i] += accX * dt;
                        angleX[i] += velX[i] * dt;
                        bones[i].localRotation = Quaternion.Euler(angleX[i] * Mathf.Rad2Deg, 0f, angleZ[i] * Mathf.Rad2Deg);
                    }
                };

                TelemetryReport report = SampleBoneChain(rootGo.transform, bones, stepper, cfg);
                WriteReportAtomic(Path.GetFullPath(outPath), report);
                exitCode = report.pass ? 0 : 1;
                Debug.Log("[SpringDynamicsTelemetryProbe] Synthetic audit completed. pass=" + report.pass + " settled=" + report.summary.settled);
            }
            catch (Exception ex)
            {
                Debug.LogError("[SpringDynamicsTelemetryProbe] Fatal error: " + ex);
                exitCode = 1;
            }
            finally
            {
                if (rootGo != null) UnityEngine.Object.DestroyImmediate(rootGo);
                if (Application.isBatchMode) EditorApplication.Exit(exitCode);
            }
        }

        public static TelemetryReport SampleBoneChain(
            Transform rootAnchor,
            IReadOnlyList<Transform> chainBones,
            Action<int, float> stepCallback,
            SamplingConfig config = null)
        {
            if (rootAnchor == null) throw new ArgumentNullException(nameof(rootAnchor));
            if (chainBones == null || chainBones.Count == 0) throw new ArgumentException("chainBones must contain at least one bone.");
            for (int i = 0; i < chainBones.Count; i++)
            {
                if (chainBones[i] == null) throw new ArgumentException("chainBones contains a null Transform at index " + i + ".");
            }

            SamplingConfig cfg = config ?? new SamplingConfig();
            float dt = (IsFinite(cfg.dt) && cfg.dt > 1e-5f) ? cfg.dt : FixedDt;
            int totalSteps = Math.Max(1, cfg.totalSteps);
            Transform tip = chainBones[chainBones.Count - 1];

            Vector3 restTipLocal = rootAnchor.InverseTransformPoint(tip.position);
            Vector3[] restSegmentDirs = CaptureSegmentDirections(rootAnchor, chainBones);
            Vector3 prevTipLocal = restTipLocal;

            var summary = new TelemetrySummary
            {
                total_ticks = totalSteps,
                excitation_ticks = cfg.excitationSteps,
                settle_time_sec = -1f
            };
            var report = new TelemetryReport
            {
                environment = new EnvironmentInfo
                {
                    unity_version = Application.unityVersion,
                    operating_system = SystemInfo.operatingSystem,
                    fixed_dt = dt,
                    captured_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture)
                },
                config = cfg,
                summary = summary
            };

            float settleHoldAccum = 0f;
            float settleCandidateStart = -1f;

            for (int tick = 0; tick < totalSteps; tick++)
            {
                stepCallback?.Invoke(tick, dt);

                float timeSec = tick * dt;
                bool isExcitation = tick < cfg.excitationSteps;
                bool tickHasNaN = !IsFinite(rootAnchor.position) || !IsFinite(rootAnchor.rotation);
                float tickMaxQuatErr = ComputeQuatNormError(rootAnchor.rotation);
                if (!IsFinite(tickMaxQuatErr)) { tickHasNaN = true; tickMaxQuatErr = 0f; }

                for (int b = 0; b < chainBones.Count; b++)
                {
                    Transform bone = chainBones[b];
                    if (bone == null) { tickHasNaN = true; continue; }
                    if (!IsFinite(bone.position) || !IsFinite(bone.rotation)) tickHasNaN = true;
                    float qErr = ComputeQuatNormError(bone.rotation);
                    if (float.IsNaN(qErr) || float.IsInfinity(qErr)) tickHasNaN = true;
                    else if (qErr > tickMaxQuatErr) tickMaxQuatErr = qErr;
                }

                Vector3 tipLocal = (!tickHasNaN && tip != null) ? rootAnchor.InverseTransformPoint(tip.position) : Vector3.zero;
                if (tip == null || !IsFinite(tipLocal)) tickHasNaN = true;

                float dispMm = tickHasNaN ? float.PositiveInfinity : Vector3.Distance(tipLocal, restTipLocal) * 1000f;
                float radiusMm = tickHasNaN ? float.PositiveInfinity : tipLocal.magnitude * 1000f;
                float speedMmPerSec = tickHasNaN ? float.PositiveInfinity : (Vector3.Distance(tipLocal, prevTipLocal) / dt) * 1000f;
                float maxSwingDeg = tickHasNaN ? float.PositiveInfinity : ComputeMaxSwingDeg(rootAnchor, chainBones, restSegmentDirs);
                if (!tickHasNaN && (!IsFinite(dispMm) || !IsFinite(radiusMm) || !IsFinite(speedMmPerSec) || !IsFinite(maxSwingDeg)))
                {
                    tickHasNaN = true;
                }

                bool quatViolation = tickHasNaN || tickMaxQuatErr >= cfg.quatNormTolerance;
                bool radiusViolation = tickHasNaN || radiusMm > cfg.maxRadiusMm;
                bool tickStable = !tickHasNaN && !quatViolation && !radiusViolation;

                if (tickHasNaN) summary.nan_or_inf_detected = true;
                if (quatViolation) summary.quat_norm_violation_count++;
                if (radiusViolation) summary.radius_violation_count++;

                if (!tickHasNaN)
                {
                    if (dispMm > summary.peak_displacement_mm) summary.peak_displacement_mm = dispMm;
                    if (maxSwingDeg > summary.peak_swing_deg) summary.peak_swing_deg = maxSwingDeg;
                    if (speedMmPerSec > summary.peak_speed_mm_per_sec) summary.peak_speed_mm_per_sec = speedMmPerSec;
                    if (radiusMm > summary.peak_radius_mm) summary.peak_radius_mm = radiusMm;
                    if (tickMaxQuatErr > summary.max_quat_norm_error) summary.max_quat_norm_error = tickMaxQuatErr;

                    if (!isExcitation && !summary.settled)
                    {
                        if (speedMmPerSec < cfg.settleSpeedMmPerSec)
                        {
                            if (settleCandidateStart < 0f) settleCandidateStart = timeSec;
                            settleHoldAccum += dt;
                            if (settleHoldAccum + 1e-5f >= cfg.settleHoldSec)
                            {
                                summary.settled = true;
                                summary.settle_time_sec = settleCandidateStart;
                            }
                        }
                        else
                        {
                            settleCandidateStart = -1f;
                            settleHoldAccum = 0f;
                        }
                    }
                    prevTipLocal = tipLocal;
                }
                else
                {
                    settleCandidateStart = -1f;
                    settleHoldAccum = 0f;
                }

                report.ticks.Add(new TickSample
                {
                    tick = tick,
                    time_sec = timeSec,
                    tip_local_m = tickHasNaN ? Vector3.zero : tipLocal,
                    displacement_mm = tickHasNaN ? -1f : dispMm,
                    max_swing_deg = tickHasNaN ? -1f : maxSwingDeg,
                    tip_speed_mm_per_sec = tickHasNaN ? -1f : speedMmPerSec,
                    radius_mm = tickHasNaN ? -1f : radiusMm,
                    max_quat_norm_error = tickHasNaN ? -1f : tickMaxQuatErr,
                    is_excitation = isExcitation,
                    is_stable = tickStable
                });
            }

            if (summary.nan_or_inf_detected) report.fail_reasons.Add("nan_or_inf_detected");
            if (summary.quat_norm_violation_count > 0) report.fail_reasons.Add("quaternion_norm_drift:" + summary.quat_norm_violation_count);
            if (summary.radius_violation_count > 0) report.fail_reasons.Add("max_radius_exceeded:" + summary.radius_violation_count);
            if (cfg.requireSettle && !summary.settled)
            {
                report.fail_reasons.Add("did_not_settle_within_window (threshold<" + cfg.settleSpeedMmPerSec.ToString("F1", CultureInfo.InvariantCulture)
                    + "mm/s for >=" + cfg.settleHoldSec.ToString("F2", CultureInfo.InvariantCulture) + "s)");
            }

            report.pass = report.fail_reasons.Count == 0;
            return report;
        }

        public static void WriteReportAtomic(string destPath, TelemetryReport report)
        {
            if (string.IsNullOrWhiteSpace(destPath)) throw new ArgumentException("destPath cannot be empty.");
            string dir = Path.GetDirectoryName(destPath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            string tmp = destPath + "." + Guid.NewGuid().ToString("N").Substring(0, 8) + ".tmp";
            try
            {
                File.WriteAllText(tmp, JsonUtility.ToJson(report, true), new UTF8Encoding(false));
                if (File.Exists(destPath)) File.Replace(tmp, destPath, null);
                else File.Move(tmp, destPath);
            }
            finally
            {
                if (File.Exists(tmp)) File.Delete(tmp);
            }
        }

        private static Vector3[] CaptureSegmentDirections(Transform root, IReadOnlyList<Transform> bones)
        {
            var dirs = new Vector3[bones.Count];
            Vector3 prevLocal = Vector3.zero;
            for (int i = 0; i < bones.Count; i++)
            {
                if (bones[i] == null) continue;
                Vector3 curLocal = root.InverseTransformPoint(bones[i].position);
                Vector3 seg = curLocal - prevLocal;
                dirs[i] = seg.sqrMagnitude > 1e-10f ? seg.normalized : Vector3.down;
                prevLocal = curLocal;
            }
            return dirs;
        }

        private static float ComputeMaxSwingDeg(Transform root, IReadOnlyList<Transform> bones, Vector3[] restDirs)
        {
            float maxDeg = 0f;
            Vector3 prevLocal = Vector3.zero;
            for (int i = 0; i < bones.Count; i++)
            {
                if (bones[i] == null) continue;
                Vector3 curLocal = root.InverseTransformPoint(bones[i].position);
                Vector3 seg = curLocal - prevLocal;
                if (seg.sqrMagnitude > 1e-10f)
                {
                    float deg = Vector3.Angle(restDirs[i], seg.normalized);
                    if (deg > maxDeg) maxDeg = deg;
                }
                prevLocal = curLocal;
            }
            return maxDeg;
        }

        private static float ComputeQuatNormError(Quaternion q)
        {
            float dot = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
            return Mathf.Abs(dot - 1f);
        }

        private static bool IsFinite(Vector3 v) => IsFinite(v.x) && IsFinite(v.y) && IsFinite(v.z);
        private static bool IsFinite(Quaternion q) => IsFinite(q.x) && IsFinite(q.y) && IsFinite(q.z) && IsFinite(q.w);
        private static bool IsFinite(float f) => !float.IsNaN(f) && !float.IsInfinity(f);

        private static string GetArg(string[] args, string key, string fallback)
        {
            for (int i = 0; i < args.Length - 1; i++) if (args[i] == key) return args[i + 1];
            return fallback;
        }

        private static int GetIntArg(string[] args, string key, int fallback)
        {
            string raw = GetArg(args, key, null);
            return raw != null && int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v : fallback;
        }

        private static float GetFloatArg(string[] args, string key, float fallback)
        {
            string raw = GetArg(args, key, null);
            return raw != null && float.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out float v) && IsFinite(v) ? v : fallback;
        }
    }
}
