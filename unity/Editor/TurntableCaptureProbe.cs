using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;

namespace DfyGraphicsLab.AgentHarness.Editor
{
    public static class TurntableCaptureProbe
    {
        private const int IsolationLayer = 30;
        private const float DefaultPitchDeg = 8f;
        private const float DefaultFovDeg = 30f;
        private const float DefaultPadding = 1.15f;

        [Serializable]
        public sealed class CaptureConfig
        {
            public string targetAsset = string.Empty;
            public string outDir = string.Empty;
            public string baselineDir = string.Empty;
            public int width = 1024;
            public int height = 1024;
            public float pitchDeg = DefaultPitchDeg;
            public float fovDeg = DefaultFovDeg;
            public float padding = DefaultPadding;
            public float[] angles = { 0f, 45f, 90f, 180f, 270f };
            public string[] forbiddenNamespaces = { "VRC.", "VRCSDK" };
        }

        [Serializable]
        public sealed class MaterialSummary
        {
            public string name;
            public string shader;
            public int render_queue;
            public string[] shader_keywords;
        }

        [Serializable]
        public sealed class AssetHealthReport
        {
            public int missing_script_count;
            public int forbidden_component_count;
            public List<string> forbidden_components = new List<string>();
            public int null_material_slot_count;
            public int error_shader_count;
            public List<MaterialSummary> materials = new List<MaterialSummary>();
            public bool passed;
        }

        [Serializable]
        public sealed class ViewCaptureRecord
        {
            public string id;
            public float yaw_deg;
            public float pitch_deg;
            public string file;
            public string path;
            public int width;
            public int height;
            public int non_transparent_pixels;
            public int opaque_pixels;
            public float non_transparent_pct;
            public bool non_blank;
        }

        [Serializable]
        public sealed class EnvironmentFingerprint
        {
            public string unity_version;
            public string color_space;
            public string render_pipeline;
            public string graphics_device_name;
            public string graphics_device_type;
            public string operating_system;
            public string captured_utc;
        }

        [Serializable]
        public sealed class TurntableManifest
        {
            public bool pass;
            public List<string> fail_reasons = new List<string>();
            public EnvironmentFingerprint environment;
            public string target_asset;
            public int width;
            public int height;
            public float fov_deg;
            public float pitch_deg;
            public float camera_distance;
            public Vector3 bounds_center;
            public Vector3 bounds_size;
            public AssetHealthReport asset_health;
            public List<ViewCaptureRecord> views = new List<ViewCaptureRecord>();
        }

        public static void RunFromCommandLine()
        {
            int exitCode = 1;
            try
            {
                CaptureConfig cfg = ParseCommandLine(Environment.GetCommandLineArgs());
                TurntableManifest manifest = Run(cfg);
                exitCode = manifest.pass ? 0 : 1;
                Debug.Log("[TurntableCaptureProbe] Completed. pass=" + manifest.pass + " views=" + manifest.views.Count);
            }
            catch (Exception ex)
            {
                Debug.LogError("[TurntableCaptureProbe] Fatal error: " + ex);
                exitCode = 1;
            }
            finally
            {
                if (Application.isBatchMode)
                {
                    EditorApplication.Exit(exitCode);
                }
            }
        }

        public static TurntableManifest Run(CaptureConfig cfg)
        {
            if (cfg == null) throw new ArgumentNullException(nameof(cfg));
            if (string.IsNullOrWhiteSpace(cfg.targetAsset)) throw new ArgumentException("Missing -u3dTargetAsset.");
            if (string.IsNullOrWhiteSpace(cfg.outDir)) throw new ArgumentException("Missing -u3dOutDir.");

            int width = Mathf.Clamp(cfg.width, 64, 4096);
            int height = Mathf.Clamp(cfg.height, 64, 4096);
            float[] angles = (cfg.angles != null && cfg.angles.Length > 0) ? cfg.angles : new[] { 0f, 45f, 90f, 180f, 270f };
            string[] forbidden = cfg.forbiddenNamespaces ?? Array.Empty<string>();

            GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(cfg.targetAsset);
            if (prefab == null) throw new FileNotFoundException("Target prefab not found at asset path: " + cfg.targetAsset);

            string outDirFull = Path.GetFullPath(cfg.outDir);
            Directory.CreateDirectory(outDirFull);

            bool prevAsync = ShaderUtil.allowAsyncCompilation;
            int prevVSync = QualitySettings.vSyncCount;
            AmbientMode prevAmbientMode = RenderSettings.ambientMode;
            Color prevAmbientLight = RenderSettings.ambientLight;
            bool prevFog = RenderSettings.fog;
            RenderTexture prevActiveRt = RenderTexture.active;

            var savedLightMasks = new List<KeyValuePair<Light, int>>();
            GameObject instance = null;
            GameObject camGo = null;
            GameObject lightGo = null;
            RenderTexture rt = null;
            Texture2D linearTex = null;
            Texture2D outTex = null;

            try
            {
                ShaderUtil.allowAsyncCompilation = false;
                QualitySettings.vSyncCount = 0;
                RenderSettings.ambientMode = AmbientMode.Flat;
                RenderSettings.ambientLight = new Color(0.45f, 0.45f, 0.45f, 1f);
                RenderSettings.fog = false;

                int layerMask = 1 << IsolationLayer;
                foreach (Light sceneLight in UnityEngine.Object.FindObjectsOfType<Light>(true))
                {
                    savedLightMasks.Add(new KeyValuePair<Light, int>(sceneLight, sceneLight.cullingMask));
                    sceneLight.cullingMask &= ~layerMask;
                }

                instance = PrefabUtility.InstantiatePrefab(prefab) as GameObject;
                if (instance == null) instance = UnityEngine.Object.Instantiate(prefab);
                instance.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
                SetLayerRecursive(instance.transform, IsolationLayer);

                AssetHealthReport health = AuditAssetHealth(instance, forbidden);
                Bounds bounds = ComputeRestPoseBounds(instance);
                float radius = Mathf.Max(0.05f, bounds.extents.magnitude);
                float aspect = (float)width / height;
                float vFovRad = Mathf.Clamp(cfg.fovDeg, 10f, 90f) * Mathf.Deg2Rad;
                float hFovRad = 2f * Mathf.Atan(Mathf.Tan(vFovRad * 0.5f) * aspect);
                float dist = Mathf.Max(radius / Mathf.Sin(vFovRad * 0.5f), radius / Mathf.Sin(hFovRad * 0.5f)) * Mathf.Max(1.02f, cfg.padding);

                lightGo = new GameObject("__U3D_ProbeKeyLight");
                lightGo.hideFlags = HideFlags.HideAndDontSave;
                lightGo.transform.rotation = Quaternion.Euler(35f, -30f, 0f);
                Light keyLight = lightGo.AddComponent<Light>();
                keyLight.type = LightType.Directional;
                keyLight.color = Color.white;
                keyLight.intensity = 1.15f;
                keyLight.shadows = LightShadows.None;
                keyLight.cullingMask = layerMask;

                camGo = new GameObject("__U3D_ProbeCamera");
                camGo.hideFlags = HideFlags.HideAndDontSave;
                Camera cam = camGo.AddComponent<Camera>();
                cam.clearFlags = CameraClearFlags.SolidColor;
                cam.backgroundColor = Color.clear;
                cam.cullingMask = layerMask;
                cam.allowHDR = false;
                cam.allowMSAA = false;
                cam.fieldOfView = Mathf.Clamp(cfg.fovDeg, 10f, 90f);
                cam.nearClipPlane = Mathf.Max(0.01f, dist - radius * 2.5f);
                cam.farClipPlane = dist + radius * 3.5f;

                var rtDesc = new RenderTextureDescriptor(width, height, GraphicsFormat.R16G16B16A16_SFloat, 24)
                {
                    msaaSamples = 1,
                    sRGB = false
                };
                rt = new RenderTexture(rtDesc);
                rt.Create();
                linearTex = new Texture2D(width, height, TextureFormat.RGBAHalf, false, true);
                outTex = new Texture2D(width, height, TextureFormat.RGBA32, false, false);

                var manifest = new TurntableManifest
                {
                    environment = CaptureEnvironment(),
                    target_asset = cfg.targetAsset,
                    width = width,
                    height = height,
                    fov_deg = cam.fieldOfView,
                    pitch_deg = cfg.pitchDeg,
                    camera_distance = dist,
                    bounds_center = bounds.center,
                    bounds_size = bounds.size,
                    asset_health = health
                };

                bool isLinear = QualitySettings.activeColorSpace == ColorSpace.Linear;
                int totalPixels = width * height;
                cam.targetTexture = rt;

                for (int i = 0; i < angles.Length; i++)
                {
                    float yaw = angles[i];
                    Quaternion orbit = Quaternion.Euler(cfg.pitchDeg, yaw, 0f);
                    cam.transform.position = bounds.center + orbit * Vector3.forward * dist;
                    cam.transform.LookAt(bounds.center, Vector3.up);
                    cam.Render();

                    RenderTexture.active = rt;
                    linearTex.ReadPixels(new Rect(0, 0, width, height), 0, 0, false);
                    linearTex.Apply(false, false);

                    Color[] src = linearTex.GetPixels();
                    Color32[] dst = new Color32[src.Length];
                    int nonTransparent = 0;
                    int opaque = 0;

                    for (int p = 0; p < src.Length; p++)
                    {
                        Color c = src[p];
                        float a = float.IsNaN(c.a) || float.IsInfinity(c.a) ? 0f : Mathf.Clamp01(c.a);
                        if (a <= 0.004f)
                        {
                            dst[p] = new Color32(0, 0, 0, 0);
                            continue;
                        }
                        float r = SanitizeChannel(c.r);
                        float g = SanitizeChannel(c.g);
                        float b = SanitizeChannel(c.b);
                        if (a < 0.999f)
                        {
                            float invA = 1f / a;
                            r = Mathf.Clamp01(r * invA);
                            g = Mathf.Clamp01(g * invA);
                            b = Mathf.Clamp01(b * invA);
                        }
                        if (isLinear)
                        {
                            r = Mathf.LinearToGammaSpace(r);
                            g = Mathf.LinearToGammaSpace(g);
                            b = Mathf.LinearToGammaSpace(b);
                        }
                        byte aByte = (byte)Mathf.RoundToInt(Mathf.Clamp01(a) * 255f);
                        dst[p] = new Color32(
                            (byte)Mathf.RoundToInt(Mathf.Clamp01(r) * 255f),
                            (byte)Mathf.RoundToInt(Mathf.Clamp01(g) * 255f),
                            (byte)Mathf.RoundToInt(Mathf.Clamp01(b) * 255f),
                            aByte);
                        if (aByte > 0) nonTransparent++;
                        if (aByte >= 250) opaque++;
                    }

                    outTex.SetPixels32(dst);
                    outTex.Apply(false, false);

                    string viewId = FormatViewId(yaw);
                    string fileName = "turntable_" + viewId + ".png";
                    string filePath = Path.Combine(outDirFull, fileName);
                    WriteAllBytesAtomic(filePath, outTex.EncodeToPNG());

                    float nonTransparentPct = totalPixels > 0 ? (100f * nonTransparent / totalPixels) : 0f;
                    bool nonBlank = nonTransparentPct >= 0.5f;
                    if (!nonBlank)
                    {
                        manifest.fail_reasons.Add("blank_frame:" + viewId + " (non_transparent_pct=" + nonTransparentPct.ToString("F3", CultureInfo.InvariantCulture) + "%)");
                    }

                    manifest.views.Add(new ViewCaptureRecord
                    {
                        id = viewId,
                        yaw_deg = yaw,
                        pitch_deg = cfg.pitchDeg,
                        file = fileName,
                        path = filePath,
                        width = width,
                        height = height,
                        non_transparent_pixels = nonTransparent,
                        opaque_pixels = opaque,
                        non_transparent_pct = nonTransparentPct,
                        non_blank = nonBlank
                    });
                }

                if (!health.passed)
                {
                    if (health.missing_script_count > 0) manifest.fail_reasons.Add("missing_scripts:" + health.missing_script_count);
                    if (health.forbidden_component_count > 0) manifest.fail_reasons.Add("forbidden_sdk_components:" + health.forbidden_component_count);
                    if (health.null_material_slot_count > 0) manifest.fail_reasons.Add("null_material_slots:" + health.null_material_slot_count);
                    if (health.error_shader_count > 0) manifest.fail_reasons.Add("internal_error_shaders:" + health.error_shader_count);
                }

                manifest.pass = manifest.fail_reasons.Count == 0;

                string manifestPath = Path.Combine(outDirFull, "turntable_manifest.json");
                WriteAllTextAtomic(manifestPath, JsonUtility.ToJson(manifest, true));

                string jobsPath = Path.Combine(outDirFull, "pixel_gate_jobs.json");
                WriteAllTextAtomic(jobsPath, BuildPixelGateJobsJson(manifest.views, cfg.baselineDir));
                return manifest;
            }
            finally
            {
                RenderTexture.active = prevActiveRt;
                if (camGo != null)
                {
                    Camera probeCam = camGo.GetComponent<Camera>();
                    if (probeCam != null) probeCam.targetTexture = null;
                }
                if (rt != null) { rt.Release(); UnityEngine.Object.DestroyImmediate(rt); }
                if (linearTex != null) UnityEngine.Object.DestroyImmediate(linearTex);
                if (outTex != null) UnityEngine.Object.DestroyImmediate(outTex);
                if (camGo != null) UnityEngine.Object.DestroyImmediate(camGo);
                if (lightGo != null) UnityEngine.Object.DestroyImmediate(lightGo);
                if (instance != null) UnityEngine.Object.DestroyImmediate(instance);

                for (int i = 0; i < savedLightMasks.Count; i++)
                {
                    if (savedLightMasks[i].Key != null) savedLightMasks[i].Key.cullingMask = savedLightMasks[i].Value;
                }
                RenderSettings.ambientMode = prevAmbientMode;
                RenderSettings.ambientLight = prevAmbientLight;
                RenderSettings.fog = prevFog;
                QualitySettings.vSyncCount = prevVSync;
                ShaderUtil.allowAsyncCompilation = prevAsync;
            }
        }

        private static AssetHealthReport AuditAssetHealth(GameObject root, string[] forbiddenPrefixes)
        {
            var report = new AssetHealthReport();
            var seenMaterials = new HashSet<Material>();

            foreach (Transform tr in root.GetComponentsInChildren<Transform>(true))
            {
                Component[] comps = tr.GetComponents<Component>();
                for (int i = 0; i < comps.Length; i++)
                {
                    Component c = comps[i];
                    if (c == null) { report.missing_script_count++; continue; }
                    Type t = c.GetType();
                    string ns = t.Namespace ?? string.Empty;
                    string fullName = t.FullName ?? t.Name;
                    for (int f = 0; f < forbiddenPrefixes.Length; f++)
                    {
                        string prefix = forbiddenPrefixes[f];
                        if (string.IsNullOrWhiteSpace(prefix)) continue;
                        if (ns.StartsWith(prefix, StringComparison.OrdinalIgnoreCase) ||
                            fullName.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                        {
                            report.forbidden_component_count++;
                            report.forbidden_components.Add(tr.name + ":" + fullName);
                            break;
                        }
                    }
                }
            }

            foreach (Renderer r in root.GetComponentsInChildren<Renderer>(true))
            {
                Material[] mats = r.sharedMaterials;
                if (mats == null) continue;
                for (int i = 0; i < mats.Length; i++)
                {
                    Material m = mats[i];
                    if (m == null) { report.null_material_slot_count++; continue; }
                    bool badShader = m.shader == null || string.Equals(m.shader.name, "Hidden/InternalErrorShader", StringComparison.Ordinal);
                    if (badShader) report.error_shader_count++;
                    if (seenMaterials.Add(m))
                    {
                        string[] kw = m.shaderKeywords ?? Array.Empty<string>();
                        Array.Sort(kw, StringComparer.Ordinal);
                        report.materials.Add(new MaterialSummary
                        {
                            name = m.name,
                            shader = m.shader != null ? m.shader.name : "<null>",
                            render_queue = m.renderQueue,
                            shader_keywords = kw
                        });
                    }
                }
            }

            report.passed = report.missing_script_count == 0
                && report.forbidden_component_count == 0
                && report.null_material_slot_count == 0
                && report.error_shader_count == 0;
            return report;
        }

        private static Bounds ComputeRestPoseBounds(GameObject root)
        {
            bool hasBounds = false;
            Bounds combined = new Bounds(Vector3.zero, Vector3.zero);
            Renderer[] renderers = root.GetComponentsInChildren<Renderer>(true);

            for (int i = 0; i < renderers.Length; i++)
            {
                Renderer r = renderers[i];
                if (r is SkinnedMeshRenderer smr && smr.sharedMesh != null)
                {
                    if (!r.enabled || !r.gameObject.activeInHierarchy) continue;
                    smr.updateWhenOffscreen = true;
                    Mesh baked = new Mesh();
                    try
                    {
                        smr.BakeMesh(baked, true);
                        Bounds lb = baked.bounds;
                        Vector3 min = lb.min;
                        Vector3 max = lb.max;
                        Quaternion rot = smr.transform.rotation;
                        Vector3 pos = smr.transform.position;
                        for (int cx = 0; cx < 2; cx++)
                            for (int cy = 0; cy < 2; cy++)
                                for (int cz = 0; cz < 2; cz++)
                                {
                                    Vector3 corner = new Vector3(cx == 0 ? min.x : max.x, cy == 0 ? min.y : max.y, cz == 0 ? min.z : max.z);
                                    Vector3 worldPt = rot * corner + pos;
                                    if (!hasBounds) { combined = new Bounds(worldPt, Vector3.zero); hasBounds = true; }
                                    else combined.Encapsulate(worldPt);
                                }
                    }
                    finally
                    {
                        UnityEngine.Object.DestroyImmediate(baked);
                    }
                }
                else
                {
                    if (!r.enabled || !r.gameObject.activeInHierarchy) continue;
                    if (!hasBounds) { combined = r.bounds; hasBounds = true; }
                    else combined.Encapsulate(r.bounds);
                }
            }

            return hasBounds ? combined : new Bounds(Vector3.up, Vector3.one);
        }

        private static CaptureConfig ParseCommandLine(string[] args)
        {
            var cfg = new CaptureConfig();
            for (int i = 0; i < args.Length - 1; i++)
            {
                string key = args[i];
                string val = args[i + 1];
                if (key == "-u3dTargetAsset") cfg.targetAsset = val;
                else if (key == "-u3dOutDir") cfg.outDir = val;
                else if (key == "-u3dBaselineDir") cfg.baselineDir = val;
                else if (key == "-u3dWidth" && int.TryParse(val, NumberStyles.Integer, CultureInfo.InvariantCulture, out int w)) cfg.width = w;
                else if (key == "-u3dHeight" && int.TryParse(val, NumberStyles.Integer, CultureInfo.InvariantCulture, out int h)) cfg.height = h;
                else if (key == "-u3dPitch" && float.TryParse(val, NumberStyles.Float, CultureInfo.InvariantCulture, out float p)) cfg.pitchDeg = p;
                else if (key == "-u3dFov" && float.TryParse(val, NumberStyles.Float, CultureInfo.InvariantCulture, out float f)) cfg.fovDeg = f;
                else if (key == "-u3dPadding" && float.TryParse(val, NumberStyles.Float, CultureInfo.InvariantCulture, out float pad)) cfg.padding = pad;
                else if (key == "-u3dAngles") cfg.angles = ParseFloatCsv(val, cfg.angles);
                else if (key == "-u3dForbiddenNamespaces") cfg.forbiddenNamespaces = ParseStringCsv(val);
            }
            return cfg;
        }

        private static float[] ParseFloatCsv(string csv, float[] fallback)
        {
            string[] parts = csv.Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
            var list = new List<float>(parts.Length);
            for (int i = 0; i < parts.Length; i++)
            {
                if (float.TryParse(parts[i].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out float v)) list.Add(v);
            }
            return list.Count > 0 ? list.ToArray() : fallback;
        }

        private static string[] ParseStringCsv(string csv)
        {
            if (string.IsNullOrWhiteSpace(csv)) return Array.Empty<string>();
            string[] parts = csv.Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
            for (int i = 0; i < parts.Length; i++) parts[i] = parts[i].Trim();
            return parts;
        }

        private static string BuildPixelGateJobsJson(List<ViewCaptureRecord> views, string baselineDir)
        {
            bool hasBaselineDir = !string.IsNullOrWhiteSpace(baselineDir);
            string baseFull = hasBaselineDir ? Path.GetFullPath(baselineDir) : string.Empty;
            var sb = new StringBuilder(512);
            sb.AppendLine("{");
            sb.AppendLine("  \"defaults\": {");
            sb.AppendLine("    \"min_non_blank_pct\": 0.5,");
            sb.AppendLine("    \"min_uniform_std\": 1.5,");
            sb.AppendLine("    \"dark_luma_threshold\": 28.0,");
            sb.AppendLine("    \"max_halo_ratio\": 0.25");
            sb.AppendLine("  },");
            sb.AppendLine("  \"jobs\": [");
            for (int i = 0; i < views.Count; i++)
            {
                ViewCaptureRecord v = views[i];
                string basePath = hasBaselineDir ? Path.Combine(baseFull, v.file) : string.Empty;
                bool includeBase = hasBaselineDir && File.Exists(basePath);
                sb.Append("    { \"id\": \"").Append(EscapeJson(v.id))
                  .Append("\", \"candidate\": \"").Append(EscapeJson(v.path)).Append("\"");
                if (includeBase) sb.Append(", \"baseline\": \"").Append(EscapeJson(basePath)).Append("\"");
                sb.AppendLine(i + 1 < views.Count ? " }," : " }");
            }
            sb.AppendLine("  ]");
            sb.AppendLine("}");
            return sb.ToString();
        }

        private static EnvironmentFingerprint CaptureEnvironment()
        {
            return new EnvironmentFingerprint
            {
                unity_version = Application.unityVersion,
                color_space = QualitySettings.activeColorSpace.ToString(),
                render_pipeline = GraphicsSettings.currentRenderPipeline == null ? "BuiltIn" : GraphicsSettings.currentRenderPipeline.GetType().Name,
                graphics_device_name = SystemInfo.graphicsDeviceName,
                graphics_device_type = SystemInfo.graphicsDeviceType.ToString(),
                operating_system = SystemInfo.operatingSystem,
                captured_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture)
            };
        }

        private static void SetLayerRecursive(Transform tr, int layer)
        {
            tr.gameObject.layer = layer;
            for (int i = 0; i < tr.childCount; i++) SetLayerRecursive(tr.GetChild(i), layer);
        }

        private static float SanitizeChannel(float v) => (float.IsNaN(v) || float.IsInfinity(v)) ? 0f : Mathf.Clamp01(v);

        private static string FormatViewId(float yaw)
        {
            float norm = ((yaw % 360f) + 360f) % 360f;
            return "yaw_" + Mathf.RoundToInt(norm).ToString("D3", CultureInfo.InvariantCulture);
        }

        private static string EscapeJson(string s) => (s ?? string.Empty)
            .Replace("\\", "\\\\")
            .Replace("\"", "\\\"")
            .Replace("\r", "\\r")
            .Replace("\n", "\\n")
            .Replace("\t", "\\t");

        private static void WriteAllTextAtomic(string destPath, string content) => WriteAllBytesAtomic(destPath, new UTF8Encoding(false).GetBytes(content));

        private static void WriteAllBytesAtomic(string destPath, byte[] bytes)
        {
            string dir = Path.GetDirectoryName(destPath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            string tmp = destPath + "." + Guid.NewGuid().ToString("N").Substring(0, 8) + ".tmp";
            try
            {
                File.WriteAllBytes(tmp, bytes);
                if (File.Exists(destPath)) File.Replace(tmp, destPath, null);
                else File.Move(tmp, destPath);
            }
            finally
            {
                if (File.Exists(tmp)) File.Delete(tmp);
            }
        }
    }
}
