// AyatlaRunMirror.cs
// Builds a small blocky "city track" out of Unity primitives (no assets needed) and shows the
// live AYATLA run on it: runner lane / jump / slide, obstacles, coins, score.
// Put this on an empty GameObject that is a CHILD of the AR target (Vuforia Image Target).
using UnityEngine;

namespace Ayatla.AR
{
    public class AyatlaRunMirror : MonoBehaviour
    {
        [Header("Source of data")]
        public AyatlaHubClient client;                 // leave empty to show simulated data only

        [Header("Size and orientation on the marker")]
        [Tooltip("Scales the whole city. Too big / too small on your printed marker? Change this first.")]
        public float boardScale = 0.012f;
        public float laneSpacing = 1.6f;               // in game units, before boardScale
        public float visibleDepth = 45f;               // how far ahead (game metres) the track is drawn
        public bool mirrorLeftRight = false;           // tick if left/right looks swapped for your marker
        public float rotateYDegrees = 0f;              // rotate the city on the marker (0, 90, 180, 270)

        [Header("Look")]
        public Color runnerColor = new Color(1f, 0.48f, 0.72f);
        public Color roadColor = new Color(0.10f, 0.11f, 0.16f);

        public bool IsSimulated { get; set; }          // set by DemoRunSimulator so the HUD is honest

        Transform _root, _runner;
        TextMesh _hud;
        Renderer _runnerRenderer;
        readonly System.Collections.Generic.List<Transform> _pool = new System.Collections.Generic.List<Transform>();
        RunData _d;                                    // latest data
        float _age;                                    // seconds since _d arrived (for smoothing)
        float _laneX = 1f;

        void Awake()
        {
            _root = new GameObject("AYATLA_City").transform;
            _root.SetParent(transform, false);
            BuildStatic();
            _runner = Cube("Runner", _root, runnerColor).transform;
            _runnerRenderer = _runner.GetComponent<Renderer>();
            _hud = MakeText("HUD", _root, 0.5f);
        }

        void OnEnable() { if (client != null) client.RunStateReceived += OnRunState; }
        void OnDisable() { if (client != null) client.RunStateReceived -= OnRunState; }

        void OnRunState(RunData d) { Apply(d); }

        /// <summary>Called by the hub client or by the simulator.</summary>
        public void Apply(RunData d) { _d = d; _age = 0f; }

        // ------------------------------------------------------------------ static scenery
        void BuildStatic()
        {
            float w = 3 * laneSpacing + 1.2f;
            var road = Cube("Road", _root, roadColor);
            road.transform.localPosition = new Vector3(0, -0.15f, visibleDepth * 0.5f);
            road.transform.localScale = new Vector3(w, 0.3f, visibleDepth + 4f);
            for (int i = 0; i < 2; i++)                // lane dividers
            {
                var l = Cube("Divider" + i, _root, new Color(0.9f, 0.9f, 1f));
                l.transform.localPosition = new Vector3((i - 0.5f) * laneSpacing, 0.01f, visibleDepth * 0.5f);
                l.transform.localScale = new Vector3(0.06f, 0.02f, visibleDepth);
            }
            var rng = new System.Random(484);          // fixed seed: same skyline every time
            for (int side = -1; side <= 1; side += 2)  // skyline of the "city"
                for (float z = 1; z < visibleDepth; z += 3.2f)
                {
                    float h = 2f + (float)rng.NextDouble() * 7f;
                    var b = Cube("Building", _root, Color.Lerp(new Color(0.2f, 0.25f, 0.5f), new Color(0.5f, 0.3f, 0.6f), (float)rng.NextDouble()));
                    b.transform.localScale = new Vector3(2f, h, 2.4f);
                    b.transform.localPosition = new Vector3(side * (w * 0.5f + 1.6f), h * 0.5f - 0.3f, z);
                }
        }

        // ------------------------------------------------------------------ per frame
        void LateUpdate()
        {
            _root.localScale = Vector3.one * boardScale;
            _root.localRotation = Quaternion.Euler(0, rotateYDegrees, 0);
            _age += Time.deltaTime;
            float side = mirrorLeftRight ? -1f : 1f;

            bool live = _d != null && _age < 1.5f;
            if (!live)
            {
                string status = client != null && client.Connected ? "connected, waiting for a run..." : "waiting for AYATLA hub...";
                SetHud((IsSimulated ? "DEMO (simulated)" : "AYATLA AR") + "\n" + status);
                _runner.localPosition = new Vector3(0, 0.5f, 0);
                _runner.localScale = new Vector3(0.8f, 1f, 0.8f);
                HideAll(0);
                return;
            }

            // smooth: runner lane eases toward the latest lane_x
            _laneX = Mathf.Lerp(_laneX, _d.lane_x, 1f - Mathf.Exp(-18f * Time.deltaTime));
            float mid = (_d.lanes - 1) * 0.5f;
            float x = (_laneX - mid) * laneSpacing * side;
            float jumpY = _d.height * 2.2f;
            float sy = _d.sliding ? 0.5f : 1f;
            _runner.localScale = new Vector3(0.8f, 1f * sy, 0.8f);
            _runner.localPosition = new Vector3(x, 0.5f * sy + jumpY, 0);
            _runnerRenderer.material.color = _d.over ? Color.red : runnerColor;

            // obstacles / coins / power-ups, extrapolated between the 10 Hz updates
            float advance = _d.over ? 0f : _d.speed * _age;
            int n = 0;
            if (_d.objs != null)
                foreach (var o in _d.objs)
                {
                    float z = o.z - advance;
                    if (z < -2f || z > visibleDepth) continue;
                    var t = Slot(n++);
                    Style(t, o.k, o.t);
                    var p = t.localPosition;
                    t.localPosition = new Vector3((o.lane - mid) * laneSpacing * side, p.y, z);
                }
            HideAll(n);

            string title = IsSimulated ? "DEMO (simulated)" : "AYATLA LIVE";
            string state = _d.over ? "CRASH - GAME OVER" : _d.grace ? "GET READY" : (string.IsNullOrEmpty(_d.powerup) ? "" : _d.powerup.ToUpper());
            SetHud(title + "\nSCORE " + _d.score + "   COINS " + _d.coins + "\n" + state);
        }

        // ------------------------------------------------------------------ helpers
        Transform Slot(int i)
        {
            while (_pool.Count <= i) _pool.Add(Cube("Obj" + _pool.Count, _root, Color.white).transform);
            _pool[i].gameObject.SetActive(true);
            return _pool[i];
        }

        void HideAll(int from) { for (int i = from; i < _pool.Count; i++) _pool[i].gameObject.SetActive(false); }

        void Style(Transform t, string kind, string type)
        {
            Color c; Vector3 s; float y; Quaternion r = Quaternion.identity;
            if (kind == "coin")       { c = new Color(1f, 0.82f, 0.2f); s = new Vector3(0.45f, 0.45f, 0.12f); y = 0.9f; r = Quaternion.Euler(0, 0, 45); }
            else if (kind == "power") { c = new Color(0.3f, 0.9f, 1f);  s = new Vector3(0.7f, 0.7f, 0.7f);    y = 1.0f; r = Quaternion.Euler(30, 45, 0); }
            else if (type == "overhead") { c = new Color(0.95f, 0.55f, 0.15f); s = new Vector3(laneSpacing * 0.9f, 0.5f, 0.5f); y = 1.9f; }  // slide under
            else if (type == "barrier")  { c = new Color(0.95f, 0.25f, 0.3f);  s = new Vector3(laneSpacing * 0.9f, 0.6f, 0.5f); y = 0.3f; }  // jump over
            else                         { c = new Color(0.6f, 0.3f, 0.9f);    s = new Vector3(laneSpacing * 0.9f, 1.8f, 0.9f); y = 0.9f; }  // block: change lane
            t.localScale = s; t.localRotation = r;
            t.localPosition = new Vector3(0, y, 0);
            t.GetComponent<Renderer>().material.color = c;
        }

        static GameObject Cube(string name, Transform parent, Color color)
        {
            var g = GameObject.CreatePrimitive(PrimitiveType.Cube);
            g.name = name;
            var col = g.GetComponent<Collider>(); if (col != null) Destroy(col);
            g.transform.SetParent(parent, false);
            g.GetComponent<Renderer>().material.color = color;
            return g;
        }

        static TextMesh MakeText(string name, Transform parent, float y)
        {
            var g = new GameObject(name);
            g.transform.SetParent(parent, false);
            g.transform.localPosition = new Vector3(0, 9f, 6f);
            var tm = g.AddComponent<TextMesh>();
            tm.fontSize = 64; tm.characterSize = 0.18f; tm.anchor = TextAnchor.MiddleCenter;
            tm.alignment = TextAlignment.Center; tm.color = Color.white;
            return tm;
        }

        void SetHud(string s)
        {
            _hud.text = s;
            var cam = Camera.main;
            if (cam != null) _hud.transform.rotation = Quaternion.LookRotation(_hud.transform.position - cam.transform.position);
        }
    }
}
