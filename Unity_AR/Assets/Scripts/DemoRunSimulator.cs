// DemoRunSimulator.cs
// Feeds AyatlaRunMirror with SIMULATED run data so the AR object can be shown and tested
// without AYATLA running (Tier 1). The HUD clearly says "DEMO (simulated)".
// It is NOT experimental data and must never be used as results.
using System.Collections.Generic;
using UnityEngine;

namespace Ayatla.AR
{
    public class DemoRunSimulator : MonoBehaviour
    {
        public AyatlaRunMirror mirror;
        public AyatlaHubClient client;
        [Tooltip("Run the simulation even if AYATLA is connected (otherwise it pauses while live data arrives).")]
        public bool alwaysSimulate = false;
        [Tooltip("Show the simulated demo while no live AYATLA run is arriving. UNTICK for the live demonstration.")]
        public bool simulateWhenIdle = true;

        readonly List<ObjInfo> _objs = new List<ObjInfo>();
        float _t, _nextRow = 0.5f, _nextAction = 1.5f, _jumpT = -1f, _slideT = -1f;
        int _lane = 1; float _laneX = 1f, _dist; int _score, _coins;
        readonly System.Random _rng = new System.Random(7);
        const float Speed = 14f;

        void Update()
        {
            bool live = client != null && client.SecondsSinceRunState < 1.5f;
            bool active = alwaysSimulate || (simulateWhenIdle && !live);
            if (mirror != null) mirror.IsSimulated = active;
            if (!active || mirror == null) return;

            float dt = Time.deltaTime; _t += dt;
            _dist += Speed * dt; _score = (int)_dist;
            foreach (var o in _objs) o.z -= Speed * dt;
            _objs.RemoveAll(o => o.z < -3f);

            if (_t >= _nextRow)
            {
                _nextRow = _t + 1.6f;
                int lane = _rng.Next(3);
                string[] types = { "barrier", "overhead", "block" };
                _objs.Add(new ObjInfo { k = "obstacle", t = types[_rng.Next(3)], lane = lane, z = 45f });
                int cl = _rng.Next(3);
                for (int i = 0; i < 4; i++) _objs.Add(new ObjInfo { k = "coin", lane = cl, z = 50f + i * 1.7f });
            }
            if (_t >= _nextAction)                       // scripted "player"
            {
                _nextAction = _t + 1.4f;
                int a = _rng.Next(3);
                if (a == 0) _jumpT = 0f;
                else if (a == 1) _slideT = 0f;
                else _lane = Mathf.Clamp(_lane + (_rng.Next(2) == 0 ? -1 : 1), 0, 2);
            }
            _laneX = Mathf.MoveTowards(_laneX, _lane, dt / 0.14f);
            float h = 0f;
            if (_jumpT >= 0f) { _jumpT += dt; h = Mathf.Sin(Mathf.PI * Mathf.Min(1f, _jumpT / 0.75f)); if (_jumpT > 0.75f) _jumpT = -1f; }
            bool sliding = false;
            if (_slideT >= 0f) { _slideT += dt; sliding = true; if (_slideT > 0.7f) _slideT = -1f; }
            foreach (var o in _objs) if (o.k == "coin" && o.lane == _lane && Mathf.Abs(o.z) < 0.9f) { _coins++; o.z = -99f; }

            mirror.Apply(new RunData
            {
                lanes = 3, lane = _lane, lane_x = _laneX, height = h, sliding = sliding,
                score = _score, coins = _coins, dist = _dist, speed = Speed, over = false, grace = false,
                objs = _objs.ToArray()
            });
        }
    }
}
