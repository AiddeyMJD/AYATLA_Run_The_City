// AyatlaHubClient.cs
// Connects Unity to the AYATLA hub (TCP, newline-delimited JSON) as read-only role "ar"
// and hands the parsed messages to the main thread. Plain System.Net.Sockets: no packages needed.
using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

namespace Ayatla.AR
{
    [Serializable] public class ObjInfo { public string k; public string t; public int lane; public float z; }

    [Serializable]
    public class RunData
    {
        public int lanes = 3;
        public int lane;
        public float lane_x = 1f;
        public float height;
        public bool sliding;
        public int score;
        public int coins;
        public float dist;
        public float speed;
        public string powerup;
        public bool over;
        public bool grace;
        public ObjInfo[] objs = new ObjInfo[0];
    }

    // One envelope for every hub message; JsonUtility ignores fields we do not declare.
    [Serializable] public class Envelope { public string type; public string context; public RunData data; }

    public class AyatlaHubClient : MonoBehaviour
    {
        [Header("AYATLA hub (same computer: 127.0.0.1:5000)")]
        public string host = "127.0.0.1";
        public int port = 5000;

        public bool Connected { get; private set; }
        public string Context { get; private set; } = "";
        public float SecondsSinceRunState { get; private set; } = 999f;

        public event Action<RunData> RunStateReceived;

        readonly ConcurrentQueue<string> _lines = new ConcurrentQueue<string>();
        Thread _thread;
        volatile bool _stop;
        TcpClient _client;

        void OnEnable()
        {
            _stop = false;
            _thread = new Thread(NetLoop) { IsBackground = true, Name = "AyatlaHubClient" };
            _thread.Start();
        }

        void OnDisable()
        {
            _stop = true;
            try { _client?.Close(); } catch { }
            if (_thread != null && _thread.IsAlive) _thread.Join(500);
        }

        void NetLoop()
        {
            while (!_stop)
            {
                try
                {
                    _client = new TcpClient();
                    _client.Connect(host, port);
                    var stream = _client.GetStream();
                    var hello = Encoding.UTF8.GetBytes("{\"type\":\"hello\",\"role\":\"ar\"}\n");
                    stream.Write(hello, 0, hello.Length);
                    Connected = true;
                    using (var reader = new StreamReader(stream, new UTF8Encoding(false)))
                    {
                        string line;
                        while (!_stop && (line = reader.ReadLine()) != null)
                            if (line.Length > 0) _lines.Enqueue(line);
                    }
                }
                catch (Exception) { /* hub not running yet, or closed: retry below */ }
                finally
                {
                    Connected = false;
                    try { _client?.Close(); } catch { }
                }
                for (int i = 0; i < 20 && !_stop; i++) Thread.Sleep(100);   // retry every 2 s
            }
        }

        void Update()
        {
            SecondsSinceRunState += Time.deltaTime;
            while (_lines.TryDequeue(out var line))
            {
                Envelope env;
                try { env = JsonUtility.FromJson<Envelope>(line); }
                catch (Exception) { continue; }
                if (env == null) continue;
                if (env.type == "state" && !string.IsNullOrEmpty(env.context)) Context = env.context;
                else if (env.type == "run_state" && env.data != null)
                {
                    SecondsSinceRunState = 0f;
                    RunStateReceived?.Invoke(env.data);
                }
            }
        }
    }
}
