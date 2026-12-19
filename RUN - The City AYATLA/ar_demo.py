"""
ar_demo.py - start AYATLA WITHOUT the webcam so Unity can use the camera for AR.

    python ar_demo.py          (or double-click AR_Demo.bat)

Starts hub.py and game.py --keys, then stands in for the vision process just
enough to skip calibration and start a run.  Play with the keyboard:
    J = jump    S = squat/slide    LEFT / RIGHT = change lane
Console:  press ENTER = (re)start a run,  q + ENTER = quit everything.
The Unity AR companion connects to the hub as role "ar" and mirrors the run.
Only the standard library is used.
"""
import os
import socket
import subprocess
import sys
import time

from common import HOST, PORT, send_msg

BASE = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(BASE, ".venv", "Scripts" if os.name == "nt" else "bin",
                    "python.exe" if os.name == "nt" else "python")
PY = VENV if os.path.exists(VENV) else sys.executable


def wait_for_hub(timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        try:
            socket.create_connection((HOST, PORT), timeout=0.5).close()
            return True
        except OSError:
            time.sleep(0.3)
    return False


def main():
    try:
        socket.create_connection((HOST, PORT), timeout=0.5).close()
        print(f"Something already listens on {HOST}:{PORT} - close AYATLA.bat / old hub first.")
        return
    except OSError:
        pass
    hub = subprocess.Popen([PY, "-u", os.path.join(BASE, "hub.py")], cwd=BASE)
    procs = [hub]
    try:
        if not wait_for_hub():
            print("Hub did not start."); return
        procs.append(subprocess.Popen([PY, "-u", os.path.join(BASE, "game.py"), "--keys"], cwd=BASE))
        time.sleep(3)                                   # let the game connect
        s = socket.create_connection((HOST, PORT), timeout=2)
        send_msg(s, {"type": "hello", "role": "vision"})   # stands in for vision
        send_msg(s, {"type": "mode", "value": "guest"})
        send_msg(s, {"type": "calibration", "camera": True, "body": True, "hands": True,
                     "progress": 1.0, "seconds_left": 0.0, "done": True})
        print(__doc__)
        while True:
            line = input("ENTER = start run, q = quit > ").strip().lower()
            if line == "q":
                break
            send_msg(s, {"type": "context", "value": "PLAYING"})
            time.sleep(0.2)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()
