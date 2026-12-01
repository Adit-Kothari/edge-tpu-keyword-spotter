"""Checks every dependency of the keyword spotter, one at a time.

Run from the repo folder:  python check_setup.py
Each step prints OK or tells you what to fix. Stops at the first failure.
"""
import platform
import sys
import time

def step(name):
  print("\n[%s]" % name)

step("1. Python version")
print(sys.version)
if not ((3, 6) <= sys.version_info[:2] <= (3, 9)):
  sys.exit("FAIL: Coral's Windows tflite_runtime/pycoral wheels need Python "
           "3.6-3.9. Create a Python 3.9 env (see the instructions).")
print("OK")

step("2. NumPy")
import numpy as np
print("numpy", np.__version__)
if int(np.__version__.split(".")[0]) >= 2:
  sys.exit("FAIL: tflite_runtime 2.5 was built for NumPy 1.x. "
           "Run: pip install \"numpy<2\"")
print("OK")

step("3. tflite_runtime")
try:
  import tflite_runtime
  import tflite_runtime.interpreter as tflite
except ImportError as e:
  sys.exit("FAIL: %s\nRun: pip install --extra-index-url "
           "https://google-coral.github.io/py-repo/ pycoral~=2.0" % e)
print("tflite_runtime", getattr(tflite_runtime, "__version__", "?"), "OK")

step("4. Edge TPU delegate + one model")
lib = {"Linux": "libedgetpu.so.1", "Darwin": "libedgetpu.1.dylib",
       "Windows": "edgetpu.dll"}[platform.system()]
try:
  delegate = tflite.load_delegate(lib)
except (ValueError, OSError) as e:
  sys.exit("FAIL: %s\nCheck: (a) Edge TPU runtime installed (install.bat), "
           "(b) USB Accelerator plugged in (USB 3 port), "
           "(c) unplug + replug it, then retry." % e)
model = "models/voice_commands_v0.7_edgetpu.tflite"
interp = tflite.Interpreter(model_path=model, experimental_delegates=[delegate])
interp.allocate_tensors()
d = interp.get_input_details()[0]
print("input", d["shape"], d["dtype"].__name__)
times = []
for i in range(21):
  t = time.perf_counter()
  interp.invoke()
  times.append((time.perf_counter() - t) * 1e3)
print("first invoke (incl. weight upload): %.2f ms" % times[0])
print("next 20 invokes: median %.2f ms, min %.2f, max %.2f"
      % (np.median(times[1:]), min(times[1:]), max(times[1:])))
# Free the interpreter before the delegate it uses. Leaving both to Python's
# exit cleanup can free them in the wrong order and crash (0xC0000005).
del interp
del delegate
print("OK")

step("5. PyAudio + microphones")
try:
  import pyaudio
except ImportError:
  sys.exit("FAIL: Run: pip install pyaudio")
pa = pyaudio.PyAudio()
found = False
for i in range(pa.get_device_count()):
  info = pa.get_device_info_by_index(i)
  if info["maxInputChannels"] < 1:
    continue
  ok = []
  for rate in (16000, 48000):
    try:
      if pa.is_format_supported(rate, input_device=i, input_channels=1,
                                input_format=pyaudio.paInt16):
        ok.append(rate)
    except ValueError:
      pass
  found = found or bool(ok)
  print("  --mic %-3d %-45s rates OK: %s" % (i, info["name"][:45], ok or "none"))
pa.terminate()
if not found:
  sys.exit("FAIL: no input device supports 16 kHz or 48 kHz mono int16.")
print("OK\n\nAll checks passed. Now run: python run_model.py")
