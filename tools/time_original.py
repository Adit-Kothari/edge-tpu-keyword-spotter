"""Times Google's ORIGINAL keyword spotter from the outside.

Google's model.py, audio_recorder.py and run_model.py are NOT edited. This
script imports them unchanged and, only in memory while it runs, wraps four
calls with a stopwatch:

  audio_recorder.AudioRecorder.get_audio        -> mic_wait_ms
  model.Uint8LogMelFeatureExtractor
        .get_next_spectrogram (minus mic wait)  -> features_ms
  model.set_input                               -> set_input_ms
  interpreter.invoke  (the Edge TPU step)       -> invoke_ms
  model.get_output                              -> output_ms

It writes the same CSV columns as the modified code's --csv option, so the
two files can be compared column by column.

Run from the `original` folder:
  python -u time_original.py --csv original1.csv --duration_s 60
"""
import argparse
import csv
import datetime
import gc
import sys
import time

import numpy as np

import audio_recorder   # Google's, unchanged
import model            # Google's, unchanged

COLUMNS = ['timestamp', 'elapsed_s', 'inference', 'backend', 'warmup',
           'mic_wait_ms', 'resample_ms', 'features_ms', 'set_input_ms',
           'invoke_ms', 'output_ms', 'compute_ms',
           'top1_label', 'top1_score', 'top2_label', 'top2_score',
           'top3_label', 'top3_score', 'negative_score',
           'heard', 'command_sent']

T = {}  # stopwatch readings for the current inference, in seconds


class StopRun(Exception):
  """Raised from the result callback when the time limit is reached."""


# ---- stopwatches wrapped around Google's functions (in memory only) ----
_orig_get_audio = audio_recorder.AudioRecorder.get_audio
def _timed_get_audio(self, num_audio_frames):
  t = time.perf_counter()
  out = _orig_get_audio(self, num_audio_frames)
  T['mic_wait'] += time.perf_counter() - t
  return out
audio_recorder.AudioRecorder.get_audio = _timed_get_audio

_orig_spectrogram = model.Uint8LogMelFeatureExtractor.get_next_spectrogram
def _timed_spectrogram(self, recorder):
  T['mic_wait'] = 0.0
  t = time.perf_counter()
  out = _orig_spectrogram(self, recorder)
  T['features'] = time.perf_counter() - t - T['mic_wait']
  return out
model.Uint8LogMelFeatureExtractor.get_next_spectrogram = _timed_spectrogram

_orig_set_input = model.set_input
def _timed_set_input(interpreter, data):
  t = time.perf_counter()
  _orig_set_input(interpreter, data)
  T['set_input'] = time.perf_counter() - t
model.set_input = _timed_set_input

_orig_get_output = model.get_output
def _timed_get_output(interpreter):
  t = time.perf_counter()
  out = _orig_get_output(interpreter)
  T['output'] = time.perf_counter() - t
  return out
model.get_output = _timed_get_output


def main():
  parser = argparse.ArgumentParser()
  model.add_model_flags(parser)          # Google's own flags
  parser.add_argument("--csv", default="original.csv",
                      help="CSV file to write, one row per inference.")
  parser.add_argument("--duration_s", type=float, default=0,
                      help="Stop after this many seconds (0 = until Ctrl+C).")
  args = parser.parse_args()

  interpreter = model.make_interpreter(args.model_file)   # Google's code
  interpreter.allocate_tensors()

  # Stopwatch around the Edge TPU call on this one interpreter object.
  orig_invoke = interpreter.invoke
  def timed_invoke():
    t = time.perf_counter()
    orig_invoke()
    T['invoke'] = time.perf_counter() - t
  interpreter.invoke = timed_invoke

  f = open(args.csv, 'w', newline='', encoding='utf-8')
  writer = csv.writer(f)
  writer.writerow(COLUMNS)
  f.flush()
  state = {'n': 0, 't0': time.time()}

  def on_result(result, commands, labels):
    """Called by Google's classify_audio once per inference."""
    state['n'] += 1
    elapsed = time.time() - state['t0']
    ms = {k: T.get(k, 0.0) * 1e3 for k in
          ('mic_wait', 'features', 'set_input', 'invoke', 'output')}
    compute = ms['features'] + ms['set_input'] + ms['invoke'] + ms['output']
    top3 = np.argsort(-result)[:3]
    tops = []
    for idx in top3:
      tops += [labels[idx], '%.4f' % result[idx]]
    # Same rule as run_model.py's highlight: first top-3 label that is not
    # 'negative' and above its threshold (no commands file -> 0.5).
    heard = ''
    for idx in top3:
      label = labels[idx]
      threshold = commands[label]['conf'] if label in commands else 0.5
      if idx != 0 and result[idx] > threshold:
        heard = label
        break
    writer.writerow(
        [datetime.datetime.now().isoformat(timespec='milliseconds'),
         '%.3f' % elapsed, state['n'], 'edgetpu', int(state['n'] == 1),
         '%.3f' % ms['mic_wait'], '0.000', '%.3f' % ms['features'],
         '%.3f' % ms['set_input'], '%.3f' % ms['invoke'],
         '%.3f' % ms['output'], '%.3f' % compute]
        + tops + ['%.4f' % result[0], heard, ''])
    f.flush()
    print("[original #%4d] invoke %6.2f ms | compute %6.2f ms | heard: %s"
          % (state['n'], ms['invoke'], compute, heard or '-'))
    if args.duration_s and elapsed >= args.duration_s:
      raise StopRun()

  mic = args.mic if args.mic is None else int(args.mic)
  if args.duration_s:
    print("Recording for %g s. Speak after the first few lines appear."
          % args.duration_s)
  try:
    model.classify_audio(mic, interpreter,              # Google's code
                         labels_file="config/labels_gc2.raw.txt",
                         result_callback=on_result,
                         sample_rate_hz=int(args.sample_rate_hz),
                         num_frames_hop=int(args.num_frames_hop))
  except StopRun:
    print("Time limit of %g s reached." % args.duration_s)
  except KeyboardInterrupt:
    print("Stopped with Ctrl+C.")
  finally:
    f.close()
    print("Saved %d rows to %s" % (state['n'], args.csv))
    # Free the interpreter before the Edge TPU delegate is torn down at
    # exit (wrong order = 0xC0000005 crash and a stuck USB stick).
    del interpreter
    gc.collect()


if __name__ == "__main__":
  main()
