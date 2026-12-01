# Copyright 2019 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# MODIFIED: per-stage latency instrumentation, CPU / Edge TPU / alternating
# back-ends, op-placement report, and a fix for a labels[-1] false trigger.
# Every change is marked with "# [CHANGED]" or "# [NEW]".

"""Keyword spotter model."""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import collections   # [NEW] rolling windows for latency statistics
import csv           # [NEW] per-inference CSV log
import datetime      # [NEW] wall-clock timestamps in the CSV
import logging
import sys
import time          # [NEW] time.perf_counter() for high-resolution timing
import audio_recorder
import mel_features
import numpy as np
import queue
import tflite_runtime.interpreter as tflite
import platform

EDGETPU_SHARED_LIB = {
    'Linux': 'libedgetpu.so.1',
    'Darwin': 'libedgetpu.1.dylib',
    'Windows': 'edgetpu.dll'
}[platform.system()]

q = queue.Queue()

logging.basicConfig(
    stream=sys.stdout,
    format="%(levelname)-8s %(asctime)-15s %(name)s %(message)s")
audio_recorder.logger.setLevel(logging.ERROR)
logger = logging.getLogger(__name__)
logger.setLevel(logging.ERROR)


def get_queue():
  return q


class Uint8LogMelFeatureExtractor(object):
  """Provide uint8 log mel spectrogram slices from an AudioRecorder object.

  This class provides one public method, get_next_spectrogram(), which gets
  a specified number of spectral slices from an AudioRecorder.
  """

  def __init__(self, num_frames_hop=33):
    self.spectrogram_window_length_seconds = 0.025
    self.spectrogram_hop_length_seconds = 0.010
    self.num_mel_bins = 32
    self.frame_length_spectra = 198
    if self.frame_length_spectra % num_frames_hop:
        raise ValueError('Invalid num_frames_hop value (%d), '
                         'must devide %d' % (num_frames_hop,
                                             self.frame_length_spectra))
    self.frame_hop_spectra = num_frames_hop
    self._norm_factor = 3
    # [NEW] Timings of the most recent get_next_spectrogram() call, in seconds.
    # audio_wait = time blocked waiting for the microphone (NOT compute).
    # features   = CPU time for log-mel + normalisation + uint8 conversion.
    self.last_audio_wait_s = 0.0
    self.last_features_s = 0.0
    self._clear_buffers()

  def _clear_buffers(self):
    self._audio_buffer = np.array([], dtype=np.int16).reshape(0, 1)
    self._spectrogram = np.zeros((self.frame_length_spectra, self.num_mel_bins),
                                 dtype=np.float32)

  def _spectrogram_underlap_samples(self, audio_sample_rate_hz):
    return int((self.spectrogram_window_length_seconds -
                self.spectrogram_hop_length_seconds) * audio_sample_rate_hz)

  def _frame_duration_seconds(self, num_spectra):
    return (self.spectrogram_window_length_seconds +
            (num_spectra - 1) * self.spectrogram_hop_length_seconds)

  def _compute_spectrogram(self, audio_samples, audio_sample_rate_hz):
    """Compute log-mel spectrogram and scale it to uint8."""
    samples = audio_samples.flatten() / float(2**15)
    spectrogram = 30 * (
        mel_features.log_mel_spectrogram(
            samples,
            audio_sample_rate_hz,
            log_offset=0.001,
            window_length_secs=self.spectrogram_window_length_seconds,
            hop_length_secs=self.spectrogram_hop_length_seconds,
            num_mel_bins=self.num_mel_bins,
            lower_edge_hertz=60,
            upper_edge_hertz=3800) - np.log(1e-3))
    return spectrogram

  def _get_next_spectra(self, recorder, num_spectra):
    """Returns the next spectrogram.

    Compute num_spectra spectrogram samples from an AudioRecorder.
    Blocks until num_spectra spectrogram slices are available.

    Args:
      recorder: an AudioRecorder object from which to get raw audio samples.
      num_spectra: the number of spectrogram slices to return.

    Returns:
      num_spectra spectrogram slices computed from the samples.
    """
    required_audio_duration_seconds = self._frame_duration_seconds(num_spectra)
    logger.info("required_audio_duration_seconds %f",
                required_audio_duration_seconds)
    required_num_samples = int(
        np.ceil(required_audio_duration_seconds *
                recorder.audio_sample_rate_hz))
    logger.info("required_num_samples %d, %s", required_num_samples,
                str(self._audio_buffer.shape))
    # [CHANGED] get_audio() is pulled out of the concatenate() call so that
    # the blocking wait for the microphone can be timed separately.
    t_wait = time.perf_counter()
    new_audio = recorder.get_audio(
        required_num_samples - len(self._audio_buffer))[0]
    self.last_audio_wait_s = time.perf_counter() - t_wait
    audio_samples = np.concatenate((self._audio_buffer, new_audio))
    self._audio_buffer = audio_samples[
        required_num_samples -
        self._spectrogram_underlap_samples(recorder.audio_sample_rate_hz):]
    spectrogram = self._compute_spectrogram(
        audio_samples[:required_num_samples], recorder.audio_sample_rate_hz)
    assert len(spectrogram) == num_spectra
    return spectrogram

  def get_next_spectrogram(self, recorder):
    """Get the most recent spectrogram frame.

    Blocks until the frame is available.

    Args:
      recorder: an AudioRecorder instance which provides the audio samples.

    Returns:
      The next spectrogram frame as a uint8 numpy array.
    """
    t_start = time.perf_counter()   # [NEW]
    assert recorder.is_active
    logger.info("self._spectrogram shape %s", str(self._spectrogram.shape))
    self._spectrogram[:-self.frame_hop_spectra] = (
        self._spectrogram[self.frame_hop_spectra:])
    self._spectrogram[-self.frame_hop_spectra:] = (
        self._get_next_spectra(recorder, self.frame_hop_spectra))
    # Return a copy of the internal state that's safe to persist and won't
    # change the next time we call this function.
    logger.info("self._spectrogram shape %s", str(self._spectrogram.shape))
    spectrogram = self._spectrogram.copy()
    spectrogram -= np.mean(spectrogram, axis=0)
    if self._norm_factor:
      spectrogram /= self._norm_factor * np.std(spectrogram, axis=0)
      spectrogram += 1
      spectrogram *= 127.5
    out = np.maximum(0, np.minimum(255, spectrogram)).astype(np.uint8)
    # [NEW] total time minus microphone wait = pure CPU feature-extraction time
    self.last_features_s = (time.perf_counter() - t_start
                            - self.last_audio_wait_s)
    return out


# [NEW] ---------------------------------------------------------------------
# 48 kHz -> 16 kHz conversion.
#
# The stock audio_recorder.AudioRecorder does `audio[::3]` (keep every 3rd
# sample) with NO anti-aliasing filter. Any energy between 8 and 24 kHz then
# folds ("aliases") into 0-8 kHz. Example: a 14 kHz whine shows up as a fake
# 2 kHz tone (16 - 14 = 2), right inside the 60-3800 Hz band the mel
# features use. It also restarts the [::3] pattern on every get_audio() call;
# 512-sample chunks are not a multiple of 3, so sample spacing jumps a little
# at every call boundary.
#
# StreamingDownsampler fixes both problems:
#   1. a low-pass FIR filter is applied BEFORE dropping samples, and
#   2. filter history and the decimation phase carry over between calls, so
#      chunked processing gives exactly the same output as one long signal.
# ---------------------------------------------------------------------------
def design_lowpass_fir(num_taps, cutoff_hz, sample_rate_hz):
  """Windowed-sinc low-pass FIR (Blackman window), DC gain = 1.

  h[n] = 2*fc * sinc(2*fc*(n - (N-1)/2)) * blackman[n],  fc = cutoff/fs
  The sinc is the ideal low-pass impulse response; the window tapers it to a
  finite length (Blackman gives roughly 74 dB stopband attenuation).
  """
  if num_taps % 2 == 0:
    raise ValueError("num_taps must be odd (symmetric, integer delay).")
  fc = float(cutoff_hz) / sample_rate_hz
  n = np.arange(num_taps) - (num_taps - 1) / 2.0
  h = 2 * fc * np.sinc(2 * fc * n) * np.blackman(num_taps)
  return h / h.sum()


class StreamingDownsampler(object):
  """Integer-factor downsampler that keeps its state across chunks.

  methods:
    'decimate' : keep every factor-th sample, no filter (same maths as the
                 stock recorder, but with continuous phase). For comparison.
    'boxcar'   : average each group of `factor` samples (weak low-pass).
    'fir'      : windowed-sinc low-pass, then keep every factor-th sample.
  """

  def __init__(self, factor, sample_rate_hz, method='fir', num_taps=31):
    self.factor = factor
    self.method = method
    if method == 'decimate':
      self.h = np.array([1.0])
    elif method == 'boxcar':
      self.h = np.ones(factor) / factor
    elif method == 'fir':
      # Cutoff at the NEW Nyquist frequency (8 kHz for 48k -> 16k).
      self.h = design_lowpass_fir(num_taps, sample_rate_hz / (2.0 * factor),
                                  sample_rate_hz)
    else:
      raise ValueError("Unknown resample method: %s" % method)
    self._hist = np.zeros(len(self.h) - 1)  # last N-1 input samples
    self._phase = 0  # index in the next block of the next sample to keep

  def process(self, x):
    """x: 1-D raw samples. Returns the downsampled 1-D float array."""
    x = np.asarray(x, dtype=np.float64).ravel()
    padded = np.concatenate((self._hist, x))
    # 'valid' gives exactly len(x) outputs; y[i] is the causal filter output
    # at input sample x[i].
    y = np.convolve(padded, self.h, mode='valid') if len(self.h) > 1 else x
    out = y[self._phase::self.factor]
    # Where the next kept sample falls, relative to the start of the next block.
    self._phase = self._phase + self.factor * len(out) - len(x)
    if len(self.h) > 1:
      self._hist = padded[len(padded) - (len(self.h) - 1):]
    return out


class DownsamplingRecorder(object):
  """Wraps an AudioRecorder opened at the raw rate with downsample_factor=1
  and does the downsampling itself. It has the same interface the feature
  extractor uses: audio_sample_rate_hz, is_active, get_audio(), `with`."""

  def __init__(self, raw_recorder, factor, method='fir', num_taps=31):
    self._raw = raw_recorder
    self._factor = factor
    self.audio_sample_rate_hz = raw_recorder.audio_sample_rate_hz // factor
    self._ds = StreamingDownsampler(factor, raw_recorder.audio_sample_rate_hz,
                                    method=method, num_taps=num_taps)
    self.last_resample_s = 0.0  # CPU time of the last resampling step

  @property
  def is_active(self):
    return self._raw.is_active

  def __enter__(self):
    self._raw.__enter__()
    return self

  def __exit__(self, *exc):
    return self._raw.__exit__(*exc)

  def get_audio(self, num_audio_frames):
    # Ask for factor x as many raw samples. The raw recorder rounds up to
    # whole 512-sample chunks, so this always yields >= num_audio_frames
    # output samples, which is what the feature extractor needs.
    raw = self._raw.get_audio(num_audio_frames * self._factor)
    t = time.perf_counter()
    out = self._ds.process(raw[0])
    self.last_resample_s = time.perf_counter() - t
    return (out.reshape(-1, 1),) + tuple(raw[1:])


def read_labels(filename):
  # The labels file can be made something like this.
  # [CHANGED] use `with` so the file handle is closed.
  with open(filename, "r") as f:
    lines = f.readlines()
  return ['negative'] + [l.rstrip() for l in lines]


def read_commands(filename):
  # commands should consist of a label, a command and a confidence.
  commands = {}
  with open(filename, "r") as f:   # [CHANGED] close the file handle
    lines = f.readlines()
  for command, key, confidence in [l.rstrip().split(',') for l in lines]:
    commands[command] = { 'key': key, 'conf': 0.4}
    if confidence and 0 <= float(confidence) <= 1:
      commands[command]['conf'] = float(confidence)
  return commands


def get_output(interpreter):
    """Returns entire output, threshold is applied later."""
    return output_tensor(interpreter, 0)

def output_tensor(interpreter, i):
    """Returns dequantized output tensor if quantized before."""
    output_details = interpreter.get_output_details()[i]
    output_data = np.squeeze(interpreter.tensor(output_details['index'])())
    if 'quantization' not in output_details:
        return output_data
    scale, zero_point = output_details['quantization']
    if scale == 0:
        return output_data - zero_point
    return scale * (output_data - zero_point)


def input_tensor(interpreter):
    """Returns the input tensor view as numpy array."""
    tensor_index = interpreter.get_input_details()[0]['index']
    return interpreter.tensor(tensor_index)()[0]


def set_input(interpreter, data):
    """Copies data to input tensor."""
    interpreter_shape = interpreter.get_input_details()[0]['shape']
    input_tensor(interpreter)[:,:] = np.reshape(data, interpreter_shape[1:3])


# [CHANGED] `device` chooses where the model runs; `num_threads` sets the
# number of CPU threads TFLite may use for ops that run on the CPU.
def make_interpreter(model_file, device='edgetpu', num_threads=None):
    """Builds a TFLite interpreter.

    Args:
      model_file: path to the .tflite file. For device='edgetpu' an optional
        '@<id>' suffix selects a TPU, e.g. 'model_edgetpu.tflite@usb:0'.
      device: 'edgetpu' -> attach the Edge TPU delegate (needs a model that
        went through edgetpu_compiler). 'cpu' -> no delegate; needs the plain
        quantized model (the file BEFORE edgetpu_compiler), because a
        compiled model's 'edgetpu-custom-op' cannot run on a CPU.
      num_threads: CPU threads for TFLite's CPU kernels. None = TFLite's own
        default, i.e. exactly what the original code did.
    """
    model_file, *device_id = model_file.split('@')
    if device == 'cpu':
        return tflite.Interpreter(model_path=model_file,
                                  num_threads=num_threads)
    return tflite.Interpreter(
      model_path=model_file,
      num_threads=num_threads,
      experimental_delegates=[
          tflite.load_delegate(EDGETPU_SHARED_LIB,
                               {'device': device_id[0]} if device_id else {})
      ])


# [NEW]
def describe_model_ops(interpreter, backend_name):
    """Prints every op in the graph and whether it runs on the CPU or Edge TPU.

    After edgetpu_compiler, every op it could map is fused into ONE op called
    'edgetpu-custom-op' (runs on the TPU). Any other op left in the graph is
    executed by the normal TFLite CPU kernels.
    """
    get_ops = getattr(interpreter, '_get_ops_details', None)
    if get_ops is None:
        print("[%s] This tflite_runtime version cannot list ops. Run "
              "'edgetpu_compiler -s <cpu_model>.tflite' to see the mapping."
              % backend_name)
        return
    try:
        ops = get_ops()
    except Exception as e:  # private API; may change between versions
        print("[%s] Could not list ops: %s" % (backend_name, e))
        return
    print("=== Op placement for backend '%s' ===" % backend_name)
    for op in ops:
        on_tpu = op['op_name'] == 'edgetpu-custom-op'
        print("  op %2d  %-28s -> %s" % (op['index'], op['op_name'],
                                          'EDGE TPU' if on_tpu else 'CPU'))


# [NEW]
def make_backends(args):
    """Builds the list of (name, interpreter) pairs selected by --device."""
    backends = []
    if args.device in ('edgetpu', 'alternate'):
        backends.append(('edgetpu', make_interpreter(
            args.model_file, 'edgetpu', args.num_threads)))
    if args.device in ('cpu', 'alternate'):
        if not args.cpu_model_file:
            raise ValueError("--device %s needs --cpu_model_file: the plain "
                             "quantized .tflite (not the *_edgetpu.tflite)."
                             % args.device)
        backends.append(('cpu', make_interpreter(
            args.cpu_model_file, 'cpu', args.num_threads)))
    for name, interp in backends:
        interp.allocate_tensors()
        if args.show_ops:
            describe_model_ops(interp, name)
    # Both models must take the same input, otherwise set_input() is wrong.
    ref = backends[0][1].get_input_details()[0]
    for name, interp in backends[1:]:
        d = interp.get_input_details()[0]
        if (list(d['shape']) != list(ref['shape'])
                or d['dtype'] != ref['dtype']):
            raise ValueError("Backend '%s' expects input %s %s but '%s' "
                             "expects %s %s." % (name, d['shape'], d['dtype'],
                                                 backends[0][0], ref['shape'],
                                                 ref['dtype']))
    return backends


# [NEW]
class LatencyTracker(object):
  """Keeps a rolling window of per-stage latencies for each backend."""

  def __init__(self, window=50, warmup=1):
    self.window = window
    # The first Edge TPU invoke() also copies the model weights over USB/PCIe
    # into the TPU's memory, so it is much slower. Keep it out of the stats.
    self.warmup = warmup
    self._hist = collections.defaultdict(
        lambda: collections.deque(maxlen=window))
    self._count = collections.Counter()

  def record(self, backend, timings):
    """Stores one inference's timings. Returns True if it was a warm-up."""
    self._count[backend] += 1
    if self._count[backend] <= self.warmup:
      return True
    for stage, seconds in timings.items():
      self._hist[(backend, stage)].append(seconds)
    return False

  def count(self, backend):
    return self._count[backend]

  def summary_ms(self, backend, stage):
    """(mean, min, max, n) in milliseconds over the rolling window."""
    d = self._hist[(backend, stage)]
    if not d:
      return None
    a = np.asarray(d) * 1e3
    return a.mean(), a.min(), a.max(), len(a)

  def format_line(self, backend, timings, warmup):
    ms = {k: v * 1e3 for k, v in timings.items()}
    compute = (ms['resample'] + ms['features'] + ms['set_input']
               + ms['invoke'] + ms['output'])
    line = ("[%-7s #%4d] mic-wait %6.1f | resample %5.2f | features %5.2f "
            "| set_input %5.2f | invoke %6.2f | output %5.2f "
            "| compute %6.2f ms"
            % (backend, self.count(backend), ms['audio_wait'],
               ms['resample'], ms['features'], ms['set_input'], ms['invoke'],
               ms['output'], compute))
    if warmup:
      return line + "   <- warm-up, not in stats"
    s = self.summary_ms(backend, 'invoke')
    if s:
      line += "   invoke avg/min/max(last %d): %.2f/%.2f/%.2f" % (
          s[3], s[0], s[1], s[2])
    return line


# [NEW]
class InferenceCsvLogger(object):
  """Writes one CSV row per inference: timings + what the model heard.

  Each row is flushed to disk immediately, so the file is complete up to the
  last inference even if the program is stopped with Ctrl+C or crashes.
  """
  COLUMNS = ['timestamp', 'elapsed_s', 'inference', 'backend', 'warmup',
             'mic_wait_ms', 'resample_ms', 'features_ms', 'set_input_ms',
             'invoke_ms', 'output_ms', 'compute_ms',
             'top1_label', 'top1_score', 'top2_label', 'top2_score',
             'top3_label', 'top3_score', 'negative_score',
             'heard', 'command_sent']

  def __init__(self, path):
    self.path = path
    self.rows = 0
    self._f = open(path, 'w', newline='', encoding='utf-8')
    self._w = csv.writer(self._f)
    self._w.writerow(self.COLUMNS)
    self._f.flush()

  def log(self, elapsed_s, inference, backend, warmup, timings, result,
          labels, commands, command_sent):
    ms = {k: v * 1e3 for k, v in timings.items()}
    compute = (ms['resample'] + ms['features'] + ms['set_input']
               + ms['invoke'] + ms['output'])
    top3 = np.argsort(-result)[:3]
    tops = []
    for idx in top3:
      tops += [labels[idx], '%.4f' % result[idx]]
    # 'heard' = the same rule run_model.py uses to highlight a word:
    # the first top-3 label that is not 'negative' and is above its threshold
    # (its confidence in the commands file, else 0.5). Empty = nothing heard.
    heard = ''
    for idx in top3:
      label = labels[idx]
      threshold = commands[label]['conf'] if label in commands else 0.5
      if idx != 0 and result[idx] > threshold:
        heard = label
        break
    self._w.writerow(
        [datetime.datetime.now().isoformat(timespec='milliseconds'),
         '%.3f' % elapsed_s, inference, backend, int(warmup),
         '%.3f' % ms['audio_wait'], '%.3f' % ms['resample'],
         '%.3f' % ms['features'], '%.3f' % ms['set_input'],
         '%.3f' % ms['invoke'], '%.3f' % ms['output'], '%.3f' % compute]
        + tops + ['%.4f' % result[0], heard, command_sent])
    self._f.flush()
    self.rows += 1

  def close(self):
    self._f.close()


def add_model_flags(parser):
  parser.add_argument(
      "--model_file",
      help="File path of TFlite model.",
      default="models/voice_commands_v0.7_edgetpu.tflite")
  parser.add_argument("--mic", default=None,
                      help="Optional: Input source microphone ID.")
  parser.add_argument(
      "--num_frames_hop",
      type=int,   # [CHANGED] parse as int, not str
      default=33,
      help="Optional: Number of frames to wait between model inference "
      "calls. Smaller numbers will reduce the latancy while increasing "
      "compute cost. Must devide 198. Defaults to 33.")
  parser.add_argument(
      "--sample_rate_hz",
      type=int,   # [CHANGED] parse as int, not str
      default=16000,
      help="Optional: Sample Rate. The model expects 16000. "
      "However you may alternative sampling rate that may or may not work."
      "If you specify 48000 it will be downsampled to 16000.")
  # ---------------- [NEW] latency-experiment flags ----------------
  parser.add_argument(
      "--device", choices=["edgetpu", "cpu", "alternate"], default="edgetpu",
      help="edgetpu: run on the Coral TPU. cpu: run the plain quantized model "
      "on the CPU. alternate: switch between the two every --switch_every "
      "inferences, so the inference time changes during one run.")
  parser.add_argument(
      "--cpu_model_file", default=None,
      help="Plain quantized .tflite (before edgetpu_compiler). Needed for "
      "--device cpu or alternate.")
  parser.add_argument(
      "--num_threads", type=int, default=None,
      help="CPU threads for TFLite CPU kernels (default: TFLite's default, "
      "same as the original code). Changes CPU inference time.")
  parser.add_argument(
      "--switch_every", type=int, default=20,
      help="With --device alternate: inferences before switching backend.")
  parser.add_argument(
      "--timing_window", type=int, default=50,
      help="How many recent inferences the avg/min/max uses.")
  parser.add_argument(
      "--no_timing", action="store_true",
      help="Do not print the per-inference latency line.")
  parser.add_argument(
      "--show_ops", action="store_true",
      help="Print each op in the model and whether it runs on CPU or TPU.")
  parser.add_argument(
      "--resample", choices=["fir", "boxcar", "decimate", "recorder"],
      default="fir",
      help="How 48 kHz audio becomes 16 kHz (only used with "
      "--sample_rate_hz 48000). fir: anti-aliased low-pass + decimate "
      "(default). boxcar: average every 3 samples. decimate: keep every 3rd "
      "sample. recorder: the original audio_recorder [::3] behaviour.")
  parser.add_argument(
      "--fir_taps", type=int, default=31,
      help="Odd number of FIR taps for --resample fir. More taps = sharper "
      "filter, more CPU.")
  parser.add_argument(
      "--csv", default=None,
      help="Save one row per inference (timings + words heard) to this CSV "
      "file, e.g. --csv run1.csv")
  parser.add_argument(
      "--duration_s", type=float, default=0,
      help="Stop automatically after this many seconds (0 = run until "
      "Ctrl+C). In the game, this also closes the game window.")

def classify_audio(audio_device_index, interpreter, labels_file,
                   commands_file=None,
                   result_callback=None, dectection_callback=None,
                   sample_rate_hz=16000,
                   negative_threshold=0.6, num_frames_hop=33,
                   backends=None, switch_every=0,           # [NEW]
                   print_timing=True, timing_window=50,     # [NEW]
                   resample_method='fir', fir_taps=31,      # [NEW]
                   csv_path=None, duration_s=0):            # [NEW]
  """Acquire audio, preprocess, and classify.

  [NEW] args:
    backends: optional list of (name, interpreter) pairs (see make_backends).
      If given, `interpreter` is ignored.
    switch_every: if > 0 and there are several backends, move to the next
      backend after this many inferences.
    print_timing: print one latency line per inference.
    timing_window: number of recent inferences used for avg/min/max.
    resample_method: 'fir' | 'boxcar' | 'decimate' | 'recorder'. How 48 kHz
      audio is brought to 16 kHz; 'recorder' = the original behaviour.
      Ignored unless sample_rate_hz == 48000.
    fir_taps: filter length for 'fir'.
    csv_path: if set, write one CSV row per inference (InferenceCsvLogger).
    duration_s: if > 0, stop after this many seconds.
  """
  # [NEW] Old callers pass a single interpreter; wrap it so both work.
  if not backends:
    backends = [('default', interpreter)]
  active = 0
  tracker = LatencyTracker(window=timing_window)
  num_inferences = 0

  # Initialize recorder.
  AUDIO_SAMPLE_RATE_HZ = sample_rate_hz
  downsample_factor = 1
  if AUDIO_SAMPLE_RATE_HZ == 48000:
    downsample_factor = 3
  # Most microphones support this
  # Because the model expects 16KHz audio, we downsample 3 fold
  if downsample_factor > 1 and resample_method != 'recorder':
    # [NEW] Open the mic at the raw 48 kHz with no internal decimation, and
    # downsample here with an anti-aliasing filter and continuous phase.
    raw_recorder = audio_recorder.AudioRecorder(
        AUDIO_SAMPLE_RATE_HZ,
        downsample_factor=1,
        device_index=audio_device_index)
    recorder = DownsamplingRecorder(raw_recorder, downsample_factor,
                                    method=resample_method,
                                    num_taps=fir_taps)
  else:
    recorder = audio_recorder.AudioRecorder(   # original path
        AUDIO_SAMPLE_RATE_HZ,
        downsample_factor=downsample_factor,
        device_index=audio_device_index)
  feature_extractor = Uint8LogMelFeatureExtractor(num_frames_hop=num_frames_hop)
  labels = read_labels(labels_file)
  if commands_file:
    commands = read_commands(commands_file)
  else:
    commands = {}
  logger.info("Loaded commands: %s", str(commands))
  logger.info("Recording")
  timed_out = False
  csv_logger = InferenceCsvLogger(csv_path) if csv_path else None   # [NEW]
  t_start = time.time()                                             # [NEW]
  if duration_s:
    print("Recording for %g s. Speak after the first few lines appear." %
          duration_s)
  try:                                                              # [NEW]
    with recorder:
      last_detection = -1
      while not timed_out:
        backend_name, interp = backends[active]                       # [NEW]
        command_sent = ''                                             # [NEW]

        # ---- CPU: wait for microphone + log-mel feature extraction ----
        spectrogram = feature_extractor.get_next_spectrogram(recorder)

        # ---- CPU: copy features into the model's input tensor ----
        t0 = time.perf_counter()                                      # [NEW]
        set_input(interp, spectrogram.flatten())
        t1 = time.perf_counter()                                      # [NEW]

        # ---- EDGE TPU (or CPU for the cpu backend): run the network ----
        interp.invoke()
        t2 = time.perf_counter()                                      # [NEW]

        # ---- CPU: read output tensor + dequantize ----
        result = get_output(interp)
        t3 = time.perf_counter()                                      # [NEW]

        # [NEW] record and print timings
        # get_audio() includes the resampling step, so remove it from mic-wait.
        resample_s = getattr(recorder, 'last_resample_s', 0.0)
        timings = {
            'audio_wait': feature_extractor.last_audio_wait_s - resample_s,
            'resample': resample_s,
            'features': feature_extractor.last_features_s,
            'set_input': t1 - t0,
            'invoke': t2 - t1,
            'output': t3 - t2,
        }
        was_warmup = tracker.record(backend_name, timings)
        if print_timing:
          print(tracker.format_line(backend_name, timings, was_warmup))

        if result_callback:
          result_callback(result, commands, labels)
        if dectection_callback:
          detection = -1
          if result[0] < negative_threshold:
            top3 = np.argsort(-result)[:3]
            for p in range(3):
              label = labels[top3[p]]
              if label not in commands.keys():
                continue
              if top3[p] and result[top3[p]] > commands[label]['conf']:
                if detection < 0:
                  detection = top3[p]
          if detection < 0 and last_detection > 0:
            print("---------------")
            last_detection = 0
          # [CHANGED] added `detection >= 0`. Before, detection == -1 made
          # labels[-1] (the LAST label) be checked, which could fire a false
          # command once last_detection had been reset to 0.
          if (detection >= 0 and labels[detection] in commands.keys()
              and detection != last_detection):
            print(labels[detection], commands[labels[detection]])
            dectection_callback(commands[labels[detection]]['key'])
            command_sent = commands[labels[detection]]['key']         # [NEW]
            last_detection = detection
        if spectrogram.mean() < 0.001:
          print("Warning: Input audio signal is nearly 0. Mic may be off ?")

        # [NEW] one CSV row per inference, then the time limit
        elapsed = time.time() - t_start
        if csv_logger:
          csv_logger.log(elapsed, tracker.count(backend_name), backend_name,
                         was_warmup, timings, result, labels, commands,
                         command_sent)
        if duration_s and elapsed >= duration_s:
          timed_out = True

        # [NEW] rotate backend so the inference time changes during the run
        num_inferences += 1
        if (len(backends) > 1 and switch_every > 0
            and num_inferences % switch_every == 0):
          active = (active + 1) % len(backends)
          print("========== switching backend -> %s ==========" %
                backends[active][0])
  finally:                                                          # [NEW]
    if csv_logger:
      csv_logger.close()
      print("Saved %d rows to %s" % (csv_logger.rows, csv_logger.path))
  if timed_out:
    print("Time limit of %g s reached." % duration_s)
    if dectection_callback:
      dectection_callback('stop')   # tells the game to close its window
