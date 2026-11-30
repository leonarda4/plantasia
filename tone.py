"""Adjustable sine tone with short fades and a stale-camera timeout."""

import math
import queue
import time

import numpy as np


class SineTone:
    def __init__(self, samplerate, volume=0.08, frequency=250):
        if not math.isfinite(samplerate) or not math.isfinite(frequency) or samplerate <= 2 * frequency or frequency <= 0:
            raise ValueError("Sample rate must exceed twice the tone frequency")
        if not math.isfinite(volume) or not 0 <= volume <= 1:
            raise ValueError("Volume must be between 0 and 1")
        self.samplerate = samplerate
        self.volume = volume
        self.frequency = frequency
        self.phase = 0.0
        self.gain = 0.0

    def render(self, frames, level, frequency=None):
        frequency = self.frequency if frequency is None else frequency
        if not math.isfinite(frequency) or not 0 < frequency < self.samplerate / 2:
            raise ValueError("Frequency must be positive and below half the sample rate")
        if not math.isfinite(level) or not 0 <= level <= 1:
            raise ValueError("Output level must be between 0 and 1")
        target = self.volume * level
        indices = np.arange(1, frames + 1)
        # A 20 ms linear fade avoids clicks at presence/mute transitions.
        step = self.volume / (self.samplerate * 0.02)
        envelope = self.gain + np.clip(target - self.gain, -indices * step, indices * step)
        # Glide across one block on changes, keeping the oscillator phase continuous.
        steps = 2 * np.pi / self.samplerate * np.linspace(self.frequency, frequency, frames)
        cumulative = np.cumsum(steps)
        angles = self.phase + cumulative - steps
        if frames:
            self.phase = (self.phase + cumulative[-1]) % (2 * np.pi)
            self.frequency = frequency
            self.gain = float(envelope[-1])
        return (np.sin(angles) * envelope).astype(np.float32)


class TrainTone:
    """A separate sine oscillator with sample-timed, click-free arrival pulses.

    Commands cross threads through a queue; only the audio callback owns phase
    and envelope state. Overlapping arrivals keep the layer at its chosen gain.
    """
    def __init__(self, samplerate, frequency=60, duration=10, amplitude=0.08, fade=0.05):
        if not math.isfinite(frequency) or not 0 < frequency < samplerate / 2:
            raise ValueError("Train frequency must be positive and below half the sample rate")
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Train duration must be positive and finite")
        if not math.isfinite(amplitude) or not 0 <= amplitude <= 1:
            raise ValueError("Train amplitude must be between 0 and 1")
        if not math.isfinite(fade) or fade <= 0:
            raise ValueError("Train fade must be positive and finite")
        self.samplerate, self.frequency, self.amplitude = samplerate, frequency, amplitude
        self.duration_frames = max(2, round(samplerate * duration))
        self.fade_frames = max(1, min(round(samplerate * fade), self.duration_frames // 2))
        self.commands = queue.SimpleQueue()
        self.pulses = []
        self.position = 0
        self.phase = 0.0

    def trigger(self):
        self.commands.put("trigger")

    def cancel(self):
        self.commands.put("cancel")

    def render(self, frames):
        while True:
            try:
                command = self.commands.get_nowait()
            except queue.Empty:
                break
            if command == "trigger":
                self.pulses.append((self.position, self.position + self.duration_frames))
            else:
                self.pulses = [(start, min(end, self.position + self.fade_frames + 1))
                               for start, end in self.pulses]
        indices = self.position + np.arange(frames)
        envelope = np.zeros(frames, dtype=np.float32)
        for start, end in self.pulses:
            pulse = np.clip(np.minimum((indices - start) / self.fade_frames,
                                       (end - 1 - indices) / self.fade_frames), 0, 1)
            np.maximum(envelope, pulse, out=envelope)
        step = 2 * np.pi * self.frequency / self.samplerate
        samples = np.sin(self.phase + step * np.arange(frames)) * envelope * self.amplitude
        self.phase = (self.phase + step * frames) % (2 * np.pi)
        self.position += frames
        self.pulses = [(start, end) for start, end in self.pulses if end > self.position]
        return samples.astype(np.float32)


class ToneOutput:
    def __init__(self, volume=0.08, device=None, frequency=250):
        import sounddevice as sd

        self.request = (False, 0.0)
        info = sd.query_devices(device, "output")
        self.device_name = info["name"]
        self.tone = SineTone(info["default_samplerate"], volume, frequency)
        self.requested_frequency = frequency
        self.train = None
        self.stream = sd.OutputStream(
            device=device, samplerate=self.tone.samplerate,
            channels=int(info["max_output_channels"]), dtype="float32",
            blocksize=512, callback=self._callback,
        )
        try:
            self.stream.start()
        except Exception:
            self.stream.close()
            raise

    def _callback(self, outdata, frames, timing, status):
        level, deadline = self.request
        samples = self.tone.render(frames, level if time.monotonic() < deadline else 0.0,
                                   self.requested_frequency)
        if self.train is not None:
            samples += self.train.render(frames)
            np.clip(samples, -1, 1, out=samples)
        outdata[:] = samples[:, None]  # Same tone on every output channel.

    def configure_train(self, frequency=60, duration=10, amplitude=0.08):
        self.train = TrainTone(self.tone.samplerate, frequency, duration, amplitude)

    def trigger_train(self):
        if not self.stream.active:
            raise RuntimeError("Audio output stopped. Check the selected speaker and restart.")
        if self.train is None:
            raise RuntimeError("Train audio has not been configured")
        self.train.trigger()

    def cancel_train(self):
        if self.train is not None:
            self.train.cancel()

    def update(self, people_count, muted=False, force=False, level=1.0):
        if not math.isfinite(level) or not 0 <= level <= 1:
            raise ValueError("Output level must be between 0 and 1")
        if not self.stream.active:
            raise RuntimeError("Audio output stopped. Check the selected speaker and restart.")
        self.request = (level if (force or people_count > 0) and not muted else 0.0,
                        time.monotonic() + 1.0)

    def set_frequency(self, frequency):
        if not math.isfinite(frequency) or not 0 < frequency < self.tone.samplerate / 2:
            raise ValueError("Frequency must be positive and below half the sample rate")
        # Only the audio callback mutates oscillator state.
        self.requested_frequency = frequency

    def close(self):
        self.request = (False, 0.0)
        self.cancel_train()
        try:
            if self.stream.active:
                time.sleep(0.07 if self.train is not None else 0.04)
                self.stream.stop()
        finally:
            self.stream.close()
