"""Local camera -> body proximity to a drawn target -> speaker volume."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

from motion import MotionMeter, Person, Reading
from detector import DEFAULT_MODEL, PeopleDetector
from tone import ToneOutput
from controls import FrequencySlider, TargetSelector, Layout, MIN_HZ, MAX_HZ
from display import display_size, window_size as current_window_size
from ui import dashboard, WINDOW_NAME
from calibration import CalibrationStore, DEFAULT_CALIBRATION
from proximity import ProximityMeter, TargetBox
from trains import DEFAULT_LOG, DEFAULT_TIMETABLE, TrainService

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parent / ".runtime" / "matplotlib"))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera index or local video file")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="Simulated people; no camera/model needed")
    modes.add_argument("--test-mode", action="store_true",
                       help="Continuous tone and 100 percent intensity; no camera or detection")
    modes.add_argument("--train-only", action="store_true", help="Run train sound/schedule without camera or people tone")
    parser.add_argument("--headless", action="store_true", help="Print JSON without opening a window")
    parser.add_argument("--windowed", action="store_true", help="Open in a window instead of fullscreen; F toggles fullscreen")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="MediaPipe pose .task model")
    parser.add_argument("--max-people", type=int, default=16, help="Maximum poses to detect per frame")
    parser.add_argument("--intensity", choices=("proximity", "motion", "people"), default="proximity",
                        help="Volume follows body proximity (default), movement, or people count")
    parser.add_argument("--people-max", type=int, default=3,
                        help="People count that means 100 percent (default 3); not a detection limit")
    parser.add_argument("--full-motion", type=float, default=0.12,
                        help="Motion saturation threshold; lower means more sensitive")
    parser.add_argument("--smoothing", type=float, default=0.6, help="Output smoothing in seconds")
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--target", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                        help="Target rectangle in normalized 0..1 coordinates; overrides saved calibration")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION,
                        help="Saved target boxes, keyed by camera/video source")
    parser.add_argument("--edge-level", type=float, default=0.1,
                        help="Fraction of a person's share at frame edges (default 0.1)")
    parser.add_argument("--mask-threshold", type=float, default=0.5,
                        help="Body-mask confidence threshold (default 0.5)")
    parser.add_argument("--no-audio", action="store_true", help="Disable tone output")
    parser.add_argument("--frequency", type=int, default=250, help="Initial tone frequency, 20 to 20000 Hz")
    parser.add_argument("--volume", type=float, default=0.08, help="Amplitude at 100%% output, 0 to 1 (default 0.08)")
    parser.add_argument("--audio-device", help="Output device name or numeric ID; default is system output")
    parser.add_argument("--list-audio-devices", action="store_true", help="List audio devices and exit")
    parser.add_argument("--snapshot", type=Path, help="Save the final dashboard image for inspection")
    trains = parser.add_mutually_exclusive_group()
    trains.add_argument("--trains", dest="trains", action="store_true", help="Enable the independent offline train layer")
    trains.add_argument("--no-trains", dest="trains", action="store_false", help="Disable the train layer (default)")
    parser.set_defaults(trains=None)
    parser.add_argument("--train-timetable", type=Path, default=DEFAULT_TIMETABLE)
    parser.add_argument("--train-frequency", type=float, default=60, help="Train sine frequency in Hz (default 60)")
    parser.add_argument("--train-duration", type=float, default=10, help="Train pulse duration including fades, seconds")
    parser.add_argument("--train-amplitude", type=float, default=0.08, help="Train amplitude, independent of --volume (0..1)")
    parser.add_argument("--train-test", action="store_true", help="Trigger one train pulse at startup; implies --trains")
    parser.add_argument("--train-log", type=Path, default=DEFAULT_LOG, help="Local event log and persistent duplicate guard")
    args = parser.parse_args()
    if args.frames < 0 or args.max_people < 1 or args.people_max < 1 or not all(
            math.isfinite(v) and v > 0 for v in (args.full_motion, args.smoothing)):
        parser.error("frames must be nonnegative; max-people, people-max, full-motion and smoothing must be positive")
    if not 0 < args.confidence < 1:
        parser.error("confidence must be between 0 and 1")
    if not math.isfinite(args.volume) or not 0 <= args.volume <= 1:
        parser.error("volume must be between 0 and 1")
    if not MIN_HZ <= args.frequency <= MAX_HZ:
        parser.error(f"frequency must be between {MIN_HZ} and {MAX_HZ} Hz")
    if not 0 <= args.edge_level <= 1:
        parser.error("edge-level must be between 0 and 1")
    if not 0 < args.mask_threshold < 1:
        parser.error("mask-threshold must be between 0 and 1")
    if args.target is not None:
        try:
            args.target = TargetBox(*args.target)
        except ValueError as error:
            parser.error(str(error))
    if not all(math.isfinite(v) and v > 0 for v in (args.train_frequency, args.train_duration)):
        parser.error("train-frequency and train-duration must be positive and finite")
    if not math.isfinite(args.train_amplitude) or not 0 <= args.train_amplitude <= 1:
        parser.error("train-amplitude must be between 0 and 1")
    if (args.train_only or args.train_test) and args.trains is False:
        parser.error("--train-only / --train-test cannot be combined with --no-trains")
    args.trains = bool(args.trains or args.train_only or args.train_test)
    return args


def demo_scene(cv2, np, now, count, speed, target_box=None):
    frame = np.full((540, 960, 3), (216, 222, 220), dtype=np.uint8)
    for x in range(0, 960, 60):
        cv2.line(frame, (x, 0), (x, 540), (207, 213, 211), 1)
    for y in range(0, 540, 60):
        cv2.line(frame, (0, y), (960, y), (207, 213, 211), 1)
    people = []
    cx, cy = 480, 280
    if target_box:
        cx = (target_box.x1 + target_box.x2) * 959 / 2
        cy = (target_box.y1 + target_box.y2) * 539 / 2
        cv2.rectangle(frame, (round(target_box.x1 * 959), round(target_box.y1 * 539)),
                      (round(target_box.x2 * 959), round(target_box.y2 * 539)), (154, 165, 158), -1)
    approach = (1 + math.cos(now * speed)) / 2
    for i in range(count):
        angle = math.pi + i * 2 * math.pi / max(3, count)
        x = int(np.clip(cx + 435 * approach * math.cos(angle) + (i % 3 - 1) * 18, 25, 934))
        y = int(np.clip(cy + 195 * approach * math.sin(angle), 65, 470))
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x, y - 38), 13, 1, -1)
        cv2.rectangle(mask, (x - 16, y - 18), (x + 16, y + 25), 1, -1)
        for side in (-1, 1):
            cv2.line(mask, (x + side * 14, y - 14), (x + side * 28, y + 15), 1, 9)
            cv2.line(mask, (x + side * 8, y + 20), (x + side * 14, y + 52), 1, 11)
        frame[mask.astype(bool)] = (106 + (i % 3) * 14, 120 + (i % 3) * 14, 109 + (i % 3) * 14)
        people.append(Person((x - 33, y - 51, x + 33, y + 58), mask.astype(bool)))
    return frame, people



def emit(reading, muted, audio_enabled=False, frequency=250):
    testing = reading.intensity == "test"
    output = 0.0 if muted else reading.level
    print(json.dumps({"people": None if testing else reading.people,
                      "presence_bypassed": testing,
                      "people_max": reading.people_max,
                      "people_percent": None if testing else round(reading.crowd * 100, 1),
                      "motion_percent": None if testing or reading.intensity == "proximity" else round(reading.motion * 100, 1),
                      "intensity_source": reading.intensity,
                      "target_percent": round(reading.target * 100, 1),
                      "volume_percent": round(output * 100, 1),
                      "vibration_percent": round(output * 100, 1),
                      "pwm_value": round(output * 255),
                      "target_box": reading.target_box,
                      "overlapping_people": sum(c.touching for c in reading.contributions),
                      "contributions": [{"person": c.person_index + 1,
                                         "share_percent": round(c.share * 100, 1),
                                         "volume_percent": round(c.share / reading.people_max * 100, 1) if c.counted else 0.0,
                                         "overlapping": c.touching, "counted": c.counted,
                                         "body_measured": c.measured}
                                        for c in reading.contributions],
                      "tone_hz": frequency,
                      "tone_active": bool(audio_enabled and output > 0),
                      "muted": muted}), flush=True)


def main():
    args = arguments()
    import cv2
    import numpy as np

    if args.list_audio_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    proximity = args.intensity == "proximity" and not (args.test_mode or args.train_only)
    meter = (ProximityMeter(args.smoothing, args.people_max, args.edge_level) if proximity else
             MotionMeter(args.full_motion, args.smoothing,
                         intensity="people" if args.test_mode or args.train_only else args.intensity, people_max=args.people_max))
    cap = None
    detector = None
    audio = None
    train_service = None
    slider = FrequencySlider(args.frequency)
    selector = TargetSelector(args.target)
    audio_enabled = not args.no_audio and args.volume > 0 and not args.train_only
    muted = False
    mode = "train" if args.train_only else ("test" if args.test_mode else ("demo" if args.demo else "camera"))
    if args.demo and proximity and selector.box is None:
        selector.box = TargetBox(0.44, 0.35, 0.56, 0.70)
    source_key = "camera:" + str(int(args.source)) if args.source.isdecimal() else str(Path(args.source).resolve())
    calibration = CalibrationStore(args.calibration, source_key)
    notice = ("Demo target: changes are temporary" if args.demo else
              "Drag around the object; the target saves automatically") if proximity else ""
    if args.target and proximity and not args.demo:
        notice = "Using target from --target; drag to adjust and save"
    previous_shape = None
    count, speed = 3, 0.6
    frame_number, last_report, phase = 0, -1.0, 0.0
    panel = None
    screen = display_size() if not args.headless or args.snapshot else None
    layout = (Layout(screen.pixel_width, screen.pixel_height,
                     screen.pixel_width / screen.logical_width, args.trains) if screen else
              Layout(trains=args.trains))
    fullscreen = not args.windowed
    window_presented = False
    try:
        if mode == "camera":
            source = int(args.source) if args.source.isdecimal() else args.source
            cap = (cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION) if sys.platform == "darwin" and isinstance(source, int)
                   else cv2.VideoCapture(source))
            if not cap.isOpened():
                if isinstance(source, int):
                    raise RuntimeError(
                        f"Cannot open camera source {source}. An out-of-bounds index means that camera "
                        "is not currently available. Try --source 0 for the first available camera. "
                        "For the iPhone, enable Continuity Camera, connect it by USB, trust this Mac, "
                        "then lock and mount the phone. Use the same Apple Account on both devices. "
                        "Close any other app using the camera before retrying. "
                        "Also check macOS camera permission for your terminal/app.")
                raise RuntimeError(f"Cannot open video source {args.source!r}. Check the file path and video format.")
            is_file = isinstance(source, str) and Path(source).is_file()
            file_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 0
            if is_file and (not math.isfinite(file_fps) or file_fps <= 0):
                raise RuntimeError("Video has no valid frame rate; cannot measure movement speed.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            detector = PeopleDetector(args.model, args.max_people, args.confidence,
                                      segmentation=proximity, mask_threshold=args.mask_threshold)
        if not args.no_audio and (audio_enabled or args.trains):
            device = args.audio_device
            if device is not None and device.isdecimal():
                device = int(device)
            try:
                audio = ToneOutput(0 if args.train_only else args.volume, device, slider.frequency)
                if args.trains:
                    audio.configure_train(args.train_frequency, args.train_duration, args.train_amplitude)
            except Exception as error:
                raise RuntimeError("Cannot start audio. Check your speaker, use --list-audio-devices "
                                   "or run with --no-audio. " + str(error)) from error
            slider.on_change = audio.set_frequency
            slider.max_hz = min(MAX_HZ, math.ceil(audio.tone.samplerate / 2) - 1)
            print(f"{slider.frequency} Hz people tone: {audio.device_name} "
                  f"(amplitude {0 if args.train_only else args.volume:.2f})", file=sys.stderr)
        if args.trains:
            train_service = TrainService(args.train_timetable, args.train_log, audio,
                                         args.train_frequency, args.train_duration, args.train_amplitude)
            train_service.start()
            if args.train_test:
                train_service.manual_trigger()
        if not args.headless:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            window_size = min(1280, screen.logical_width), min(800, screen.logical_height)
            cv2.resizeWindow(WINDOW_NAME, *window_size)
            def mouse(event, x, y, flags, userdata):
                # HighGUI reports coordinates in the submitted bitmap, including on Retina.
                x, y = layout.logical(x, y)
                slider.mouse(event, x, y, flags, userdata)
                if proximity:
                    selector.mouse(event, x, y, flags, userdata)
                    if selector.dragging and audio is not None:
                        audio.update(0, True, level=0)
            cv2.setMouseCallback(WINDOW_NAME, mouse)
        start = previous = time.monotonic()
        while not args.frames or frame_number < args.frames:
            tick = time.monotonic()
            if not args.headless and window_presented:
                viewport = current_window_size(WINDOW_NAME)
                if viewport is None and sys.platform != "darwin":
                    # Cocoa's getWindowImageRect returns the old bitmap size, not the viewport.
                    try:
                        _, _, width, height = cv2.getWindowImageRect(WINDOW_NAME)
                        if width > 0 and height > 0:
                            layout = Layout(width, height, 1, args.trains)
                    except cv2.error:
                        pass
                elif viewport is not None:
                    layout = Layout(viewport.pixel_width, viewport.pixel_height,
                                    viewport.pixel_width / viewport.logical_width, args.trains)
            if args.test_mode or args.train_only:
                now = tick - start
                frame = np.full((540, 960, 3), (28, 26, 22), dtype=np.uint8)
                people = []
            elif args.demo:
                now = frame_number / 30 if args.headless else tick - start
                frame, people = demo_scene(cv2, np, now, count, speed, selector.box if proximity else None)
            else:
                ok, frame = cap.read()
                if not ok:
                    if not is_file:
                        raise RuntimeError("Camera feed stopped; output reset to zero.")
                    break
                # Movement uses the media clock for files, not inference throughput.
                now = frame_number / file_fps if is_file else time.monotonic() - start
                people = detector.detect(frame, now)
            if proximity:
                if previous_shape is None and not args.demo and args.target is None:
                    try:
                        selector.box = calibration.load(frame.shape)
                        if selector.box:
                            notice = "Saved target loaded. Check alignment; drag to adjust, R to clear."
                    except ValueError as error:
                        notice = "Saved target unavailable; draw it again (see terminal)"
                        print(str(error), file=sys.stderr)
                elif previous_shape is not None and abs((frame.shape[1] / frame.shape[0]) /
                                                       (previous_shape[1] / previous_shape[0]) - 1) > 0.01:
                    selector.box = selector.start = selector.end = None
                    notice = "Camera aspect ratio changed. Draw the target again."
                selector.preview = layout.preview(frame.shape)
                previous_shape = frame.shape
                if selector.changed:
                    if not args.demo:
                        try:
                            calibration.save(selector.box, frame.shape)
                            notice = "Target saved. Drag to adjust; R to clear." if selector.box else "Target cleared. Draw around the object."
                        except (OSError, ValueError) as error:
                            notice = "Target works for this session; could not save it (see terminal)"
                            print(f"Calibration: {error}", file=sys.stderr)
                    selector.changed = False
                if args.headless and selector.active_box is None:
                    raise RuntimeError("Proximity mode needs a target. Draw one in the window first, "
                                       "or pass --target X1 Y1 X2 Y2 (normalized 0..1 coordinates).")
            reading = (Reading(0, 0, 0, 0, 0, args.people_max, "train") if args.train_only else
                       Reading(0, 0, 1, 1, 0, args.people_max, "test") if args.test_mode
                       else meter.update(frame, people, now, selector.active_box) if proximity
                       else meter.update(frame, len(people), now))
            if audio is not None:
                audio.update(reading.people, muted, force=args.test_mode, level=reading.level)
            elapsed = max(0.001, time.monotonic() - previous)
            previous = time.monotonic()
            phase += elapsed * (2 + 12 * reading.level)
            if now - last_report >= 0.25:
                emit(reading, muted, audio_enabled, slider.frequency)
                last_report = now
            if not args.headless or args.snapshot:
                panel = dashboard(cv2, np, frame, people, reading, mode,
                                  1 / elapsed, muted, phase, audio_enabled, slider, selector, notice,
                                  train_service.status() if train_service else None, layout=layout)
            frame_number += 1
            if not args.headless:
                cv2.imshow(WINDOW_NAME, panel)
                if not window_presented:
                    # Cocoa sizes the first image before it can reliably enter fullscreen.
                    if fullscreen:
                        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    else:
                        cv2.resizeWindow(WINDOW_NAME, *window_size)
                    window_presented = True
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("f"):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                    if not fullscreen:
                        cv2.resizeWindow(WINDOW_NAME, *window_size)
                if key == ord(" "):
                    muted = not muted
                    if audio is not None:
                        level = 0.0 if proximity and selector.active_box is None else reading.level
                        audio.update(reading.people, muted, force=args.test_mode, level=level)
                    emit(reading, muted, audio_enabled, slider.frequency)
                if key == ord("r") and proximity:
                    selector.clear()
                    if audio is not None:
                        audio.update(0, True, level=0)
                if train_service is not None:
                    if key == ord("t"):
                        train_service.manual_trigger()
                    elif key == ord("g"):
                        train_service.set_enabled(not train_service.status()["enabled"])
                if args.demo:
                    if key in (ord("+"), ord("=")):
                        count = min(20, count + 1)
                    elif key == ord("-"):
                        count = max(0, count - 1)
                    elif key == ord("]"):
                        speed = min(3, speed + 0.2)
                    elif key == ord("["):
                        speed = max(0, speed - 0.2)
                    time.sleep(max(0, 1 / 30 - (time.monotonic() - tick)))
            if args.test_mode or args.train_only:
                time.sleep(max(0, 1 / 30 - (time.monotonic() - tick)))
        if args.snapshot and panel is not None:
            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(args.snapshot), panel):
                raise RuntimeError("Could not save dashboard snapshot")
    finally:
        if train_service is not None:
            train_service.close()
        if audio is not None:
            try:
                audio.close()
            except Exception as error:
                print(f"Audio cleanup: {error}", file=sys.stderr)
        # A mouse release and quit can arrive in the same waitKey call.
        if proximity and selector.changed and not args.demo and previous_shape is not None:
            try:
                calibration.save(selector.box, previous_shape)
            except (OSError, ValueError) as error:
                print(f"Calibration: {error}", file=sys.stderr)
        print(json.dumps({"event": "stopped", "volume_percent": 0, "vibration_percent": 0, "pwm_value": 0,
                          "tone_hz": slider.frequency, "tone_active": False}), flush=True)
        if cap is not None:
            cap.release()
        if detector is not None:
            detector.close()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
