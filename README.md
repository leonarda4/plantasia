# enactive desert

A local camera installation: draw a rectangle around an object, detect people's body silhouettes, and let their proximity control a continuous sine tone. **Proximity is now the default mode and controls the actual audio amplitude.** Pitch stays independent so you can choose the frequency on location.

An optional **train layer** independently overlays a second sine tone at scheduled Zürich Tiefenbrunnen arrivals. It is ready for the UZH Botanical Garden installation at Zollikerstrasse 107 on Thursday, December 3, 2026. Existing runs stay unchanged unless you add `--trains`.

The interface uses a warm grey canvas, a large camera preview and compact numerical readouts. The title uses Libre Barcode 128 Text; labels and values use Libre Franklin. Both fonts and their OFL licenses are bundled in `assets/fonts`, so typography needs no network connection. Pillow renders the fonts; camera capture and controls still use OpenCV.

The app opens **fullscreen by default**. Its layout follows the actual window content size and current Retina scale as you resize it: wide windows keep the side panel, and narrow windows move the numerical readouts below the camera and frequency slider. Press **F** to toggle fullscreen, or start with `--windowed`. **Q / Escape** still quits. The camera requests 1920 × 1080; the camera's supported resolution determines the actual picture detail. Resizing preserves the target's image coordinates and keeps the slider aligned.

## Train layer: run the demonstration

```sh
# Your existing people/proximity sound plus scheduled trains:
./run.sh --source 1 --trains

# Listen to both tones now, without a camera (250 Hz people test + 60 Hz train):
./run.sh --test-mode --trains --train-test

# Train tone alone, with a manual pulse immediately:
./run.sh --train-only --train-test

# Choose the train tone independently:
./run.sh --source 1 --trains --train-frequency 60 --train-duration 10 --train-amplitude 0.08

# Simulated people plus the train layer; press T whenever you want a train:
./run.sh --demo --trains
```

Select the Bluetooth output before starting, as described below. `--source 1` should be replaced with the camera index showing the iPhone. You can still choose `--intensity motion` or `--intensity people`; the train layer does not change their calculation or vibration output.

| Control / option | Effect |
| --- | --- |
| **T** | Trigger one train pulse immediately when the train layer is enabled |
| **G** | Enable/disable the train layer; disabling fades an active train out |
| **Space** | Mute/unmute the existing people sound and vibration; trains remain independent |
| **Q / Escape** | Stop the application and both sounds |
| `--train-test` | One immediate manual train pulse at startup; implies `--trains` |
| `--train-only` | No camera or people tone; keep the train schedule and manual test running |
| `--no-trains` | Keep the train component off (the default without train options) |
| `--no-audio` | Silence both sounds while still displaying/logging events |
| `--volume 0` | Silence the people tone while allowing train audio |

Train defaults are **60 Hz**, **10 seconds including fades**, **0.08 amplitude**. Set them with `--train-frequency`, `--train-duration` and `--train-amplitude`. The existing frequency slider and `--volume` continue to control only the people tone. The compact sidebar displays train frequency, duration, status, next line/destination, local arrival date/time and countdown.

Both tones use **one existing sounddevice output stream**. The train oscillator has 50 ms fade-in/out (shortened for very brief pulses). Each pulse is timed in audio samples. Simultaneous or overlapping train events are logged separately and sustain the train layer until the last pulse ends, without multiplying its amplitude. Mixing is additive, with a final limiter at ±1; the default amplitudes leave ample headroom. If you raise both amplitudes very high, the limiter can alter the combined sound.

The scheduler polls the computer clock every 100 ms in its own thread, using `Europe/Zurich`, independently of camera frames or inference speed. It consumes events once and skips arrivals already reached when the application starts. Disabling/re-enabling does not replay missed events. If the Mac sleeps or the clock jumps forward, events more than two seconds late are logged as skipped instead of producing a backlog. Keep the Mac awake and its clock correct during the demonstration. This is a **scheduled-arrival interpretation**, without live delay/cancellation information; it does not detect trains physically passing the garden.

Every triggered event is logged to the terminal and `.runtime/train-events.jsonl`, with its unique ID, line, destination, arrival time and tone settings. Scheduled IDs in that file prevent replay across restarts, including after a clock rollback. Manual triggers have separate IDs and never consume a timetable arrival. `audio_requested` records whether a sound was requested, not whether the speaker physically reproduced it. The next train/countdown is also logged every 30 seconds. Use `--train-log path.jsonl` for a separate rehearsal log. Train scheduler/trigger errors disable that layer and show/log the error. A failed shared output still uses the application's existing stop behavior. The worker is stopped before the audio stream closes. Existing stdout JSON remains the people/vibration output; train records go to stderr and the separate log file.

## Offline train timetable and provenance

The checked-in file is [`data/tiefenbrunnen_2026-11-30_2026-12-03.json`](data/tiefenbrunnen_2026-11-30_2026-12-03.json). It contains all extracted S-Bahn passenger arrivals in both directions at the railway station, including terminal arrivals, excluding origin-only departures and stops that prohibit alighting. Nearby bus, tram and boat stops are excluded.

| Local arrival date | S6 | S16 | Total |
| --- | ---: | ---: | ---: |
| November 30, 2026 | 76 | 79 | 155 |
| December 1, 2026 | 76 | 79 | 155 |
| December 2, 2026 | 76 | 79 | 155 |
| December 3, 2026 | 76 | 79 | 155 |
| **Total** | **304** | **316** | **620** |

Source: the explicitly requested [GTFS_FP2026_20261125.zip resource](https://data.opentransportdata.swiss/en/dataset/timetable-2026-gtfs2020/resource/1567c1ba-c02e-4b94-a15f-865540b16ecd) in the [official Swiss timetable catalog](https://data.opentransportdata.swiss/en/dataset/timetable-2026-gtfs2020). The catalog also lists a November 28 release; this installation deliberately uses the specified November 25 archive. Its SHA-256 is `4dac716439c3ac10d43d71a85b3e4f0d7870f8580ed07a2aafdb27bb1fa6c0a6`, also recorded in the JSON.

The extractor streams the ZIP without unpacking the multi-gigabyte feed. It resolves station platforms, filters S-Bahn rail routes, applies weekday/date ranges from `calendar.txt` and additions/removals from `calendar_dates.txt`, then expands trip stop times into timezone-aware arrivals. Following the [GTFS time specification](https://gtfs.org/documentation/schedule/reference/#field-types), times beyond 24:00 belong to the previous service day: **five such arrivals are included on each requested date**, including November 29 services arriving after midnight on November 30. IDs are deterministic per service date, trip and stop sequence. The JSON includes dates, times, lines, destinations, directions, platforms and source GTFS identifiers for auditing.

The downloaded archive is cached at `.runtime/gtfs/GTFS_FP2026_20261125.zip` for rebuilding. Only the small JSON is needed during the installation; there are no train-related network requests, APIs, credentials or additional dependencies at runtime.

```sh
# Rebuild using the already downloaded archive (standard-library Python only):
.venv/bin/python extract_train_timetable.py .runtime/gtfs/GTFS_FP2026_20261125.zip

# Check the scheduler and manual trigger silently, without a camera:
./run.sh --train-only --no-audio --train-test --headless --frames 60
```

To use another locally prepared JSON, pass `--train-timetable path.json`. After December 3 the scheduled list is exhausted, and manual testing continues to work. The app never downloads or silently substitutes another timetable.

## The volume rule

Each person can supply one third of the total volume. Their closest visible body part determines how much of that share they supply:

| Scene | Volume target |
| --- | ---: |
| Nobody detected | 0% |
| One person at the frame edge | 3.3% (10% of one third) |
| One person halfway from the edge to the object | 18.3% (55% of one third) |
| One person's body overlaps the object rectangle | 33.3% |
| Two people's bodies overlap | 66.7% |
| Three people's bodies overlap | 100% |

All detected people are displayed, but only the **three strongest proximity contributions** count. Extra people cannot raise the output above 100%. People standing still continue to contribute. Movement speed does not affect proximity mode.

MediaPipe produces a separate foreground mask for each person. The nearest mask pixel controls that person's share; any mask pixel inside the object rectangle gives their full share. Empty space inside a person's bounding box does **not** count as a body part. For each pixel outside the target, horizontal and vertical gaps are normalized by the corresponding target-to-frame-edge distances. The larger normalized gap gives distance `d` in 0..1; the person's closest body pixel supplies `closeness = 1 - d`.

```text
person_share = 0.10 + 0.90 * closeness
volume_target = sum(the three highest person_shares) / 3
audio_amplitude = configured_maximum_amplitude * smoothed_volume_target
```

This measures **2D image proximity and overlap, not depth or confirmed physical contact**. A person passing behind the object can overlap it in the image. Choose the tripod angle accordingly. Full bodies with clear separation work best; occluded, small or partially off-screen people can be missed. Missing/empty body masks contribute only the 10% presence floor and are marked `BODY?`; a bounding box never substitutes for a body mask. Number labels are local to each frame, not persistent identities.

## Set up the iPhone and Bluetooth speaker

1. Mount the iPhone, enable Continuity Camera and make it available to the Mac. Apple's [Continuity Camera setup](https://support.apple.com/en-us/102546) supports wired or wireless connections. Turn off automatic reframing such as Center Stage so the saved object box stays aligned. Keep the tripod, camera orientation and zoom fixed after calibration.
2. Connect the Bluetooth speaker and select it under **System Settings → Sound → Output** before launching. Alternatively, choose it with `--audio-device` below.
3. Start the app with the camera index that shows the iPhone:

   ```sh
   ./run.sh --source 1
   ```

   Camera indexes depend on connected devices. Try `--source 0` or `--source 2` if needed and check the preview. On macOS the app uses the native AVFoundation capture backend. Allow camera access for the launching terminal/app if prompted.
4. **Click and drag around the object in the camera image.** Release to set and automatically save the target. Drag again to replace it; press **R** to clear it. Output stays silent until a target is set, and while drawing a new box.
5. Test one, two and three people approaching and overlapping the target. The sidebar shows the total detected count, counted overlaps, individual contributions, the unsmoothed target and the smoothed output.

The target is stored in `.runtime/targets.json`, separately for each camera index or video path. It uses normalized coordinates, so a resolution change with the same aspect ratio works. A changed aspect ratio requires a new selection. Recheck alignment if the phone moves, zoom changes, or camera indexes change after reconnecting. Demo selections are temporary and never overwrite the real camera calibration.

If OpenCV reports `out device of bound (0-0): 1`, it currently sees only camera index **0**. Retrying index 1 cannot work until another camera becomes available. Confirm the iPhone appears in **FaceTime → Video** first. If missing, connect it by USB, accept **Trust This Computer**, ensure Continuity Camera is enabled, and lock/mount the phone. Both devices need the same Apple Account with two-factor authentication and Wi-Fi/Bluetooth enabled. Quit FaceTime before retrying this app. `system_profiler SPCameraDataType` lists the camera names macOS currently reports; it does not assign OpenCV indexes. `--source 0` lets you test the available camera, which may be the Mac's built-in camera.

**100% means your chosen maximum amplitude, not a command to set the Mac's system volume to full.** `--volume` sets that maximum (default `0.08`); the Mac and speaker controls set the listening level. A single overlapping person receives one third of that maximum. This is linear signal amplitude, not a measurement of perceived loudness. Bluetooth buffering can delay the audible response. Restart after changing the output route.

## Run and tune

```sh
./run.sh                       # default camera, proximity mode
./run.sh --demo                 # three simulated people approaching the object
./run.sh --demo --no-audio      # silent visual demo
./run.sh --test-mode            # continuous full-share tone; no camera or model
./run.sh --test-mode --frequency 250 --volume 0.05
./run.sh --source 1 --smoothing 0.3   # faster volume response (default 0.6 seconds)
./run.sh --source 1 --volume 0.1      # amplitude when three people overlap
./run.sh --source 1 --frequency 500
./run.sh --source 1 --no-audio        # visual setup only
./run.sh --list-audio-devices
./run.sh --source 1 --audio-device "Your speaker name"
```

Drag the **Frequency** slider to explore **20–20,000 Hz**, with a logarithmic scale for finer low-frequency control. The upper limit is reduced if the selected audio device's sample rate requires it. Frequency changes preserve oscillator phase and glide over one block. The speaker's usable frequency range determines what it can reproduce.

**Test mode** bypasses the camera and person detection and immediately requests 100% of the configured maximum amplitude. Use it to find the installation's frequency and maximum listening level, then relaunch in proximity mode with the chosen `--frequency` and `--volume`. The frequency is not automatically saved. Space still mutes in test mode.

**Controls:** Q / Escape quits; Space mutes; R clears the target in proximity mode. In the demo, `+` / `-` changes the crowd and `[` / `]` changes approach speed. Target selection only works inside the image; letterboxing and frequency-slider clicks do not move the target.

Other parameters:

| Option | Default | Purpose |
| --- | --- | --- |
| `--people-max` | `3` | Number of full shares needed for 100% |
| `--max-people` | `16` | Detection limit, independent of the number of counted shares |
| `--edge-level` | `0.1` | Fraction of one person's share at the frame edges |
| `--confidence` | `0.4` | Pose detection/presence/tracking threshold |
| `--mask-threshold` | `0.5` | Body-mask foreground confidence threshold |
| `--smoothing` | `0.6` | Time constant in seconds; about 95% of a new level after three time constants |
| `--calibration` | `.runtime/targets.json` | Alternative calibration file |

Smoothed volume avoids sudden changes between frames; the raw target and individual contributions update immediately. No people or no target resets the output to zero. Audio has short 20 ms ramps and a one-second timeout if processing stops updating, and closes when the app quits or the camera reports failure. The tone generator uses the selected speaker output only; it does not open a microphone.

For an explicit rectangle, use `--target X1 Y1 X2 Y2`, with coordinates normalized to the camera image from 0 to 1, top left to bottom right. This overrides saved calibration for the current run; drawing in the window saves the replacement. Headless proximity mode requires a saved target or `--target`:

```sh
./run.sh --source 1 --target 0.42 0.3 0.58 0.75
./run.sh --source clip.mp4 --target 0.42 0.3 0.58 0.75 --headless --no-audio
./run.sh --demo --no-audio --headless --frames 180 --snapshot .runtime/proximity.png
```

## Previous modes

The original modes remain available. Their selected intensity now controls audio amplitude too:

- `--intensity people`: one person = 33.3%, two = 66.7%, three or more = 100%, regardless of proximity. No target box required.
- `--intensity motion`: whole-frame movement while people are present, normalized using `--full-motion` (default `0.12`) and smoothed. Stationary people give zero after the movement settles. No target box required.

Movement mode compares blurred frames roughly 0.1 seconds apart, suppresses small sensor noise and uniform exposure changes, and measures average pixel change per second. This remains a relative activity score, not physical speed.

## Installation and checks

The launcher uses this project's environment when configured; otherwise it reuses the existing `../Unfortunately/.venv-holistic` environment without changing it. Set `PLANT_PYTHON=/path/to/python` to use another interpreter.

For a fresh installation with Python 3.11:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./run.sh
```

Frames are processed locally, without recording or uploading them. `--snapshot path.png` explicitly saves a dashboard image. The official MediaPipe model downloads once if missing (about 6 MB); no new model or PyTorch dependency is needed. See [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python) for per-person segmentation output.

To download the model manually:

```sh
mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task -o models/pose_landmarker_lite.task
```

Run tests using an interpreter with the dependencies:

```sh
../Unfortunately/.venv-holistic/bin/python -m unittest discover -s tests -v
# Or .venv/bin/python after installing the dependencies there.
```

Tests cover proximity geometry, body overlap versus bounding-box overlap, the three-person cap, calibration and mouse coordinates, gain scaling, mute/stale output, camera failure, and the original modes. A simulated demo exercises scoring and rendering but does not test person detection; a recorded video can exercise detection without using the live camera. Verify partial-body recognition, placement and latency with the actual installation.

## JSON output

JSON prints roughly four times per second. `volume_percent` is the smoothed command after mute; `target_percent` is the raw target. `vibration_percent` and `pwm_value` remain as compatibility outputs. `target_box` contains normalized object coordinates. Each entry in `contributions` reports `person`, `share_percent`, `volume_percent`, `overlapping`, `counted` and `body_measured`; these contributions are before output smoothing and mute. `overlapping_people` counts all detected overlaps; the sidebar counts only those contributing to volume.

`tone_active` describes commanded playback, not measured speaker sound. Test mode marks `presence_bypassed: true` and reports unmeasured people/movement values as `null`. Exit emits a `stopped` event with zero output. Some libraries print diagnostics on stderr; consumers should parse JSON lines on stdout.
