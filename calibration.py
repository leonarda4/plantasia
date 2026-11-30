"""Save the manually drawn target per camera or video source."""
import json
from pathlib import Path

from proximity import TargetBox

DEFAULT_CALIBRATION = Path(__file__).parent / ".runtime" / "targets.json"


class CalibrationStore:
    def __init__(self, path, source):
        self.path = Path(path)
        self.source = source

    def _read(self):
        if not self.path.exists():
            return {"version": 1, "sources": {}}
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot read target calibration {self.path}: {error}") from error
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("sources"), dict):
            raise ValueError(f"Invalid target calibration: {self.path}")
        return data

    def load(self, shape):
        entry = self._read()["sources"].get(self.source)
        if entry is None:
            return None
        try:
            box = TargetBox(*entry["box"])
            width, height = entry["frame_size"]
            if width <= 0 or height <= 0:
                raise ValueError("Invalid saved frame size")
            if abs((width / height) / (shape[1] / shape[0]) - 1) > 0.01:
                raise ValueError("Camera aspect ratio changed; draw the target again")
            return box
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
            raise ValueError(f"Cannot reuse saved target: {error}") from error

    def save(self, box, shape):
        data = self._read()
        if box is None:
            data["sources"].pop(self.source, None)
        else:
            data["sources"][self.source] = {"box": box.values, "frame_size": [shape[1], shape[0]]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(self.path)
