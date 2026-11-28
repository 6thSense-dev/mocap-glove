"""Store a labelled reference image for each pose test configuration."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory


_PROFILE_ID = re.compile(r'[a-f0-9]{32}\Z')
ALL_RECEIVER_PORTS = (1, 2, 3, 4, 5)
REFERENCE_NAME = 'hardware-reference.jpg'
PROFILE_NAME = 'hardware-profile.json'


def receiver_ports(value=None):
    if value is None:
        return ALL_RECEIVER_PORTS
    if (not isinstance(value, (list, tuple)) or not 1 <= len(value) <= len(ALL_RECEIVER_PORTS)
            or any(type(port) is not int or port not in ALL_RECEIVER_PORTS for port in value)
            or len(set(value)) != len(value)):
        raise ValueError('Select one to five different receiver ports.')
    return tuple(sorted(value))


def profile_points(value, ports=None):
    expected = {str(port) for port in (0, *receiver_ports(ports))}
    if not isinstance(value, dict) or value.keys() != expected:
        raise ValueError('Mark each selected receiver center and the transmitter.')
    points = {}
    for port, point in value.items():
        if (not isinstance(point, list) or len(point) != 2
                or any(type(v) not in (int, float) or not 0 <= v <= 1 or not math.isfinite(v) for v in point)):
            raise ValueError('Place each mark inside the frozen photo.')
        points[port] = point
    if len({tuple(point) for point in points.values()}) != len(expected):
        raise ValueError('Mark a separate center for each part.')
    return points


@dataclass(frozen=True)
class HardwareProfile:
    folder: Path
    data: dict

    @property
    def ports(self):
        return receiver_ports(self.data.get('ports'))

    @property
    def summary(self):
        return {**{key: self.data[key] for key in ('id', 'name', 'hand')}, 'ports': list(self.ports)}

    def snapshot(self, folder):
        jpeg = (self.folder / REFERENCE_NAME).read_bytes()
        (folder / REFERENCE_NAME).write_bytes(jpeg)
        (folder / PROFILE_NAME).write_text(json.dumps(self.data, allow_nan=False) + '\n', encoding='utf-8')


def load_profile(root, ident):
    if not isinstance(ident, str) or not _PROFILE_ID.fullmatch(ident):
        return None
    folder = root / ident
    manifest, reference = folder / PROFILE_NAME, folder / REFERENCE_NAME
    if folder.is_symlink() or manifest.is_symlink() or reference.is_symlink() or not reference.is_file():
        return None
    try:
        data = json.loads(manifest.read_text(encoding='utf-8'))
        if (not isinstance(data, dict) or data.get('format_version') != 1 or data.get('id') != ident
                or data.get('hand') not in ('left', 'right') or not isinstance(data.get('name'), str)):
            return None
        profile_points(data.get('points'), data.get('ports'))
    except (OSError, ValueError):
        return None
    return HardwareProfile(folder, data)


def available_profiles(root):
    if not root.is_dir():
        return []
    profiles = [profile for path in root.iterdir() if (profile := load_profile(root, path.name)) is not None]
    profiles.sort(key=lambda profile: profile.folder.stat().st_mtime_ns, reverse=True)
    return [profile.summary for profile in profiles]


def save_profile(root, ident, hand, name, points, jpeg, *, ports=None):
    ports = receiver_ports(ports)
    points = profile_points(points, ports)
    if not isinstance(name, str) or len(name.strip()) > 80:
        raise ValueError('Enter a setup name of up to 80 characters.')
    if not name.strip():
        taken = {profile['name'] for profile in available_profiles(root)}
        counter = 1
        while f'Setup {counter}' in taken:
            counter += 1
        name = f'Setup {counter}'
    data = dict(format_version=1, id=ident, name=name.strip(), hand=hand, points=points, ports=list(ports))
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    folder = root / ident
    with TemporaryDirectory(dir=root) as temporary:
        staging = Path(temporary) / 'reference'
        staging.mkdir(mode=0o700)
        (staging / REFERENCE_NAME).write_bytes(jpeg)
        (staging / PROFILE_NAME).write_text(json.dumps(data, allow_nan=False) + '\n', encoding='utf-8')
        staging.rename(folder)
    return HardwareProfile(folder, data)
