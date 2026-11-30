import numpy as np
import pytest
from PIL import Image

from dataset_interpolate.repair_preview import render_clip
from dataset_interpolate.schema import FILLED, MISSING, OBSERVED, SEGMENTS


def test_preview_renders_timed_multiframe_gif(tmp_path):
    n = 7
    coords = np.zeros((n,len(SEGMENTS),3))
    coords[:,:,1] = np.linspace(0., .3, len(SEGMENTS))
    coords[:,:,2] = np.linspace(0., 1., len(SEGMENTS)) + np.arange(n)[:,None] / 10
    flags = np.full(coords.shape[:2], OBSERVED, dtype=np.uint8)
    flags[2:5,0] = FILLED
    rotations = np.zeros((*flags.shape,4))
    rotations[:,:,3] = 1.
    data = {'time_ns': np.arange(n, dtype=np.int64)*20_000_000, 'sample_rate_hz': np.array(50.),
            'filled_pos': coords, 'filled_quat': rotations, 'filled_pos_source': flags,
            'filled_rot_source': flags.copy(), 'segment_names': np.asarray(SEGMENTS)}
    flags[2:5,2] = MISSING
    coords[2:5,2] = np.nan
    path = tmp_path / 'subdir' / 'flagged.gif'
    render_clip(data, path, .02, .10, 2)
    with Image.open(path) as im:
        assert im.n_frames == 3 and im.info['duration'] == 40
        im.seek(0)
        first = im.convert('RGB').tobytes()
        im.seek(2)
        assert first != im.convert('RGB').tobytes()
    with pytest.raises(FileExistsError):
        render_clip(data, path)
    with pytest.raises(ValueError, match='No frames'):
        render_clip(data, tmp_path / 'absent.gif', 7., 1., 1)
    assert not (tmp_path / 'absent.gif').exists()
