"""Render an offline, fixed-scale 3D clip with per-segment reconstruction provenance."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .schema import MISSING, OBSERVED, ALIGNED, FILLED

CHAINS = (
    ('Pelvis', 'Trunk', 'HeadNeck'), ('Trunk', 'LUpperArm', 'LForearm', 'LHand'),
    ('Trunk', 'RUpperArm', 'RForearm', 'RHand'), ('Pelvis', 'LThigh', 'LShank', 'LFoot'),
    ('Pelvis', 'RThigh', 'RShank', 'RFoot'),
)
COLORS = {MISSING: '#b7bdc4', OBSERVED: '#17678a', ALIGNED: '#7bb2c3', FILLED: '#df7321'}


def _limits(pos):
    finite = pos[np.isfinite(pos).all(axis=-1)]
    if not len(finite):
        # An entirely missing clip is still inspectable in the source matrix.
        return np.zeros(3), 1.
    low, high = np.min(finite, axis=0), np.max(finite, axis=0)
    center = low + (high - low) / 2
    return center, max(.25, np.max(high - low) * .55)


def render_clip(data, output: Path, start=0., duration=3., stride=1):
    """Write a GIF for [start,start+duration), relative to the bag start, sampling every stride frames."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from PIL import GifImagePlugin, Image
    from scipy.spatial.transform import Rotation

    path = Path(output)
    if path.suffix.lower() != '.gif':
        raise ValueError('Preview output must end in .gif')
    if path.exists():
        raise FileExistsError(f'Preview already exists: {path}')
    if not np.isfinite(start) or start < 0 or not np.isfinite(duration) or duration <= 0:
        raise ValueError('Preview requires a nonnegative start and positive duration in seconds')
    if isinstance(stride, (bool, np.bool_)) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError('Preview stride must be a positive frame count')
    clock = np.asarray(data['time_ns'])
    relative = clock - clock[0]
    begin_ns, end_ns = round(start * 1e9), round((start + duration) * 1e9)
    start_idx, end_idx = np.searchsorted(relative, [begin_ns, end_ns])
    frames = np.arange(start_idx, end_idx, stride)
    if not len(frames):
        raise ValueError('No frames in the requested preview interval')
    repaired = 'filled_pos' in data
    pkey, qkey = ('filled_pos', 'filled_quat') if repaired else ('mocap_pos', 'mocap_quat')
    skey = 'filled_' if repaired else ''
    positions, rotations = data[pkey], data[qkey]
    ps, qs = data[skey + 'pos_source'], data[skey + 'rot_source']
    names = [str(s) for s in data['segment_names']]
    edges = [(names.index(a), names.index(b)) for chain in CHAINS for a,b in zip(chain,chain[1:])]
    center, radius = _limits(positions[start_idx:end_idx])
    fig = Figure(figsize=(9., 5.2), dpi=95)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([.015, .14, .67, .77], projection='3d')
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlabel='x (m)', ylabel='y (m)', zlabel='z (m)')
    for index, setter in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
        setter(center[index] - radius, center[index] + radius)
    ax.view_init(elev=17, azim=-62)
    ax.tick_params(labelsize=8, pad=0)
    time_label = fig.text(.05, .943, '', fontsize=13, fontweight='bold')
    lines = [ax.plot([], [], [], linewidth=2)[0] for _ in edges]
    dots = {k: ax.plot([], [], [], linestyle='', marker='o', color=COLORS[k], markersize=4.8)[0]
            for k in (OBSERVED, ALIGNED, FILLED)}
    # Draw the repaired local axes at the known position. All attitude repairs also appear in the table.
    arrow_lines = [ax.plot([], [], [], color=color, linewidth=1.3)[0]
                   for color in ('#b13b32', '#47834f', '#405aa1')]
    table = fig.add_axes([.806, .175, .107, .69])
    colormap = ListedColormap([COLORS[i] for i in range(4)])
    cells = table.imshow(np.zeros((len(names), 2)), cmap=colormap,
                         norm=BoundaryNorm(np.arange(-.5, 4.5), 4), interpolation='nearest', aspect='auto')
    table.set_xticks([0,1], labels=['XYZ', 'Rot.'])
    table.set_yticks(np.arange(len(names)), labels=names)
    table.tick_params(axis='both', which='major', length=0, labelsize=8, pad=4)
    table.set_title('Pose source', fontsize=10, pad=6)
    legend = [Line2D([], [], color=COLORS[k], marker='s', linestyle='', label=name) for k,name in
              [(OBSERVED, 'Observed'), (ALIGNED, 'Time-aligned'), (FILLED, 'Repaired'), (MISSING, 'Missing')]]
    fig.legend(handles=legend, loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(.5, .02), handletextpad=.3, columnspacing=1.8, fontsize=9)

    def draw(i):
        p, q = positions[i], rotations[i]
        for (a,b), line in zip(edges, lines):
            pair = p[[a,b]]
            line.set_data_3d(*pair.T)
            color = COLORS[FILLED] if FILLED in (ps[i,a],ps[i,b]) else '#55717c'
            line.set_color(color)
        for source, artist in dots.items():
            artist.set_data_3d(*p[ps[i] == source].T)
        active = (qs[i] == FILLED) & (ps[i] != MISSING) & np.isfinite(q).all(axis=1)
        ids = np.flatnonzero(active)
        axes = Rotation.from_quat(q[ids]).as_matrix() if len(ids) else np.empty((0,3,3))
        for k, artist in enumerate(arrow_lines):
            segments = np.full((len(ids), 3, 3), np.nan)
            segments[:, 0] = p[ids]
            segments[:, 1] = p[ids] + .15 * radius * axes[:,:,k]
            artist.set_data_3d(*segments.reshape(-1, 3).T)
        cells.set_data(np.column_stack([ps[i], qs[i]]))
        time_label.set_text(f'Trial time  {relative[i] * 1e-9:.3f} s')
        canvas.draw()
        return Image.fromarray(np.asarray(canvas.buffer_rgba())).convert('RGB').quantize(colors=128)

    path.parent.mkdir(parents=True, exist_ok=True)
    frame_duration_ms = max(10, round(1000 * stride / float(data['sample_rate_hz'])))
    # Encode one frame at a time so a long audit clip need not fit in memory as uncompressed RGBA.
    with TemporaryDirectory(prefix='.preview-', dir=path.parent) as temp:
        stage = Path(temp) / 'clip.gif'
        with stage.open('wb') as fp:
            for count, frame in enumerate(frames):
                im = draw(frame)
                if count == 0:
                    blocks, _ = GifImagePlugin.getheader(im, info={'loop': 0})
                    fp.writelines(blocks)
                fp.writelines(GifImagePlugin.getdata(im, duration=frame_duration_ms,
                                                      include_color_table=count > 0))
            fp.write(b';')
        os.link(stage, path)
    return path
