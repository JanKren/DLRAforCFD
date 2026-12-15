"""Schematic of the test problems of Section 5 (paper/figures/problem_schematics.pdf).

Drawn at the printed width in the shared figure style (paper_style.py).  The
flow structures are not sketched by hand:

* (a) streamlines of the steady full-order flow at Re = 1000 (N = 128) in the
  mid-planes y = 1/2 and x = 1/2;
* (c) streamlines of the manufactured velocity itself (t = 0, plane y = 1/2);
* (d) streamlines of the frozen Re = 100 velocity of the scalar test (N = 64).

Text in the figure is limited to boundary conditions and labels; parameters
belong in the caption.

Inputs (environment overrides):
  DLRA_SCHEM_RE1000  steady Re=1000 FOM field  (track N, steady_p20, N=128)
  DLRA_SCHEM_RE100   frozen Re=100 velocity      (track J, N=64)
  DLRA_SCHEM_OUT     output PDF (a PNG preview is written next to it)
  DLRA_SCHEM_SCALAR  1 draws panel (d); default 0 since the scalar section was
                     cut (decision D5, 2026-12-03), and (b), (c) share the row
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_style as ps  # noqa: E402

TRACKS = os.environ.get('DLRA_TRACKS', '<repo>/experiments/paper_results')
F1000 = os.environ.get('DLRA_SCHEM_RE1000', TRACKS +
                       '/track_n_continuation_2026-09-24/steady_p20/data/akwp_fom_Re1000_N128.bin')
F100 = os.environ.get('DLRA_SCHEM_RE100', TRACKS +
                      '/track_j_heat_2026-09-24/data/velfield_Re100_N64.bin')
OUT = os.environ.get('DLRA_SCHEM_OUT',
                     os.path.join(HERE, '..', '..', 'paper', 'figures', 'problem_schematics.pdf'))

FS = 7.5                         # label size (pt); panel titles use the style's 8.5 pt
EDGE = '0.15'                    # visible cube edges
HIDDEN = '0.6'                   # hidden cube edges
LID = '0.86'                     # lid face
PLANE_Y = ps.BLUE                # plane y = 1/2 and its streamlines
PLANE_X = ps.PURPLE              # plane x = 1/2 and its streamlines
PROBE = ps.VERMILION             # centrelines of the profile comparison
HOT = ps.ORANGE                  # theta = 1

# oblique projection of the unit cube: x to the right, y into the page, z up
KX, KZ = 0.40, 0.23


def P(x, y, z):
    return np.asarray(x) + KX * np.asarray(y), np.asarray(z) + KZ * np.asarray(y)


# --------------------------------------------------------------------------- data
def read_field(fn):
    """Velocity of a write_field_bin file: header int[4] = {N, Re, 0, 0}, then for
    u, v, w a size_t count and the interior-face values, k fastest ([i, j, k])."""
    b = open(fn, 'rb').read()
    N = int(np.frombuffer(b[:16], dtype=np.int32)[0])
    off, comps = 16, []
    for _ in range(3):
        n = int(np.frombuffer(b[off:off + 8], dtype=np.uint64)[0])
        off += 8
        comps.append(np.frombuffer(b[off:off + 8 * n], dtype=np.float64))
        off += 8 * n
    u = comps[0].reshape(N - 1, N, N)
    v = comps[1].reshape(N, N - 1, N)
    w = comps[2].reshape(N, N, N - 1)
    return N, u, v, w


def to_centres(a, axis):
    """Average the face values (wall faces carry zero normal velocity) to cells."""
    pad = [(0, 0)] * 3
    pad[axis] = (1, 1)
    a = np.pad(a, pad)
    lo = [slice(None)] * 3
    hi = [slice(None)] * 3
    lo[axis] = slice(0, -1)
    hi[axis] = slice(1, None)
    return 0.5 * (a[tuple(lo)] + a[tuple(hi)])


def midplanes(fn):
    """Cell-centred in-plane velocities on y = 1/2 (u, w) and x = 1/2 (v, w)."""
    N, u, v, w = read_field(fn)
    uc, vc, wc = to_centres(u, 0), to_centres(v, 1), to_centres(w, 2)
    m = N // 2                       # N even: both mid-planes lie between cells
    yplane = {k: 0.5 * (f[:, m - 1, :] + f[:, m, :]) for k, f in (('u', uc), ('w', wc))}
    xplane = {k: 0.5 * (f[m - 1, :, :] + f[m, :, :]) for k, f in (('v', vc), ('w', wc))}
    c = (np.arange(N) + 0.5) / N
    return c, yplane, xplane


def mms_plane(n=161):
    """Manufactured velocity u = curl psi (t = 0) in the plane y = 1/2:
    psi = (c1 a(x)b(y)a(z), c2 b(x)a(y)a(z), c3 a(x)a(y)b(z)),
    a = sin^2(pi s), b = sin^2(pi s) sin(2 pi s)   (benchmark_dlra.cpp, mms)."""
    c1, c2, c3 = 0.1, -0.075, 0.0625
    a = lambda s: np.sin(np.pi * s) ** 2
    da = lambda s: np.pi * np.sin(2 * np.pi * s)
    b = lambda s: a(s) * np.sin(2 * np.pi * s)
    db = lambda s: da(s) * np.sin(2 * np.pi * s) + 2 * np.pi * a(s) * np.cos(2 * np.pi * s)
    s = np.linspace(0, 1, n)
    X, Z = np.meshgrid(s, s)             # rows: z, columns: x
    y = 0.5
    # u_x = d psi3/dy - d psi2/dz,  u_z = d psi2/dx - d psi1/dy
    ux = c3 * a(X) * da(y) * b(Z) - c2 * b(X) * a(y) * da(Z)
    uz = c2 * db(X) * a(y) * a(Z) - c1 * a(X) * db(y) * a(Z)
    return s, ux, uz


# ------------------------------------------------------------------- drawing aids
def streamlines(x, y, U, V, **kw):
    """Streamline polylines of a 2D field, seeded and integrated by streamplot."""
    f, a = plt.subplots()
    sp = a.streamplot(x, y, U, V, **kw)
    segs = sp.lines.get_segments()
    plt.close(f)
    lines, cur = [], None
    for s in segs:
        s = np.asarray(s)
        if len(s) > 2:               # one polyline per trajectory (uniform styling)
            if cur is not None:
                lines.append(np.array(cur))
                cur = None
            lines.append(s)
            continue
        if cur is not None and np.allclose(cur[-1], s[0]):   # two-point segments

            cur.append(s[1])
        else:
            if cur is not None:
                lines.append(np.array(cur))
            cur = [s[0], s[1]]
    if cur is not None:
        lines.append(np.array(cur))
    return [l for l in lines if len(l) > 8]


def arrow_on(ax, pts, color, lw, frac=0.5, ms=5.5):
    i = max(1, min(len(pts) - 2, int(frac * (len(pts) - 1))))
    ax.add_patch(FancyArrowPatch(pts[i - 1], pts[i + 1], arrowstyle='-|>', color=color,
                                 lw=0, mutation_scale=ms, shrinkA=0, shrinkB=0, zorder=4))


def draw_in_plane(ax, lines, plane, color, lw=0.7, alpha=1.0):
    """Map 2D streamlines of the plane y = 1/2 ('y') or x = 1/2 ('x') into the cube."""
    for n, l in enumerate(lines):
        if plane == 'y':
            X, Y = P(l[:, 0], 0.5, l[:, 1])
        else:
            X, Y = P(0.5, l[:, 0], l[:, 1])
        pts = np.column_stack([X, Y])
        ax.plot(X, Y, color=color, lw=lw, alpha=alpha, solid_capstyle='round', zorder=3)
        arrow_on(ax, pts, color, lw, frac=(0.22, 0.5, 0.78)[n % 3])   # staggered, not in a row


def segment(ax, a, b, **kw):
    X, Y = P(*np.array([a, b]).T)
    ax.plot(X, Y, **kw)


def face(ax, pts, **kw):
    X, Y = P(*np.array(pts).T)
    ax.add_patch(Polygon(np.column_stack([X, Y]), closed=True, **kw))


def cube(ax, top=None, planes=(), lw=0.8):
    """Unit cube: optional lid colour and translucent mid-planes behind the edges."""
    for p, col in planes:
        pts = ([(0, .5, 0), (1, .5, 0), (1, .5, 1), (0, .5, 1)] if p == 'y' else
               [(.5, 0, 0), (.5, 1, 0), (.5, 1, 1), (.5, 0, 1)])
        face(ax, pts, facecolor=col, alpha=0.12, edgecolor=col, lw=0.6, zorder=1)
    if top is not None:          # the lid hides (or, if translucent, dims) what lies below it
        face(ax, [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], facecolor=top,
             edgecolor='none', zorder=3.5)
    for a, b in [((0, 1, 0), (1, 1, 0)), ((0, 1, 0), (0, 0, 0)), ((0, 1, 0), (0, 1, 1))]:
        segment(ax, a, b, color=HIDDEN, lw=0.5, ls=(0, (3, 2)), zorder=2)
    for a, b in [((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (1, 0, 1)), ((1, 0, 1), (0, 0, 1)),
                 ((0, 0, 1), (0, 0, 0)), ((1, 0, 0), (1, 1, 0)), ((1, 1, 0), (1, 1, 1)),
                 ((1, 1, 1), (1, 0, 1)), ((0, 0, 1), (0, 1, 1)), ((0, 1, 1), (1, 1, 1))]:
        segment(ax, a, b, color=EDGE, lw=lw, solid_capstyle='round', zorder=5)


def cube_axes(fig, rect, xmax=1 + KX + 0.30):
    ax = fig.add_axes(rect)
    ax.set_aspect('equal')
    ax.set_xlim(-0.30, xmax)
    ax.set_ylim(-0.30, 1 + KZ + 0.30)
    ax.axis('off')
    return ax


def lid_arrow(ax, x0, x1, y=0.5, both=False, color='k'):
    (X0, Y0), (X1, Y1) = [P(x, y, 1) for x in (x0, x1)]
    ax.add_patch(FancyArrowPatch((float(X0), float(Y0)), (float(X1), float(Y1)),
                                 arrowstyle='<|-|>' if both else '-|>', color=color,
                                 lw=1.1, mutation_scale=7, shrinkA=0, shrinkB=0, zorder=6))


def title(ax, text, x=0.0, y=1.0):
    ax.text(x, y, text, transform=ax.transAxes, ha='left', va='top', fontsize=8.5)


def label(ax, xyz, text, dx=0.0, dy=0.0, color='k', **kw):
    X, Y = P(*xyz)
    kw.setdefault('ha', 'center')
    kw.setdefault('va', 'center')
    ax.text(float(X) + dx, float(Y) + dy, text, fontsize=FS, color=color, **kw)


def triad(ax, o=(-0.30, -0.22), L=0.15):
    dirs = {'x': (1, 0), 'y': (KX / np.hypot(KX, KZ), KZ / np.hypot(KX, KZ)), 'z': (0, 1)}
    for k, (dx, dy) in dirs.items():
        ax.add_patch(FancyArrowPatch(o, (o[0] + L * dx, o[1] + L * dy), arrowstyle='-|>',
                                     color='0.3', lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0))
        ax.text(o[0] + 1.32 * L * dx, o[1] + 1.32 * L * dy, f'${k}$', fontsize=FS - 0.5,
                color='0.3', ha='center', va='center')


def slice_axes(fig, rect, xlab):
    ax = fig.add_axes(rect)
    ax.set_aspect('equal')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.tick_params(labelsize=FS - 0.5, length=2, pad=1.5)
    ax.grid(False)
    ax.set_xlabel(xlab, fontsize=FS, labelpad=-4)
    ax.set_ylabel('$z$', fontsize=FS, labelpad=-2, rotation=0, va='center')
    return ax


# --------------------------------------------------------------------------- figure
def main():
    ps.apply()
    # printed at 0.8 of the text width (paper, 2026-12-13): drawn at that width and height
    fig = plt.figure(figsize=ps.size(0.8 * 4.35, width=0.8 * ps.TEXT_WIDTH))

    # ---- (a) lid-driven cavity: cube with the two mid-planes and the centrelines
    c128, Y1000, X1000 = midplanes(F1000)
    a3 = cube_axes(fig, [0.0, 0.47, 0.36, 0.50])
    cube(a3, top=LID, planes=[('y', PLANE_Y), ('x', PLANE_X)])
    segment(a3, (.5, .5, 0), (.5, .5, 1), color=PROBE, lw=0.9, ls=(0, (5, 1.5, 1, 1.5)), zorder=3)
    segment(a3, (0, .5, .5), (1, .5, .5), color=PROBE, lw=0.9, ls=(0, (5, 1.5, 1, 1.5)), zorder=3)
    lid_arrow(a3, 0.22, 0.78)
    label(a3, (0.5, 1.0, 1.0), r'lid  $\mathbf{u}=(1,0,0)$', dy=0.11)
    label(a3, (0.5, 0.0, 0.0), r'walls at rest, $\mathbf{u}=\mathbf{0}$', dy=-0.10)
    label(a3, (0.5, 0.5, 0.0), r'$u(z)$', dx=0.02, dy=-0.06, color=PROBE, ha='left')
    label(a3, (1.0, 0.5, 0.5), r'$w(x)$', dx=0.24, color=PROBE, ha='left')
    triad(a3)
    title(a3, '(a) Lid-driven cavity', x=0.02, y=1.0)

    # slice y = 1/2: primary vortex and corner eddies
    ay = slice_axes(fig, [0.43, 0.555, 0.235, 0.36], '$x$')
    ay.set_facecolor((*matplotlib.colors.to_rgb(PLANE_Y), 0.06))
    U, W = Y1000['u'].T, Y1000['w'].T                     # rows: z
    spd = np.hypot(U, W)
    ay.streamplot(c128, c128, U, W, density=1.25, color=PLANE_Y, arrowsize=0.55,
                  linewidth=0.3 + 1.0 * spd / spd.max(), minlength=0.12)
    eddies = np.array([[0.95, 0.04], [0.04, 0.04], [0.06, 0.94], [0.88, 0.09], [0.08, 0.10]])
    ay.streamplot(c128, c128, U, W, start_points=eddies, color=PLANE_Y, linewidth=0.35,
                  arrowsize=0.45, integration_direction='both', density=3)
    for xy in [(0.5, 0, 0.5, 1), (0, 0.5, 1, 0.5)]:
        ay.plot(xy[0::2], xy[1::2], color=PROBE, lw=0.9, ls=(0, (5, 1.5, 1, 1.5)))
    ay.plot([0, 1], [1, 1], color='k', lw=2.0, solid_capstyle='butt', clip_on=False)
    ay.add_patch(FancyArrowPatch((0.30, 1.06), (0.70, 1.06), arrowstyle='-|>', color='k', lw=1.0,
                                 mutation_scale=7, clip_on=False, transform=ay.transData))
    ay.set_title(r'plane $y=\frac{1}{2}$', fontsize=FS, loc='center', pad=13, color=PLANE_Y)

    # slice x = 1/2: the weak spanwise part of the flow; the lid moves out of the page
    ax_ = slice_axes(fig, [0.735, 0.555, 0.235, 0.36], '$y$')
    ax_.set_facecolor((*matplotlib.colors.to_rgb(PLANE_X), 0.06))
    V, W2 = X1000['v'].T, X1000['w'].T
    spd = np.hypot(V, W2)
    ax_.streamplot(c128, c128, V, W2, density=1.25, color=PLANE_X, arrowsize=0.55,
                   linewidth=0.3 + 1.0 * spd / spd.max(), minlength=0.12)
    ax_.plot([0.5, 0.5], [0, 1], color=PROBE, lw=0.9, ls=(0, (5, 1.5, 1, 1.5)))
    ax_.plot([0, 1], [1, 1], color='k', lw=2.0, solid_capstyle='butt', clip_on=False)
    for xc in (0.25, 0.5, 0.75):
        ax_.add_patch(Circle((xc, 1.06), 0.026, facecolor='white', edgecolor='k', lw=0.6,
                             clip_on=False, transform=ax_.transData))
        ax_.plot([xc], [1.06], marker='.', ms=1.8, color='k', clip_on=False)
    ax_.set_title(r'plane $x=\frac{1}{2}$', fontsize=FS, loc='center', pad=13, color=PLANE_X)

    scalar = os.environ.get('DLRA_SCHEM_SCALAR', '0') == '1'
    rect_b = [0.0, 0.0, 0.37, 0.44] if scalar else [0.03, 0.0, 0.47, 0.44]
    rect_c = [0.37, 0.0, 0.315, 0.44] if scalar else [0.56, 0.0, 0.40, 0.44]

    # ---- (b) oscillating lid
    b = cube_axes(fig, rect_b, xmax=2.05)
    delta = 0.056                                          # sqrt(2 nu / omega), Re = 100, T_p = 1
    for pts in ([(0, 0, 1 - delta), (1, 0, 1 - delta), (1, 0, 1), (0, 0, 1)],
                [(1, 0, 1 - delta), (1, 1, 1 - delta), (1, 1, 1), (1, 0, 1)]):
        face(b, pts, facecolor='0.45', alpha=0.45, edgecolor='none', zorder=2)
    cube(b, top=LID)
    lid_arrow(b, 0.25, 0.75, both=True)
    label(b, (0.5, 1.0, 1.0), r'lid  $\mathbf{u}=(U_{\mathrm{lid}}(t),0,0)$', dy=0.11)
    X, Y = P(1.0, 0.5, 1 - delta / 2)
    b.annotate('Stokes layer', xy=(float(X), float(Y)), xytext=(1.55, 0.92),
               fontsize=FS, ha='left', va='center',
               arrowprops=dict(arrowstyle='-', lw=0.5, color='0.3', shrinkA=1, shrinkB=0))
    ins = b.inset_axes([1.55, 0.18, 0.47, 0.34], transform=b.transData)
    t = np.linspace(0, 2, 200)
    ins.plot(t, np.sin(2 * np.pi * t), color='k', lw=0.8)
    ins.axhline(0, color='0.5', lw=0.4)
    ins.set_xticks([1], ['$T_p$'])
    ins.set_yticks([])
    ins.tick_params(labelsize=FS - 0.5, length=2, pad=1)
    for s in ('top', 'right', 'left'):
        ins.spines[s].set_visible(False)
    ins.grid(False)
    ins.patch.set_alpha(0)
    ins.set_title(r'$U_{\mathrm{lid}}(t)$', fontsize=FS - 0.5, pad=1)
    title(b, '(b) Oscillating lid', x=0.02, y=1.05)   # clear of the lid label (2026-12-15)

    # ---- (c) manufactured solution: no lid, smooth three-component flow
    c = cube_axes(fig, rect_c)
    cube(c, planes=[('y', PLANE_Y)])
    s, ux, uz = mms_plane()
    seeds = [(x, 0.5) for x in (0.07, 0.12, 0.18, 0.82, 0.88, 0.93)]   # nested, about both cells
    draw_in_plane(c, streamlines(s, s, ux, uz, start_points=seeds, density=8, minlength=0.05,
                                 integration_direction='both'), 'y', PLANE_Y, lw=0.7)
    label(c, (0.5, 1.0, 1.0), r'no lid; body force', dy=0.11)
    label(c, (0.5, 0.0, 0.0), r'all walls $\mathbf{u}=\mathbf{0}$', dy=-0.10)
    title(c, '(c) Manufactured solution', x=0.02, y=1.05)   # level with (b)

    # ---- (d) passive scalar in the frozen Re = 100 flow
    if not scalar:
        return save(fig)
    d = cube_axes(fig, [0.685, 0.0, 0.315, 0.44])
    cube(d, top=matplotlib.colors.to_rgba(HOT, 0.65), planes=[('y', PLANE_Y)])
    c64, Y100, _ = midplanes(F100)
    seeds = [(0.62, z) for z in (0.62, 0.46, 0.30, 0.14)]              # nested, about the vortex
    draw_in_plane(d, streamlines(c64, c64, Y100['u'].T, Y100['w'].T, start_points=seeds,
                                 density=4, minlength=0.05, integration_direction='both'),
                  'y', PLANE_Y, lw=0.7, alpha=0.9)
    label(d, (0.5, 1.0, 1.0), r'lid  $\theta=1$', dy=0.11)
    label(d, (0.5, 0.0, 0.0), r'other walls $\theta=0$', dy=-0.10)
    title(d, '(d) Passive scalar', x=0.02, y=1.0)
    return save(fig)


def save(fig):
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(os.environ.get('DLRA_SCHEM_PNG', os.path.splitext(OUT)[0] + '_preview.png'), dpi=200)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
