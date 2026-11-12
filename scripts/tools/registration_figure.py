"""Crossing-registration figure for the FiberCount manuscript (Figure 4).

Registration decides, at every skeleton junction, which arm continues which fiber.
Panels a-d run the retained linker (cottoncross/linking.py, byte-identical to the
version behind the archived benchmark records) on rasterized idealized fibers, so
every junction region, port, cost and trace drawn here is what the code produces.
Panel e re-reads the archived committed-pair accuracy of the three BCFX-Net seeds.
No network is run; the crossing-heatmap peak in the acute example is a Gaussian placed
at the geometric crossing, standing in for the predicted heatmap.

    python -X utf8 scripts/tools/registration_figure.py
"""
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cottoncross import linking  # noqa: E402
from cottoncross.topology import branch_count, match_ports, prune_spurs, zhang_suen  # noqa: E402

OUT = ROOT/'docs/figures'
NAME = 'Figure_registration'
EVIDENCE = ROOT/'results/paper_cea/registration'
# Linker settings of the archived benchmark (configs/linker.json of source tree
# 16439b10): the angle_joint mode, which neither uses embeddings nor abstains.
COSTS = dict(angle=1.0, embedding=0.6, intensity=0.25, support=0.2, overlap=0.0,
             moments=0.1, unmatched=0.9)
UNMATCHED, ANGLE_LIMIT, METHOD = 0.9, 40.0, 'angle_joint'
WIDTH = 3  # rendered fiber width, pixels

INK, MUTED, FAINT, BODY = '#222222', '#666666', '#B8BDC2', '#DCDFE2'
REGION = '#8C96A0'
IDENT = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']  # Okabe-Ito; traced identities
BCFX = '#007A87'                                       # BCFX-Net, as in Figures 5-7
LAYOUTS = dict(cross='Crossing', orthogonal='Orthogonal', near_miss='Near miss',
               multi='Multiple fibers', random='Random', acute='Acute', parallel='Parallel')

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 6, 'text.color': INK, 'axes.edgecolor': INK,
    'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'axes.linewidth': .5, 'xtick.major.width': .5, 'ytick.major.width': .5,
    'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.labelsize': 5.5,
    'ytick.labelsize': 5.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold'})


# ----------------------------------------------------------------------------- geometry
def line(p, q, n=240):
    t = np.linspace(0, 1, n)[:, None]
    return (1-t)*np.asarray(p, float) + t*np.asarray(q, float)


def rot(curve, degrees, centre):
    a = np.deg2rad(degrees)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.asarray(curve) - centre) @ r.T + centre


def raster(curves, shape, values=None):
    binary = np.zeros(shape, np.uint8)
    gray = np.full(shape, 30, np.uint8)
    for k, c in enumerate(curves):
        pts = [np.rint(c).astype(np.int32)]
        cv2.polylines(binary, pts, False, 1, WIDTH, cv2.LINE_8)
        layer = np.zeros(shape, np.uint8)
        cv2.polylines(layer, pts, False, int(values[k] if values else 200), WIDTH, cv2.LINE_8)
        gray = np.maximum(gray, layer)
    return binary, gray


def peak_map(shape, points, sigma=3.2):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    heat = np.zeros(shape)
    for x, y in points:
        heat = np.maximum(heat, np.exp(-((xx-x)**2+(yy-y)**2)/(2*sigma**2)))
    return heat


def scenes():
    c = np.array([60., 60.])
    x = np.linspace(16, 104, 400)
    s = np.linspace(-0.93*np.pi, 0.93*np.pi, 900)
    up = lambda t: np.where(t < .3, 22*(.3-t)/.3, np.where(t > .7, 22*(t-.7)/.3, 0.))
    t = np.linspace(0, 1, 400)
    base = rot(line((6, 60), (114, 60)), -18, c)
    acute = rot(line((4, 60), (116, 60)), -15, c)
    hub = rot(line((8, 60), (112, 60)), 10, c)
    return dict(
        x=dict(title='X crossing', curves=[base, rot(base, 62, c)]),
        acute=dict(title='Acute crossing', curves=[acute, rot(acute, 30, c)],
                   peaks=[tuple(c)], values=[205, 150]),
        repeat=dict(title='Repeated crossing',
                    curves=[line((6, 60), (114, 60)),
                            np.stack([x, 60+26*np.sin(np.pi*(x-38)/44)], 1)]),
        loop=dict(title='Self-crossing loop',
                  curves=[np.stack([60+15*(s-1.9*np.sin(s)), 50-15*1.9*np.cos(s)], 1)]),
        end=dict(title='Fiber end at fiber',
                 curves=[rot(line((6, 70), (114, 70)), -8, c), line((52, 10), (58, 66))]),
        hub=dict(title='Three-fiber hub', curves=[hub, rot(hub, 60, c), rot(hub, 120, c)]),
        shared=dict(title='Shared strand',
                    curves=[np.stack([6+108*t, 60-up(t)], 1), np.stack([6+108*t, 60+up(t)], 1)]),
    )


def wide_repeat():
    x = np.linspace(30, 210, 600)
    return dict(title='Repeated crossing', curves=[line((8, 50), (232, 50), 600),
                                                   np.stack([x, 50+34*np.sin(np.pi*(x-75)/90)], 1)])


def run(scene, shape=(120, 120)):
    binary, gray = raster(scene['curves'], shape, scene.get('values'))
    pred = dict(joint=peak_map(shape, scene['peaks'])) if scene.get('peaks') else None
    _, graph = linking.analyze(binary, gray, pred, method=METHOD, costs=COSTS,
                               margin_threshold=0.0, angle_limit=ANGLE_LIMIT)
    _, _, regions, _, _ = linking.extract_graph(binary, 4, 8, pred and pred['joint'])
    trees = [cKDTree(c) for c in scene['curves']]
    for f in graph['fibers']:
        p = np.asarray(f['points_xy'])
        d = np.stack([tree.query(p)[0] for tree in trees])
        near = d.min(0) < 3
        votes = np.bincount(np.argmin(d, 0)[near], minlength=len(trees))
        f['truth'], f['purity'] = int(np.argmax(votes)), float(votes.max()/max(votes.sum(), 1))
    order = sorted(range(len(graph['fibers'])),
                   key=lambda i: (graph['fibers'][i]['truth'], -graph['fibers'][i]['length_pixels']))
    for colour, i in enumerate(order):
        graph['fibers'][i]['colour'] = IDENT[colour % len(IDENT)]
    return dict(scene, binary=binary, gray=gray, graph=graph, regions=regions > 0, pred=pred)


def check(results):
    """The figure states these outcomes; fail loudly if the linker stops producing them."""
    expect = dict(x=([4], 2), acute=([4], 2), repeat=([4, 4], 2), loop=([4], 1),
                  end=([3], 2), hub=([6], 3), shared=([3, 3], 3))
    for key, (degrees, traces) in expect.items():
        g = results[key]['graph']
        assert sorted(j['degree'] for j in g['joints']) == degrees, (key, g['joints'])
        assert len(g['fibers']) == traces, (key, len(g['fibers']))
        assert all(f['purity'] > .97 for f in g['fibers']), key
    # The learned peak is what turns the acute crossing into one junction region.
    plain = run(dict(results['acute'], peaks=None))
    assert ndi.label(plain['regions'])[1] == 2 and len(plain['graph']['fibers']) == 4
    shared = results['shared']['graph']
    assert sorted(f['truth'] for f in shared['fibers']) == [0, 1, 1]
    return dict(acute_without_peak=dict(regions=2, traces=4))


# ----------------------------------------------------------------------------- matching
def matchings(cost, unmatched):
    """Every admissible matching with an unmatched option, cheapest first."""
    n = len(cost)

    def rec(free):
        if not free:
            yield 0., (), ()
            return
        i, rest = free[0], free[1:]
        for c, p, u in rec(rest):
            yield c + unmatched, p, (i,)+u
        for j in rest:
            if np.isfinite(cost[i, j]):
                for c, p, u in rec(tuple(k for k in rest if k != j)):
                    yield c + float(cost[i, j]), ((i, j),)+p, u
    return sorted(rec(tuple(range(n))), key=lambda s: (s[0], s[1], s[2]))


def junction_detail(result):
    binary, gray, pred = result['binary'], result['gray'], result['pred']
    sk, segments, labels, centres, _ = linking.extract_graph(binary, 4, 8, pred['joint'])
    ports = linking.collect_ports(segments, labels, centres, gray, None)
    (j, centre), = centres.items()
    plist = ports[j]
    cost, terms = linking.pair_costs(plist, centre, binary, None, None, METHOD,
                                     ANGLE_LIMIT, COSTS)
    # Number ports clockwise from the upper left so b and c read the same way.
    angle = [np.arctan2(p['point_yx'][0]-centre[0], p['point_yx'][1]-centre[1]) for p in plist]
    order = sorted(range(len(plist)), key=lambda i: (angle[i]+np.pi) % (2*np.pi))
    plist = [plist[i] for i in order]
    cost = cost[np.ix_(order, order)]
    solutions = matchings(cost, UNMATCHED)
    reference = match_ports(cost, UNMATCHED, 0.0)
    assert abs(solutions[0][0]-reference['cost']) < 1e-9
    assert abs((solutions[1][0]-solutions[0][0])-reference['margin']) < 1e-9
    candidates = (branch_count(prune_spurs(zhang_suen(binary), 6)) >= 3)
    dilation = ndi.binary_dilation(candidates, iterations=4)
    return dict(skeleton=sk, candidates=candidates, dilation=dilation, region=labels == j,
                centre=centre, ports=plist, cost=cost, solutions=solutions,
                margin=reference['margin'], segments=segments)


# ----------------------------------------------------------------------------- evidence
def archived_pairing():
    rows, hashes = defaultdict(dict), {}
    for seed in (42, 43, 44):
        tag = f'bcfxnet_s{seed}'
        path = ROOT/'results'/tag/'segmentation/per_image.json'
        hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        metrics = json.loads((path.parent/'metrics.json').read_text())
        assert metrics['method'] == METHOD and metrics['pairing']['abstention_rate'] == 0
        records = json.loads(path.read_text())
        assert len(records) == 512
        groups = defaultdict(lambda: [0, 0])
        for r in records:
            p = r['pairing']
            for key in ('all', r['case'], 'multi_cross' if r['true_crossings'] >= 2 else 'few_cross'):
                groups[key][0] += p['correct_pairs']
                groups[key][1] += p['committed_pairs']
        assert groups['all'][1] == metrics['pairing']['committed_pairs']
        for key, (correct, committed) in groups.items():
            if committed:
                rows[key][seed] = dict(accuracy=correct/committed, committed=committed)
        rows['instance_f1'][seed] = dict(accuracy=metrics['instances']['f1'], committed=None)
    summary = {}
    for key, seeds in rows.items():
        values = [seeds[s]['accuracy'] for s in (42, 43, 44)]
        committed = [seeds[s]['committed'] for s in (42, 43, 44)]
        summary[key] = dict(per_seed=values, mean=float(np.mean(values)),
                            sd=float(np.std(values, ddof=1)),
                            committed_per_seed=committed)
    return summary, hashes


# ----------------------------------------------------------------------------- drawing
FIG_W, FIG_H = 155.0, 150.0


def axes_mm(fig, x, top, w, h, **kw):
    return fig.add_axes([x/FIG_W, 1-(top+h)/FIG_H, w/FIG_W, h/FIG_H], **kw)


def letter(fig, x, top, char, title):
    fig.text(x/FIG_W, 1-top/FIG_H, char, fontsize=8, fontweight='bold', va='top', ha='left')
    fig.text((x+3.2)/FIG_W, 1-(top+.35)/FIG_H, title, fontsize=6.5, va='top', ha='left')


def blank(ax, shape):
    ax.set_xlim(0, shape[1]); ax.set_ylim(shape[0], 0)
    ax.set_aspect('equal'); ax.axis('off')


def smooth(points, sigma=1.2):
    """Display-only smoothing of a skeleton polyline; endpoints stay where they are."""
    p = np.asarray(points, float)
    if len(p) < 5:
        return p
    q = ndi.gaussian_filter1d(p, sigma, axis=0, mode='nearest')
    q[0], q[-1] = p[0], p[-1]
    return q


def draw_scene(ax, result, lw=1.0, body=2.6, ports=True, peaks=True):
    shape = result['binary'].shape
    blank(ax, shape)
    for c in result['curves']:
        ax.plot(c[:, 0], c[:, 1], color=BODY, lw=body, solid_capstyle='round', zorder=1)
    ax.contourf(result['regions'].astype(float), levels=[.5, 1.5], colors=[REGION],
                alpha=.30, zorder=2)
    ax.contour(result['regions'].astype(float), levels=[.5], colors=[REGION],
               linewidths=.35, zorder=2)
    if peaks and result.get('peaks'):
        for x, y in result['peaks']:
            ax.add_patch(Circle((x, y), 10, fill=False, ls=(0, (1.6, 1.2)), lw=.5,
                                ec=INK, zorder=4))
    for f in result['graph']['fibers']:
        p = smooth(f['points_xy'])
        ax.plot(p[:, 0], p[:, 1], color=f['colour'], lw=lw, solid_capstyle='round',
                solid_joinstyle='round', zorder=3)
    if ports:
        for j in result['graph']['joints']:
            for i in j['solution']['unmatched']:
                y, x = j['ports'][i]['point_yx']
                ax.plot(x, y, 'o', ms=2.6, mfc='white', mec=INK, mew=.5, zorder=5)


def panel_a(fig, results):
    letter(fig, 0, 0, 'a', 'Junction configurations resolved by the linker')
    keys = ['x', 'acute', 'repeat', 'loop', 'end', 'hub', 'shared']
    roman = ['i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii']
    size, gap, x0 = 19.6, 2.25, 1.2
    for k, (key, numeral) in enumerate(zip(keys, roman)):
        r = results[key]
        ax = axes_mm(fig, x0+k*(size+gap), 5.0, size, size)
        draw_scene(ax, r)
        n_fibers, n_traces = len(r['curves']), len(r['graph']['fibers'])
        ports = '+'.join(str(j['degree']) for j in r['graph']['joints'])
        cx = (x0+k*(size+gap)+size/2)/FIG_W
        fig.text(cx, 1-25.6/FIG_H, f'{numeral}  {r["title"]}', ha='center', va='top', fontsize=6)
        noun = 'fiber' if n_fibers == 1 else 'fibers'
        fig.text(cx, 1-28.2/FIG_H, f'{n_fibers} {noun} → {n_traces} traces' if n_traces > 1
                 else f'{n_fibers} {noun} → 1 trace', ha='center', va='top', fontsize=5.5,
                 color=MUTED)
        fig.text(cx, 1-30.6/FIG_H, f'ports {ports}', ha='center', va='top', fontsize=5.5,
                 color=MUTED)


def panel_b(fig, result, d):
    letter(fig, 0, 35.5, 'b', 'Junction region and ports (a, ii)')
    hw, hh = 32, 13
    cy, cx = np.rint(d['centre']).astype(int)
    y0, x0 = cy-hh, cx-hw
    crop = (slice(y0, y0+2*hh), slice(x0, x0+2*hw))
    ax = axes_mm(fig, 2.0, 42.5, 50, 50*hh/hw)
    ax.set_xlim(-.5, 2*hw-.5); ax.set_ylim(2*hh-.5, -.5); ax.set_aspect('equal'); ax.axis('off')
    layer = np.zeros((2*hh, 2*hw, 4))
    layer[result['binary'][crop] > 0] = matplotlib.colors.to_rgba(BODY)
    layer[d['skeleton'][crop] > 0] = matplotlib.colors.to_rgba('#9AA0A6')
    layer[d['candidates'][crop]] = matplotlib.colors.to_rgba(INK)
    ax.imshow(layer, interpolation='nearest', zorder=1)
    ax.contour(d['dilation'][crop].astype(float), levels=[.5], colors=[REGION], linewidths=.6,
               linestyles=[(0, (2, 1))], zorder=2)
    ax.contourf(d['region'][crop].astype(float), levels=[.5, 1.5], colors=[REGION],
                alpha=.22, zorder=2)
    ax.add_patch(Circle((result['peaks'][0][0]-x0, result['peaks'][0][1]-y0), 10, fill=False,
                        lw=.6, ls=(0, (1.6, 1.2)), ec=INK, zorder=3))
    colour_of = {}
    for f in result['graph']['fibers']:
        for sid in f['segment_ids']:
            colour_of[sid] = f['colour']
    for k, p in enumerate(d['ports']):
        seg = d['segments'][p['segment']]['points_yx']
        path = seg if p['end'] == 0 else seg[::-1]
        win = path[5:22]
        ax.plot(win[:, 1]-x0, win[:, 0]-y0, color=colour_of[p['segment']], lw=4.6, alpha=.35,
                solid_capstyle='butt', zorder=3)
        py, px = p['point_yx']
        vy, vx = p['direction_yx']
        ax.add_patch(FancyArrowPatch((px-x0, py-y0), (px-x0+12*vx, py-y0+12*vy),
                                     arrowstyle='-|>', mutation_scale=4.5, lw=.6, color=INK,
                                     shrinkA=0, shrinkB=0, zorder=5))
        ax.plot(px-x0, py-y0, 'o', ms=3.4, mfc='white', mec=colour_of[p['segment']], mew=.8,
                zorder=6)
        side = -1 if py < cy else 1
        ax.text(px-x0-2.5*np.sign(vx), py-y0+side*6.2, f'$p_{k+1}$', fontsize=5.8, ha='center',
                va='center', zorder=7)
    key = axes_mm(fig, 2.0, 65.5, 54, 17)
    key.set_xlim(0, 54); key.set_ylim(17, 0); key.axis('off')
    rows = [('sq', BODY, 'foreground'), ('sq', '#9AA0A6', 'skeleton'),
            ('sq', INK, 'crossing number \u2265 3'), ('dash', REGION, 'dilation, 4 px'),
            ('dot', INK, 'crossing-peak disk, 10 px'), ('fill', REGION, 'junction region'),
            ('port', IDENT[0], 'port $p_k$'), ('arrow', INK, 'outward tangent, 12 px'),
            ('band', IDENT[0], 'embedding window, 5\u201322 px')]
    for n, (kind, colour, label) in enumerate(rows):
        x, yy = (0, 26.5)[n // 5], 1.4+(n % 5)*3.3
        if kind == 'sq':
            key.add_patch(Rectangle((x, yy-.9), 1.8, 1.8, fc=colour, ec='none'))
        elif kind == 'fill':
            key.add_patch(Rectangle((x, yy-.9), 1.8, 1.8, fc=colour, alpha=.3, ec=colour, lw=.35))
        elif kind == 'dash':
            key.add_patch(Rectangle((x, yy-.9), 1.8, 1.8, fill=False, ec=colour, lw=.6,
                                    ls=(0, (2, 1))))
        elif kind == 'dot':
            key.add_patch(Circle((x+.9, yy), .9, fill=False, ec=colour, lw=.6, ls=(0, (1.6, 1.2))))
        elif kind == 'port':
            key.plot(x+.9, yy, 'o', ms=3.4, mfc='white', mec=colour, mew=.8)
        elif kind == 'arrow':
            key.add_patch(FancyArrowPatch((x, yy), (x+1.9, yy), arrowstyle='-|>', mutation_scale=4.5,
                                          lw=.6, color=colour, shrinkA=0, shrinkB=0))
        elif kind == 'band':
            key.plot([x, x+1.9], [yy, yy], color=colour, lw=4.6, alpha=.35, solid_capstyle='butt')
        key.text(x+2.8, yy, label, va='center', ha='left', fontsize=5.4)


def glyph(ax, d, solution, x, y, r=3.2, colours=None):
    centre = d['centre']
    for k, p in enumerate(d['ports']):
        v = np.array(p['point_yx'])-centre
        v = v/np.linalg.norm(v)
        p['_g'] = (x+r*v[1], y+r*v[0])
    ax.add_patch(Circle((x, y), r, fill=False, ec=FAINT, lw=.35))
    for a, b in solution[1]:
        (xa, ya), (xb, yb) = d['ports'][a]['_g'], d['ports'][b]['_g']
        ax.plot([xa, xb], [ya, yb], color=INK, lw=.8, solid_capstyle='round')
    for k, p in enumerate(d['ports']):
        gx, gy = p['_g']
        matched = k not in solution[2]
        ax.plot(gx, gy, 'o', ms=2.5, mfc=INK if matched else 'white', mec=INK, mew=.5)


def panel_c(fig, d):
    letter(fig, 58, 35.5, 'c', 'Joint port matching with an unmatched option')
    eq = axes_mm(fig, 59, 40.2, 95, 10)
    eq.axis('off'); eq.set_xlim(0, 1); eq.set_ylim(0, 1)
    eq.text(0, .80, r'$c_{ab}=\delta_{ab}/40^{\circ}+0.25\,|I_a-I_b|+0.20\,(1-s_{ab})'
                    r'+0.10\,\epsilon_{ab}$', fontsize=6.5, va='center')
    eq.text(0, .45, r'$\delta_{ab}$, deviation from straight continuation;  $I$, mean intensity '
                    r'over 12 px;' '\n'
                    r'$s_{ab}$, foreground support of the straight bridge;  $\epsilon_{ab}$, '
                    r'orientation-moment mismatch.' '\n'
                    r'Inadmissible ($\infty$): $\delta_{ab}>40^{\circ}$ or both ends of one segment.  '
                    r'Unmatched port: $u=0.9$.',
            fontsize=5.3, va='top', color=MUTED, linespacing=1.35)
    # Cost matrix.
    n = len(d['ports'])
    ax = axes_mm(fig, 63.5, 58, 24, 24)
    finite = d['cost'][np.isfinite(d['cost'])]
    vmax = max(1.0, float(finite.max()) if finite.size else 1.0)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('cost', ['#EEF3F8', '#2B5C8A'])
    for i in range(n):
        for j in range(n):
            v = d['cost'][i, j]
            if i == j:
                ax.add_patch(Rectangle((j, i), 1, 1, fc='white', ec='white', lw=1))
                ax.text(j+.5, i+.5, '–', ha='center', va='center', fontsize=5.5, color=MUTED)
            elif np.isfinite(v):
                fc = cmap(v/vmax)
                ax.add_patch(Rectangle((j, i), 1, 1, fc=fc, ec='white', lw=1))
                ax.text(j+.5, i+.5, f'{v:.2f}', ha='center', va='center', fontsize=5.5,
                        color='white' if v/vmax > .55 else INK)
            else:
                ax.add_patch(Rectangle((j, i), 1, 1, fc='#F4F4F4', ec='white', lw=1,
                                       hatch='//////'))
                ax.text(j+.5, i+.5, '∞', ha='center', va='center', fontsize=6, color=MUTED)
    ax.set_xlim(0, n); ax.set_ylim(n, 0); ax.set_aspect('equal')
    ax.set_xticks(np.arange(n)+.5, [f'$p_{k+1}$' for k in range(n)])
    ax.set_yticks(np.arange(n)+.5, [f'$p_{k+1}$' for k in range(n)])
    ax.tick_params(length=0, pad=1.5)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text((63.5+12)/FIG_W, 1-83.5/FIG_H, r'pair costs $c_{ab}$', ha='center', va='top',
             fontsize=5.5, color=MUTED)
    # Ranked complete matchings.
    sol = axes_mm(fig, 94, 53.5, 60, 38)
    sol.set_xlim(0, 60); sol.set_ylim(38, 0); sol.axis('off')
    sol.text(0, 1.2, 'Complete matchings, cheapest first', fontsize=5.5, color=MUTED, va='center')
    best, second = d['solutions'][0][0], d['solutions'][1][0]
    for k, s in enumerate(d['solutions'][:4]):
        y = 7.0 + k*8.0
        if k == 0:
            sol.add_patch(FancyBboxPatch((.3, y-3.9), 31.5, 7.8, boxstyle='round,pad=0,rounding_size=1',
                                         fc='#EEF3F8', ec='none'))
        glyph(sol, d, s, 6.0, y)
        pairs = ', '.join(f'$p_{a+1}p_{b+1}$' for a, b in s[1]) or 'none'
        open_ = ', '.join(f'$p_{u+1}$' for u in s[2])
        sol.text(11.2, y-1.4, pairs, fontsize=5.5, va='center')
        sol.text(11.2, y+1.6, ('unmatched ' + open_) if open_ else 'all ports paired', fontsize=5.0,
                 va='center', color=MUTED)
        sol.text(31.0, y, f'$C$ = {s[0]:.2f}', fontsize=5.5, va='center', ha='right')
    # Margin bracket between first and second.
    y1, y2 = 7.0, 15.0
    sol.plot([33.2, 34.2, 34.2, 33.2], [y1, y1, y2, y2], color=INK, lw=.5)
    sol.text(35.0, (y1+y2)/2, r'$\Delta=C_{(2)}-C_{(1)}$' + f'\n= {second-best:.2f}', fontsize=5.5,
             va='center', linespacing=1.3)
    sol.text(35.5, 27.5, 'Commit if $\\Delta\\geq\\tau$; otherwise\nleave ports open and flag\n'
             'the junction (abstaining\nmode). Archived scores:\n$\\tau=0$ (always commit).',
             fontsize=5.2, va='center', color=MUTED, linespacing=1.25)


def chain(ax, y, names, colours, junctions, x0=2.0, step=11.5, cross_at=None):
    xs = [x0+k*step for k in range(len(names))]
    for k in range(len(names)-1):
        xa, xb = xs[k]+3.2, xs[k+1]-3.2
        ax.plot([xa, xb], [y, y], color=INK, lw=.55)
    for k, (name, c) in enumerate(zip(names, colours)):
        ax.add_patch(FancyBboxPatch((xs[k]-3.2, y-1.6), 6.4, 3.2,
                                    boxstyle='round,pad=0,rounding_size=.8', fc='white', ec=c, lw=.9))
        ax.text(xs[k], y, name, ha='center', va='center', fontsize=5.5)
    for k, jn in enumerate(junctions):
        xm = (xs[k]+xs[k+1])/2
        if cross_at == k:
            ax.add_patch(Circle((xm, y), 1.05, fc='white', ec='none', zorder=3))
            ax.text(xm, y, '×', ha='center', va='center', fontsize=7.5, color=INK, zorder=4)
        else:
            ax.add_patch(Circle((xm, y), .75, fc=REGION, ec='none', alpha=.6))
        ax.text(xm, y-2.4, jn, ha='center', va='bottom', fontsize=5.0, color=MUTED)


def panel_d(fig, result):
    letter(fig, 0, 92.5, 'd', 'Identity propagated through a repeated crossing')
    ax = axes_mm(fig, 2.0, 98.0, 88, 88*100/240)
    draw_scene(ax, result, lw=1.1, body=3.4)
    g, segs = result['graph'], result['segments']
    # Name segments by fiber and by position along the image: A1-A3, B1-B3.
    names = {}
    for f in g['fibers']:
        ordered = sorted(f['segment_ids'], key=lambda sid: segs[sid]['points_yx'][:, 1].mean())
        for k, sid in enumerate(ordered):
            names[sid] = 'AB'[f['truth']] + str(k+1)
    offset = dict(A1=(0, 7), A2=(0, -7), A3=(0, 7), B1=(-9, 0), B2=(0, 8), B3=(9, 0))
    for sid, name in names.items():
        p = segs[sid]['points_yx']
        y, x = p[len(p)//2]
        dx, dy = offset[name]
        ax.text(x+dx, y+dy, name, ha='center', va='center', fontsize=5.8)
    for k, j in enumerate(sorted(g['joints'], key=lambda j: j['xy'][0])):
        xj, yj = j['xy']
        ax.text(xj+(-8, 8)[k], yj+7, '$J_%d$' % (k+1), ha='center', va='center', fontsize=5.8,
                color=MUTED)
    ch = axes_mm(fig, 2.0, 135.0, 90, 15)
    ch.set_xlim(0, 90); ch.set_ylim(15, 0); ch.axis('off')
    blue, red = [f['colour'] for f in sorted(g['fibers'], key=lambda f: f['truth'])]
    ch.text(0, 1.0, 'Accepted links chained into traces', fontsize=5.5, color=MUTED, va='center')
    chain(ch, 6.2, ['A1', 'A2', 'A3'], [blue]*3, ['$J_1$', '$J_2$'], x0=3.5)
    chain(ch, 12.6, ['B1', 'B2', 'B3'], [red]*3, ['$J_1$', '$J_2$'], x0=3.5)
    ch.text(46, 1.0, 'One wrong decision at $J_2$ (illustration)', fontsize=5.5, color=MUTED,
            va='center')
    chain(ch, 6.2, ['A1', 'A2', 'B3'], [blue, blue, red], ['$J_1$', '$J_2$'], x0=49.5, cross_at=1)
    chain(ch, 12.6, ['B1', 'B2', 'A3'], [red, red, blue], ['$J_1$', '$J_2$'], x0=49.5, cross_at=1)
    ch.text(77.5, 9.4, 'both traces\nexchange tails', fontsize=5.2, color=MUTED, va='center',
            linespacing=1.2)


def panel_e(fig, summary):
    letter(fig, 96, 92.5, 'e', 'Committed-pair accuracy (archived)')
    ax = axes_mm(fig, 117.5, 99.0, 30, 38)
    rows = [('all', 'All layouts')] + sorted(
        [(k, v) for k, v in LAYOUTS.items()], key=lambda kv: -summary[kv[0]]['mean']) + [
        ('multi_cross', '\u2265 2 crossings'), ('few_cross', '< 2 crossings')]
    ys = [0, 1.4, 2.4, 3.4, 4.4, 5.4, 6.4, 7.4, 8.8, 9.8]
    for (key, label), y in zip(rows, ys):
        s = summary[key]
        ax.scatter(s['per_seed'], [y]*3, s=5, facecolor='white', edgecolor=BCFX, lw=.5, zorder=3)
        ax.scatter([s['mean']], [y], s=16, color=BCFX, lw=0, zorder=4)
        ax.text(1.05, y, '%.2f' % s['mean'], va='center', ha='left', fontsize=5.2,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(ys, [label for _, label in rows])
    ax.set_ylim(10.3, -.6)
    ax.set_xlim(.6, 1.0)
    ax.set_xticks([.6, .7, .8, .9, 1.0], ['0.6', '0.7', '0.8', '0.9', '1.0'])
    ax.set_xlabel('Fraction of committed pairs\njoining one reference fiber', fontsize=5.5,
                  labelpad=2)
    ax.grid(axis='x', color='#E6E6E6', lw=.4, zorder=0)
    ax.axhline(.7, color=FAINT, lw=.35)
    ax.axhline(8.1, color=FAINT, lw=.35)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=2)
    fig.text(149.0/FIG_W, 1-96.8/FIG_H, 'mean', fontsize=5.0, color=MUTED, ha='left', va='top')


def save(fig):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/(NAME+'.pdf'))
    fig.savefig(OUT/(NAME+'.tif'), dpi=1000, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(OUT/(NAME+'.png'), dpi=600)
    plt.close(fig)


def main():
    results = {k: run(v) for k, v in scenes().items()}
    checks = check(results)
    detail = junction_detail(results['acute'])
    wide = run(wide_repeat(), shape=(100, 240))
    assert sorted(j['degree'] for j in wide['graph']['joints']) == [4, 4]
    assert len(wide['graph']['fibers']) == 2
    assert all(f['purity'] > .97 for f in wide['graph']['fibers'])
    wide['segments'] = linking.extract_graph(wide['binary'], 4, 8)[1]
    summary, hashes = archived_pairing()

    fig = plt.figure(figsize=(FIG_W/25.4, FIG_H/25.4))
    panel_a(fig, results)
    panel_b(fig, results['acute'], detail)
    panel_c(fig, detail)
    panel_d(fig, wide)
    panel_e(fig, summary)
    save(fig)

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    report = dict(
        figure=f'docs/figures/{NAME}.pdf', width_mm=FIG_W, height_mm=FIG_H,
        linker=dict(source='cottoncross/linking.py',
                    sha256=hashlib.sha256((ROOT/'cottoncross/linking.py').read_bytes()).hexdigest(),
                    method=METHOD, costs=COSTS, angle_limit=ANGLE_LIMIT, margin_threshold=0.0),
        examples={k: dict(title=r['title'], fibers=len(r['curves']),
                          traces=len(r['graph']['fibers']),
                          junction_degrees=[j['degree'] for j in r['graph']['joints']],
                          margins=[round(j['solution']['margin'], 4) for j in r['graph']['joints']])
                  for k, r in results.items()},
        acute_checks=checks,
        acute_junction=dict(cost=[[None if not np.isfinite(v) else round(float(v), 4) for v in row]
                                  for row in detail['cost']],
                            solutions=[dict(cost=round(s[0], 4), pairs=s[1], unmatched=s[2])
                                       for s in detail['solutions'][:4]],
                            margin=round(detail['margin'], 4)),
        archived_pairing=summary, archived_sources=hashes,
        scope='Synthetic test canvases of the retained 18-channel benchmark; angle_joint linker '
              'without embeddings or abstention. Not a real-photograph result.')
    (EVIDENCE/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(dict(examples=report['examples'], acute=report['acute_junction'],
                          pairing={k: (round(v['mean'], 4), round(v['sd'], 4), v['committed_per_seed'])
                                   for k, v in summary.items()}), indent=1))


if __name__ == '__main__':
    main()
