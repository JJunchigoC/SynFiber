"""Junction-aware skeleton reconstruction figure (Figure 11 of the FiberCount manuscript).

Reads results/paper_cea/junction_graph/{val,test}/ written by junction_graph_eval.py.  The two
examples in panel b follow a fixed rule for BCFX-Net seed 42: the crossing-layout canvas
with a heatmap-grown junction whose trajectory F1 rises most, and the canvas whose
trajectory F1 falls most.  They are re-predicted here with that checkpoint.

    python -X utf8 scripts/tools/junction_graph_figure.py
"""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'scripts/tools'))
from junction_graph_eval import ADOPTED, COSTS, DATA, binarise  # noqa: E402
from cottoncross import junction_graph, linking  # noqa: E402

EVIDENCE = ROOT/'results/paper_cea/junction_graph'
OUT = ROOT/'docs/figures'
NAME = 'Figure_junction_graph'
INK, MUTED, FAINT, GRID = '#222222', '#666666', '#B8BDC2', '#E6E6E6'
BEFORE, AFTER = '#A3ABB3', '#007A87'   # retained (neutral gray) and junction-aware (BCFX-Net teal)
IDENT = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9']
FIG_W, FIG_H = 155.0, 178.0
STEP_LABEL = dict(retained='Retained', clean='+ hole fill', stems='+ Y–Y merge', peaks='+ peak growth',
                  locate='+ peak location', shared='+ strand path')
REJECTED_LABEL = dict(guohall='Guo–Hall', spurs='adaptive spurs', tangent='fitted tangent')
LAYOUT = dict(orthogonal='Orthogonal', cross='Crossing', random='Random', multi='Multiple fibers',
              near_miss='Near miss', acute='Acute', parallel='Parallel')

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 6, 'text.color': INK, 'axes.edgecolor': INK,
    'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': .5,
    'xtick.major.width': .5, 'ytick.major.width': .5, 'xtick.major.size': 2, 'ytick.major.size': 2,
    'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5, 'axes.labelsize': 5.8, 'pdf.fonttype': 42,
    'ps.fonttype': 42, 'svg.fonttype': 'none', 'legend.frameon': False, 'legend.fontsize': 5.5})


def axes_mm(fig, x, top, w, h):
    return fig.add_axes([x/FIG_W, 1-(top+h)/FIG_H, w/FIG_W, h/FIG_H])


def letter(fig, x, top, char, title):
    fig.text(x/FIG_W, 1-top/FIG_H, char, fontsize=8, fontweight='bold', va='top')
    fig.text((x+3.2)/FIG_W, 1-(top+.35)/FIG_H, title, fontsize=6.5, va='top')


def tidy(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


# ----------------------------------------------------------------------------- panels
def panel_a(fig, diagnosis):
    letter(fig, 0, 0, 'a', 'Why reference crossings are missed (validation)')
    ax = axes_mm(fig, 30, 8, 30, 46)
    reasons = ['centerline gap, no branch point', 'three-port junction', 'junction with two or fewer ports',
               'four-port junction 6-12 px away', 'other']
    labels = ['Centerline gap,\nno branch point', 'Three-port\njunction', 'Two or fewer\nports',
              'Four-port junction\n6–12 px away', 'Other']
    pooled = diagnosis['pooled_over_seeds']
    total = pooled['retained']['total']
    y = np.arange(len(reasons))
    for offset, name, colour in ((-.19, 'retained', BEFORE), (.19, f'+{ADOPTED[-1]}', AFTER)):
        values = [100*pooled[name][r]/total for r in reasons]
        ax.barh(y+offset, values, height=.34, color=colour, lw=0)
        for yy, v in zip(y+offset, values):
            ax.text(v+.6, yy, f'{v:.1f}', va='center', fontsize=5.0, color=MUTED)
    ax.set_yticks(y, labels, fontsize=5.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 25)
    ax.set_xlabel('Reference crossings missed (%)')
    ax.tick_params(axis='y', length=0)
    tidy(ax)
    missed = {n: sum(pooled[n][r] for r in reasons) for n in pooled}
    ax.legend(handles=[Line2D([], [], color=BEFORE, lw=4, label=f'Retained ({100*missed["retained"]/total:.0f}% missed)'),
                       Line2D([], [], color=AFTER, lw=4,
                              label=f'Junction-aware ({100*missed[f"+{ADOPTED[-1]}"]/total:.0f}%)')],
              loc='upper left', bbox_to_anchor=(-.98, -.17), handlelength=1.2, ncol=1)


def pick_examples(records):
    """Largest gain among crossing layouts with a grown junction, and largest loss (seed 42)."""
    f1 = lambda v: 2*v['inst_tp']/max(2*v['inst_tp']+v['inst_fp']+v['inst_fn'], 1)
    rows = [r for r in records if r['tag'] == 'bcfxnet_s42']
    gain = lambda r: f1(r['variants'][f'+{ADOPTED[-1]}']) - f1(r['variants']['retained'])
    index = lambda r: int(r['id'].split('/')[1])
    best = max((r for r in rows if r['case'] in ('cross', 'orthogonal', 'random', 'multi')
                and r['variants'][f'+{ADOPTED[-1]}']['peaks']), key=lambda r: (gain(r), -index(r)))
    worst = min(rows, key=lambda r: (gain(r), index(r)))
    return best, worst


def draw_graph(ax, binary, graph, instances, points, title):
    h, w = binary.shape
    ax.imshow(np.where(binary > 0, .86, 1.0), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    trees = [cKDTree(np.argwhere(m > 0)[:, ::-1]) for m in instances]
    for f in graph['fibers']:
        p = np.asarray(f['points_xy'])
        if len(p) < 2:
            continue
        d = np.stack([t.query(p)[0] for t in trees])
        colour = IDENT[int(np.bincount(np.argmin(d, 0)).argmax()) % len(IDENT)]
        ax.plot(p[:, 0], p[:, 1], color=colour, lw=.9, solid_capstyle='round')
        ax.plot(p[[0, -1], 0], p[[0, -1], 1], 'o', ms=1.6, mfc='white', mec=colour, mew=.5)
    for j in graph['joints']:
        if j['degree'] >= 4:
            ax.plot(*j['xy'], 'o', ms=4.4, mfc='none', mec=INK, mew=.6)
    if len(points):
        ax.plot(points[:, 0], points[:, 1], '+', ms=3.6, mew=.6, color='#C0392B')
    ax.set_xlim(-.5, w-.5); ax.set_ylim(h-.5, -.5); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(FAINT); side.set_linewidth(.4)
    ax.set_title(title, fontsize=5.5, pad=1.5)


def run_example(example):
    from cottoncross.common import load_json, read_image
    from cottoncross.predict import load_model, predict
    row = [r for r in load_json(DATA/'manifest.json') if r['id'] == example['id']][0]
    gray = read_image(DATA/row['image'], True)
    model, device = load_model(ROOT/'runs/bcfxnet_s42/best.pt')
    bundle = predict(gray, model, device, tile=384, stride=288)
    binary = binarise(bundle).astype(np.uint8)
    with np.load(DATA/row['target']) as z:
        instances, points = z['instances'].copy(), z['points'].reshape(-1, 2).copy()
    sk0, g0 = linking.analyze(binary, gray, bundle, method='angle_joint', costs=COSTS, margin_threshold=0.0,
                              angle_limit=40.0)
    _, g1 = junction_graph.analyze(binary, gray, bundle, steps=ADOPTED, costs=COSTS)
    return binary, sk0, g0, g1, instances, points


def panel_b(fig, examples):
    letter(fig, 64, 0, 'b', 'Examples, BCFX-Net seed 42 (test)')
    shown = []
    for k, (example, header) in enumerate(zip(examples, ('Largest gain', 'Largest loss'))):
        binary, sk0, g0, g1, instances, points = run_example(example)
        top = 8 + k*31
        fig.text(66/FIG_W, 1-(top-.3)/FIG_H, f'{header}: {example["id"]} ({LAYOUT[example["case"]].lower()})',
                 fontsize=5.5, color=MUTED, va='bottom')
        for c, (g, name) in enumerate(((g0, 'Retained'), (g1, 'Junction-aware'))):
            ax = axes_mm(fig, 66+c*26.5, top+3.2, 25, 25)
            crossings = sum(j['degree'] >= 4 for j in g['joints'])
            noun = 'trace' if len(g['fibers']) == 1 else 'traces'
            draw_graph(ax, binary, g, instances, points, f'{name}: {len(g["fibers"])} {noun}, {crossings} X')
        shown.append(dict(id=example['id'], case=example['case'], retained_traces=len(g0['fibers']),
                          adopted_traces=len(g1['fibers']), fibers=int(sum(m.sum() >= 8 for m in instances)),
                          crossings=int(len(points))))
        if k == 0:
            blocks = np.argwhere(sk0[:-1, :-1] & sk0[1:, :-1] & sk0[:-1, 1:] & sk0[1:, 1:])
            if len(blocks):
                y, x = blocks[0]
                win = sk0[y-4:y+6, x-4:x+6].astype(float)
                ax = axes_mm(fig, 122, top+3.2, 16, 16)
                rgb = np.ones(win.shape + (3,))
                rgb[win > 0] = matplotlib.colors.to_rgb('#7A828A')
                block = np.zeros(win.shape, bool)
                block[4:6, 4:6] = True
                rgb[block & (win > 0)] = matplotlib.colors.to_rgb('#D55E00')
                ax.imshow(rgb, interpolation='nearest')
                ax.set_xticks(np.arange(-.5, 10, 1), minor=True)
                ax.set_yticks(np.arange(-.5, 10, 1), minor=True)
                ax.grid(which='minor', color='white', lw=.4)
                ax.tick_params(which='both', length=0, labelbottom=False, labelleft=False)
                for side in ax.spines.values():
                    side.set_color(FAINT); side.set_linewidth(.4)
                ax.set_title('Retained skeleton', fontsize=5.5, pad=1.5)
                fig.text(122/FIG_W, 1-(top+20.2)/FIG_H,
                         'Zhang–Suen leaves a 2 × 2\nblock (orange) in which every\npixel has crossing number 2:\n'
                         'no junction is found and the\nbranched component is\ndiscarded.',
                         fontsize=5.0, color=MUTED, va='top', linespacing=1.25)
                shown[-1]['zhang_suen_block_yx'] = [int(y), int(x)]
    key = [Line2D([], [], color=IDENT[0], lw=.9, label='trace, coloured by its'),
           Line2D([], [], color='none', label='majority reference fiber'),
           Line2D([], [], marker='o', ls='', ms=1.8, mfc='white', mec=IDENT[0], mew=.5, label='trace end'),
           Line2D([], [], marker='o', ls='', ms=4.4, mfc='none', mec=INK, mew=.6, label='junction, ≥ 4 ports (X)'),
           Line2D([], [], marker='+', ls='', ms=3.6, mew=.6, color='#C0392B', label='reference crossing'),
           Line2D([], [], marker='s', ls='', ms=3.6, color='#DBDBDB', label='thresholded centerline')]
    fig.legend(handles=key, loc='upper left', bbox_to_anchor=(122/FIG_W, 1-(8+31+3.2)/FIG_H), fontsize=5.0,
               handlelength=1.4, handletextpad=.4, labelspacing=.45, borderaxespad=0)
    fig.text(122/FIG_W, 1-(8+31+26.5)/FIG_H, 'False heatmap peaks where two\nfibers approach create a crossing\n'
             'that swaps their identities.', fontsize=5.0, color=MUTED, va='top', linespacing=1.25)
    return shown


def panel_c(fig, test):
    letter(fig, 0, 77, 'c', 'Cumulative steps, BCFX-Net on 512 test canvases (three seeds)')
    variants = test['models']['bcfxnet']['variants']
    adopted = ['retained'] + [f'+{s}' for s in ADOPTED]
    rejected = [n for n in variants if n.startswith('adopted+')]
    metrics = [('crossing_recall', 'Crossing recall'), ('crossing_precision', 'Crossing precision'),
               ('pair_accuracy', 'Committed-pair accuracy'), ('trajectory_f1', 'Trajectory F1')]
    xs = list(range(len(adopted))) + [len(adopted)+.6+k for k in range(len(rejected))]
    labels = [STEP_LABEL[n.lstrip('+')] for n in adopted] + [
        f'Adopted + {REJECTED_LABEL[n.split("+")[1]]}' for n in rejected]
    for k, (key, title) in enumerate(metrics):
        ax = axes_mm(fig, 9+k*37.5, 84, 30, 30)
        means = [variants[n][key]['mean'] for n in adopted]
        ax.plot(range(len(adopted)), means, color=AFTER, lw=.9, zorder=2)
        for x, n in zip(xs, adopted+rejected):
            v = variants[n][key]
            open_ = n in rejected
            ax.scatter([x]*3, v['per_seed'], s=4, facecolor='white', edgecolor=MUTED if open_ else AFTER,
                       lw=.4, zorder=3)
            ax.scatter([x], [v['mean']], s=14, facecolor='white' if open_ else (BEFORE if n == 'retained' else AFTER),
                       edgecolor=MUTED if open_ else (BEFORE if n == 'retained' else AFTER), lw=.7, zorder=4)
        ax.axvline(len(adopted)-.2, color=GRID, lw=.5)
        ax.set_title(title, fontsize=5.8, pad=2)
        ax.set_xticks(xs, labels if k == 0 else [''] * len(xs), rotation=55, ha='right', rotation_mode='anchor',
                      fontsize=5.0)
        if k:
            ax.set_xticks(xs, labels, rotation=55, ha='right', rotation_mode='anchor', fontsize=5.0)
        ax.grid(axis='y', color=GRID, lw=.4)
        lo = min(min(variants[n][key]['per_seed']) for n in adopted+rejected)
        hi = max(max(variants[n][key]['per_seed']) for n in adopted+rejected)
        pad = (hi-lo)*.15
        ax.set_ylim(lo-pad, hi+pad)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
        tidy(ax)


def panel_d(fig, test):
    letter(fig, 0, 135, 'd', 'Crossing recall by layout (BCFX-Net, test)')
    ax = axes_mm(fig, 22, 142, 40, 31)
    cases = test['models']['bcfxnet']['by_case']
    order = sorted(LAYOUT, key=lambda c: -cases[c][f'+{ADOPTED[-1]}']['crossing_recall'])
    for y, c in enumerate(order):
        a = cases[c]['retained']['crossing_recall']
        b = cases[c][f'+{ADOPTED[-1]}']['crossing_recall']
        ax.plot([a, b], [y, y], color=FAINT, lw=1.2, zorder=1, solid_capstyle='round')
        ax.scatter([a], [y], s=14, color=BEFORE, zorder=2, lw=0)
        ax.scatter([b], [y], s=14, color=AFTER, zorder=3, lw=0)
        ax.text(1.02, y, f'{b-a:+.2f}', va='center', fontsize=5.0, color=MUTED,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(order)), [f'{LAYOUT[c]} ({cases[c]["n_canvases"]})' for c in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel('Crossing recall (graph junctions)')
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=GRID, lw=.4)
    tidy(ax)


def panel_e(fig, test):
    letter(fig, 74, 135, 'e', 'Same post-processing on three front ends (test)')
    names = [('bcfxnet', 'BCFX-Net'), ('cfxnet', 'CFX-Net'), ('resunet', 'ResUNet')]
    for k, (key, title, lim) in enumerate((('crossing_f1', 'Crossing F1', (.55, .70)),
                                           ('trajectory_f1', 'Trajectory F1', (.55, .67)))):
        ax = axes_mm(fig, 92+k*32, 142, 25, 22)
        for y, (m, label) in enumerate(names):
            v = test['models'][m]['variants']
            a, b = v['retained'][key], v[f'+{ADOPTED[-1]}'][key]
            ax.plot([a['mean'], b['mean']], [y, y], color=FAINT, lw=1.2, zorder=1, solid_capstyle='round')
            ax.scatter(a['per_seed'], [y]*3, s=3, facecolor='white', edgecolor=BEFORE, lw=.4, zorder=2)
            ax.scatter(b['per_seed'], [y]*3, s=3, facecolor='white', edgecolor=AFTER, lw=.4, zorder=2)
            ax.scatter([a['mean']], [y], s=14, color=BEFORE, zorder=3, lw=0)
            ax.scatter([b['mean']], [y], s=14, color=AFTER, zorder=4, lw=0)
        ax.set_yticks(range(len(names)), [n for _, n in names] if k == 0 else [''] * len(names))
        ax.invert_yaxis()
        ax.set_xlim(*lim)
        ax.set_xticks(np.round(np.linspace(*lim, 4), 2))
        ax.set_title(title, fontsize=5.8, pad=2)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', color=GRID, lw=.4)
        tidy(ax)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', ms=3.6, color=BEFORE, label='Retained'),
                        Line2D([], [], marker='o', ls='', ms=3.6, color=AFTER, label='Junction-aware (adopted)'),
                        Line2D([], [], marker='o', ls='', ms=2.2, mfc='white', mec=MUTED, mew=.4,
                               label='Seeds')],
               loc='upper left', bbox_to_anchor=(92/FIG_W, 1-168/FIG_H), ncol=3, handletextpad=.3,
               columnspacing=1.0, borderaxespad=0)


def main():
    test = json.loads((EVIDENCE/'test/summary.json').read_text(encoding='utf-8'))
    diagnosis = json.loads((EVIDENCE/'val/missed_crossings.json').read_text(encoding='utf-8'))
    records = json.loads((EVIDENCE/'test/per_image.json').read_text(encoding='utf-8'))
    examples = pick_examples(records)
    fig = plt.figure(figsize=(FIG_W/25.4, FIG_H/25.4))
    panel_a(fig, diagnosis)
    shown = panel_b(fig, examples)
    panel_c(fig, test)
    panel_d(fig, test)
    panel_e(fig, test)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/(NAME+'.pdf'))
    fig.savefig(OUT/(NAME+'.tif'), dpi=1000, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(OUT/(NAME+'.png'), dpi=600)
    plt.close(fig)
    (EVIDENCE/'figure.json').write_text(json.dumps(dict(
        figure=f'docs/figures/{NAME}.pdf', width_mm=FIG_W, height_mm=FIG_H, example=shown,
        example_rule='BCFX-Net seed 42. Gain: crossing layouts with at least one heatmap-grown junction, '
                     'largest trajectory-F1 gain (adopted minus retained). Loss: largest trajectory-F1 '
                     'loss over all canvases. Ties to the lower canvas index.',
        sources={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in (
            'results/paper_cea/junction_graph/test/summary.json',
            'results/paper_cea/junction_graph/val/missed_crossings.json')}), indent=1), encoding='utf-8')
    print(json.dumps(shown))


if __name__ == '__main__':
    main()
