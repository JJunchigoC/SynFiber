"""Learned junction pairing figure (Figure 12 of the FiberCount manuscript).

Reads results/paper_cea/junction_pairing/{val,test}/ (pairing_train.py, Table-2 BCFX-Net
checkpoints).  Panel a shows the first validation junction, in canvas order, with four ports
at which geometric matching errs and the learned network is right (seed 42).  Panel e shows
the test canvas whose trajectory F1 rises most with learned pairing (seed 42).

    python -X utf8 scripts/tools/pairing_figure.py
"""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'scripts/tools'))
from junction_graph_eval import ADOPTED, COSTS, DATA, binarise, load_truth  # noqa: E402
from cottoncross import junction_graph, linking  # noqa: E402
from cottoncross.pairing_features import canvas_stack, instance_lookup, junction_inputs, pair_labels  # noqa: E402
from cottoncross.topology import match_ports  # noqa: E402

EVIDENCE = ROOT/'results/paper_cea/junction_pairing'
OUT = ROOT/'docs/figures'
NAME = 'Figure_learned_pairing'
INK, MUTED, FAINT, GRID = '#222222', '#666666', '#B8BDC2', '#E6E6E6'
GEOM, EMB, LEARN = '#A3ABB3', '#7A8D9C', '#007A87'
IDENT = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9']
FIG_W, FIG_H = 155.0, 150.0
LAYOUT = dict(orthogonal='Orthogonal', cross='Crossing', random='Random', multi='Multiple fibers',
              near_miss='Near miss', acute='Acute', parallel='Parallel')

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 6, 'text.color': INK, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
    'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': .5, 'xtick.major.width': .5,
    'ytick.major.width': .5, 'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.labelsize': 5.5,
    'ytick.labelsize': 5.5, 'axes.labelsize': 5.8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'svg.fonttype': 'none', 'legend.frameon': False, 'legend.fontsize': 5.5,
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic'})


def axes_mm(fig, x, top, w, h):
    return fig.add_axes([x/FIG_W, 1-(top+h)/FIG_H, w/FIG_W, h/FIG_H])


def letter(fig, x, top, char, title):
    fig.text(x/FIG_W, 1-top/FIG_H, char, fontsize=8, fontweight='bold', va='top')
    fig.text((x+3.2)/FIG_W, 1-(top+.35)/FIG_H, title, fontsize=6.5, va='top')


def tidy(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def thumb(ax, img, title, cmap='gray', vmin=0, vmax=1):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(FAINT); s.set_linewidth(.4)
    ax.set_title(title, fontsize=5.3, pad=1.5)


# ----------------------------------------------------------------------------- example junction
def find_junction():
    """First validation junction with four ports where geometry errs and the network is right."""
    from cottoncross.common import load_json, read_image
    from cottoncross.pairing_model import PairScorer, load_pairnet
    from cottoncross.predict import load_model, predict
    u = json.loads((EVIDENCE/'val/summary.json').read_text(encoding='utf-8'))['selected_unmatched']
    model, device = load_model(ROOT/'runs/bcfxnet_s42/best.pt')
    pairnet, _ = load_pairnet(ROOT/'runs/pairing_bcfxnet_s42/best.pt', device)
    for row in [r for r in load_json(DATA/'manifest.json') if r['split'] == 'val']:
        gray = read_image(DATA/row['image'], True)
        b = predict(gray, model, device, tile=384, stride=288)
        bundle = {k: b[k] for k in ('mask', 'center', 'joint', 'moments', 'overlap', 'embed')}
        binary = binarise(bundle).astype(np.uint8)
        lookup = instance_lookup(load_truth(row)['instance_id'])
        scorer = PairScorer(pairnet, device, bundle, gray, binary, u)
        found = []

        def probe(plist, centre, region, segments):
            if len(plist) != 4:
                return None
            labels = pair_labels(plist, lookup)
            if (labels[np.triu_indices(4, 1)] < 0).any() or labels.sum() < 0:
                return None
            cost, _ = linking.pair_costs(plist, centre, binary, None, bundle['moments'], 'angle_joint', 40.0, COSTS)
            geo = match_ports(cost, COSTS['unmatched'], 0.0)['pairs']
            prob = scorer(plist, centre, region, segments)
            learned = match_ports(-np.log(np.clip(prob, 1e-4, 1)) + np.where(prob <= 0, np.inf, 0), u, 0.0)['pairs']
            correct = lambda pairs: len(pairs) == 2 and all(labels[a, b] == 1 for a, b in pairs)
            if correct(learned) and not correct(geo):
                ex = junction_inputs(canvas_stack(bundle, gray), binary, plist, centre, region, segments)
                found.append(dict(ex=ex, prob=prob, labels=labels, geo=geo, learned=learned, plist=plist, centre=centre))
            return None
        junction_graph.analyze(binary, gray, bundle, steps=ADOPTED, costs=COSTS, pair_scorer=probe)
        if found:
            return dict(found[0], id=row['id'], case=row['case'], unmatched=u)
    raise RuntimeError('no example junction')


def glyph(ax, plist, centre, pairs, colour, x0, y0, r=3.0):
    pos = []
    for p in plist:
        v = np.array(p['point_yx'], float) - centre
        v /= max(np.linalg.norm(v), 1e-6)
        pos.append((x0 + r*v[1], y0 + r*v[0]))
    ax.add_patch(plt.Circle((x0, y0), r, fill=False, ec=FAINT, lw=.35))
    for a, b in pairs:
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=colour, lw=.9, solid_capstyle='round')
    for k, (x, y) in enumerate(pos):
        ax.plot(x, y, 'o', ms=2.4, color=INK)
        ax.text(x + (x-x0)*.38, y + (y-y0)*.38, f'{k+1}', fontsize=4.8, ha='center', va='center', color=MUTED)


def panel_a(fig, J):
    letter(fig, 0, 0, 'a', f'Learned pairing at one junction (validation {J["id"]}, seed 42)')
    ex = J['ex']
    crop = ex['crop'].astype(np.float32)
    top, size, gap = 8.5, 16.0, 1.6
    thumb(axes_mm(fig, 1, top, size, size), crop[0], 'Image')
    thumb(axes_mm(fig, 1+size+gap, top, size, size), crop[2], 'Centerline')
    emb = crop[9:12]
    emb = (emb - emb.min()) / max(float(emb.max() - emb.min()), 1e-6)
    thumb(axes_mm(fig, 1+2*(size+gap), top, size, size), np.moveaxis(emb, 0, -1), 'Embedding (3 of 8)', cmap=None)
    arms = np.ones((64, 64, 3))
    for k, a in enumerate(ex['arms']):
        arms[a] = matplotlib.colors.to_rgb(IDENT[k])
    arms[ex['region'] & ~ex['arms'].any(0)] = matplotlib.colors.to_rgb('#DDE1E4')
    thumb(axes_mm(fig, 1+3*(size+gap), top, size, size), arms, 'Ports 1–4 and region', cmap=None)
    fig.text(1/FIG_W, 1-(top+size+2.2)/FIG_H,
             '17 context channels (image, network outputs, embedding) + masks of ports a, b, other ports and region,\n'
             'plus turn, intensity difference, bridge support, embedding distance, port distance and port count',
             fontsize=5.0, color=MUTED, va='top', linespacing=1.3)
    # Network and output.
    ax = axes_mm(fig, 72, top, 30, size)
    ax.set_xlim(0, 30); ax.set_ylim(size, 0); ax.axis('off')
    ax.add_patch(FancyBboxPatch((1.5, 3.5), 12, 9, boxstyle='round,pad=0,rounding_size=1.2', fc='#EEF3F8', ec=LEARN, lw=.6))
    ax.text(7.5, 8, 'CNN\n(PairNet)', ha='center', va='center', fontsize=5.4, linespacing=1.2)
    ax.add_patch(FancyArrowPatch((-2.0, 8), (1.3, 8), arrowstyle='-|>', mutation_scale=5, lw=.6, color=INK))
    ax.add_patch(FancyArrowPatch((13.8, 8), (17.5, 8), arrowstyle='-|>', mutation_scale=5, lw=.6, color=INK))
    ax.text(18.2, 8, '$p$(same fiber)\nfor every\nport pair', va='center', fontsize=5.2, linespacing=1.2)
    # Probability matrix.
    ax = axes_mm(fig, 104, top, size, size)
    prob = J['prob'].copy()
    np.fill_diagonal(prob, np.nan)
    ax.imshow(prob, cmap=matplotlib.colors.LinearSegmentedColormap.from_list('p', ['#F3F6F8', LEARN]), vmin=0, vmax=1)
    for a in range(4):
        for b in range(4):
            if a != b:
                ax.text(b, a, f'{J["prob"][a, b]:.2f}', ha='center', va='center', fontsize=5.0,
                        color='white' if J['prob'][a, b] > .55 else INK)
    ax.set_xticks(range(4), [f'{k+1}' for k in range(4)]); ax.set_yticks(range(4), [f'{k+1}' for k in range(4)])
    ax.tick_params(length=0, pad=1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title('$p$', fontsize=5.5, pad=1.5)
    # Matchings.
    ax = axes_mm(fig, 124, top-1, 31, size+3)
    ax.set_xlim(0, 31); ax.set_ylim(size+3, 0); ax.axis('off')
    truth = [(a, b) for a in range(4) for b in range(a+1, 4) if J['labels'][a, b] == 1]
    for k, (pairs, name, colour) in enumerate(((J['geo'], 'Geometric', GEOM), (J['learned'], 'Learned', LEARN),
                                               (truth, 'Reference', INK))):
        glyph(ax, J['plist'], np.asarray(J['centre'], float), pairs, colour, 4.5 + k*10.5, 7.0)
        ax.text(4.5 + k*10.5, 13.6, name, ha='center', fontsize=5.2)
        ax.text(4.5 + k*10.5, 15.9, '✓' if sorted(map(sorted, pairs)) == sorted(map(sorted, truth)) else '✗',
                ha='center', fontsize=6.5, color=INK)


def panel_b(fig, val):
    letter(fig, 0, 44, 'b', 'Unmatched-port cost, validation')
    v = val['summary']['variants']
    learned = sorted([n for n in v if n.startswith('adopted+learned')], key=lambda n: float(n.split('u=')[1][:-1]))
    us = [float(n.split('u=')[1][:-1]) for n in learned]
    for k, (key, title) in enumerate((('trajectory_f1', 'Trajectory F1'), ('pair_accuracy', 'Committed-pair accuracy'))):
        ax = axes_mm(fig, 9 + k*36, 51.5, 27, 26)
        for name, colour, label in (('adopted', GEOM, 'Geometric'), ('adopted+embedding', EMB, 'Embedding')):
            ax.axhline(v[name][key]['mean'], color=colour, lw=.8, ls=(0, (3, 1.5)))
            ax.text(5.6, v[name][key]['mean'], label, fontsize=4.8, color=MUTED, va='bottom', ha='right')
        for s in range(3):
            ax.plot(us, [v[n][key]['per_seed'][s] for n in learned], color=LEARN, lw=.4, alpha=.45)
        ax.plot(us, [v[n][key]['mean'] for n in learned], 'o-', color=LEARN, lw=.9, ms=2.4)
        sel = val['selected_unmatched']
        ax.axvline(sel, color=GRID, lw=.6, zorder=0)
        ax.set_xscale('log')
        ax.set_xticks([0.2, 0.5, 1, 2, 5], ['0.2', '0.5', '1', '2', '5'])
        ax.minorticks_off()
        ax.set_xlabel('Unmatched cost $u$')
        ax.set_title(title, fontsize=5.8, pad=2)
        ax.grid(axis='y', color=GRID, lw=.4)
        tidy(ax)
    fig.text(9/FIG_W, 1-81/FIG_H, f'Selected $u$ = {val["selected_unmatched"]:g} (largest mean trajectory F1); '
             'thin lines, seeds.', fontsize=5.0, color=MUTED, va='top')


def panel_c(fig, test):
    letter(fig, 80, 44, 'c', 'Test, 512 canvases (three seeds)')
    v = test['summary']['variants']
    learned = [n for n in v if n.startswith('adopted+learned')][0]
    rows = [('adopted', 'Geometric', GEOM), ('adopted+embedding', 'Embedding', EMB), (learned, 'Learned', LEARN)]
    for k, (key, title, lim) in enumerate((('pair_accuracy', 'Committed-pair accuracy', (.82, .92)),
                                           ('trajectory_f1', 'Trajectory F1', (.62, .70)))):
        ax = axes_mm(fig, 97 + k*29, 51.5, 24, 22)
        for y, (name, label, colour) in enumerate(rows):
            s = v[name][key]
            ax.scatter(s['per_seed'], [y]*3, s=4, facecolor='white', edgecolor=colour, lw=.5, zorder=3)
            ax.scatter([s['mean']], [y], s=16, color=colour, lw=0, zorder=4)
        ax.set_yticks(range(3), [r[1] for r in rows] if k == 0 else ['']*3)
        ax.invert_yaxis(); ax.set_ylim(2.6, -.6)
        ax.set_xlim(*lim)
        ax.set_xticks(np.round(np.linspace(*lim, 3), 2))
        ax.set_title(title, fontsize=5.8, pad=2)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', color=GRID, lw=.4)
        tidy(ax)
    fig.text(97/FIG_W, 1-77.5/FIG_H, 'Large markers, seed means; small, seeds. Axes cropped.', fontsize=5.0,
             color=MUTED, va='top')


def panel_d(fig, test):
    letter(fig, 0, 87, 'd', 'Committed-pair accuracy by layout (test)')
    cases = test['by_case']
    learned = [n for n in next(iter(cases.values())) if n.startswith('adopted+learned')][0]
    order = sorted(LAYOUT, key=lambda c: -cases[c][learned]['pair_accuracy'])
    ax = axes_mm(fig, 22, 94, 36, 42)
    for y, c in enumerate(order):
        a, b = cases[c]['adopted']['pair_accuracy'], cases[c][learned]['pair_accuracy']
        ax.plot([a, b], [y, y], color=FAINT, lw=1.2, solid_capstyle='round', zorder=1)
        ax.scatter([a], [y], s=14, color=GEOM, lw=0, zorder=2)
        ax.scatter([b], [y], s=14, color=LEARN, lw=0, zorder=3)
        ax.text(1.02, y, f'{b-a:+.2f}', va='center', fontsize=5.0, color=MUTED, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(order)), [LAYOUT[c] for c in order])
    ax.invert_yaxis()
    ax.set_xlim(.6, 1.0)
    ax.set_xlabel('Committed-pair accuracy')
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=GRID, lw=.4)
    tidy(ax)
    ax.legend(handles=[Line2D([], [], marker='o', ls='', ms=3.6, color=GEOM, label='Geometric'),
                       Line2D([], [], marker='o', ls='', ms=3.6, color=LEARN, label='Learned')],
              loc='lower left', bbox_to_anchor=(-.02, -.30), ncol=2, handletextpad=.3, borderaxespad=0)


def panel_e(fig, records):
    from cottoncross.common import load_json, read_image
    from cottoncross.pairing_model import PairScorer, load_pairnet
    from cottoncross.predict import load_model, predict
    f1 = lambda v: 2*v['inst_tp']/max(2*v['inst_tp']+v['inst_fp']+v['inst_fn'], 1)
    learned = [n for n in records[0]['variants'] if n.startswith('adopted+learned')][0]
    u = float(learned.split('u=')[1][:-1])
    rows = [r for r in records if r['tag'] == 'bcfxnet_s42']
    best = max(rows, key=lambda r: (f1(r['variants'][learned]) - f1(r['variants']['adopted']), -int(r['id'].split('/')[1])))
    letter(fig, 68, 87, 'e', f'Largest test gain: {best["id"]} ({LAYOUT[best["case"]].lower()}), seed 42')
    row = [r for r in load_json(DATA/'manifest.json') if r['id'] == best['id']][0]
    gray = read_image(DATA/row['image'], True)
    model, device = load_model(ROOT/'runs/bcfxnet_s42/best.pt')
    pairnet, _ = load_pairnet(ROOT/'runs/pairing_bcfxnet_s42/best.pt', device)
    b = predict(gray, model, device, tile=384, stride=288)
    bundle = {k: b[k] for k in ('mask', 'center', 'joint', 'moments', 'overlap', 'embed')}
    binary = binarise(bundle).astype(np.uint8)
    truth = load_truth(row)
    _, g0 = junction_graph.analyze(binary, gray, bundle, steps=ADOPTED, costs=COSTS)
    _, g1 = junction_graph.analyze(binary, gray, bundle, steps=ADOPTED, costs=COSTS,
                                   pair_scorer=PairScorer(pairnet, device, bundle, gray, binary, u))
    trees = [cKDTree(np.argwhere(m > 0)[:, ::-1]) for m in truth['instances']]
    for k, (g, name) in enumerate(((g0, 'Geometric pairing'), (g1, 'Learned pairing'))):
        ax = axes_mm(fig, 70 + k*42, 94, 40, 40)
        ax.imshow(np.where(binary > 0, .86, 1.0), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        for f in g['fibers']:
            p = np.asarray(f['points_xy'])
            if len(p) < 2:
                continue
            d = np.stack([t.query(p)[0] for t in trees])
            colour = IDENT[int(np.bincount(np.argmin(d, 0)).argmax()) % len(IDENT)]
            ax.plot(p[:, 0], p[:, 1], color=colour, lw=.9, solid_capstyle='round')
            ax.plot(p[[0, -1], 0], p[[0, -1], 1], 'o', ms=1.6, mfc='white', mec=colour, mew=.5)
        ax.set_xlim(-.5, 383.5); ax.set_ylim(383.5, -.5); ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(FAINT); s.set_linewidth(.4)
        n = len(g['fibers'])
        ax.set_title(f'{name}: {n} trace{"s" if n != 1 else ""}', fontsize=5.5, pad=1.5)
    fibers = int(sum(m.sum() >= 8 for m in truth['instances']))
    fig.text(70/FIG_W, 1-136/FIG_H, f'{fibers} reference fibers. Traces coloured by majority reference fiber; '
             'small circles, trace ends. Selected example.', fontsize=5.0, color=MUTED, va='top')
    return dict(id=best['id'], case=best['case'], geometric_traces=len(g0['fibers']), learned_traces=len(g1['fibers']),
                fibers=fibers)


def main():
    val = json.loads((EVIDENCE/'val/summary.json').read_text(encoding='utf-8'))
    test = json.loads((EVIDENCE/'test/summary.json').read_text(encoding='utf-8'))
    records = json.loads((EVIDENCE/'test/per_image.json').read_text(encoding='utf-8'))
    J = find_junction()
    fig = plt.figure(figsize=(FIG_W/25.4, FIG_H/25.4))
    panel_a(fig, J)
    panel_b(fig, val)
    panel_c(fig, test)
    panel_d(fig, test)
    shown = panel_e(fig, records)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/(NAME+'.pdf'))
    fig.savefig(OUT/(NAME+'.tif'), dpi=1000, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(OUT/(NAME+'.png'), dpi=600)
    plt.close(fig)
    (EVIDENCE/'figure.json').write_text(json.dumps(dict(
        figure=f'docs/figures/{NAME}.pdf', width_mm=FIG_W, height_mm=FIG_H,
        junction=dict(id=J['id'], case=J['case'], geometric=J['geo'], learned=J['learned']), canvas=shown,
        rules=dict(junction='first validation junction in canvas order with four labelled ports where geometric '
                            'matching errs and learned matching is right (seed 42)',
                   canvas='test canvas with the largest trajectory-F1 gain of learned over geometric pairing, '
                          'seed 42, ties to the lower index'),
        sources={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in (
            'results/paper_cea/junction_pairing/val/summary.json',
            'results/paper_cea/junction_pairing/test/summary.json')}), indent=1), encoding='utf-8')
    print(json.dumps(dict(junction=J['id'], canvas=shown)))


if __name__ == '__main__':
    main()
