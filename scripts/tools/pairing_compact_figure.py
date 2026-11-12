"""Compact learned-pairing artwork from archived measurements and vector panels.

No inference or retraining is performed. Original PDF panels are placed as PDF
objects, preserving their recorded geometry, colours and reference-based colouring.
Run: python -X utf8 scripts/tools/pairing_compact_figure.py
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'docs/figures'
EVIDENCE = ROOT / 'results/paper_cea/junction_pairing'
W, H = 155, 81
PT = 72 / 25.4
INK, MUTED, GRID = '#222222', '#60666B', '#E2E6E9'
COLORS = ['#9BA5AE', '#728B9B', '#007A87']


def main():
    test = json.loads((EVIDENCE / 'test/summary.json').read_text())
    original = OUT / 'Figure_learned_pairing.pdf'
    record = json.loads((EVIDENCE / 'figure.json').read_text())
    for name, digest in record['sources'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    assert record['canvas']['id'] == 'test/00173'
    assert test['selected_unmatched'] == 2.0
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7,
                         'pdf.fonttype': 42, 'axes.linewidth': .5,
                         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5})
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def text(x, y, label, **kw):
        fig.text(x / W, 1 - y / H, label, va='top', color=INK, **kw)

    def title(x, y, letter, label):
        text(x, y, letter, fontsize=9, fontweight='bold')
        text(x + 4, y + .25, label, fontsize=8)

    title(2, 2, 'a', 'Learn which branches belong to one fiber')
    text(11, 8, 'Image', ha='center', fontsize=6.5)
    text(33, 8, 'Port masks', ha='center', fontsize=6.5)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(H, 0)); ax.axis('off')
    for x, width, label in [(54, 22, 'PairNet'), (87, 26, 'Same-fiber\nprobability'),
                             (124, 29, 'Joint matching\nFiber tracks')]:
        ax.add_patch(FancyBboxPatch((x, 12), width, 13,
                     boxstyle='round,pad=0,rounding_size=1.2',
                     facecolor='#EFF5F6', edgecolor=COLORS[2], linewidth=.7))
        ax.text(x + width / 2, 18.5, label, ha='center', va='center', fontsize=7)
    for start, end in [(43, 53), (77, 86), (114, 123)]:
        ax.add_patch(FancyArrowPatch((start, 18.5), (end, 18.5),
                     arrowstyle='-|>', mutation_scale=8, linewidth=.7, color=INK))
    text(2, 30, 'Network outputs and local geometry supply additional inputs.', fontsize=6.5)
    text(123, 28, 'Validation-selected $u=2$', fontsize=6.1)

    title(2, 37, 'b', 'Test performance')
    title(88, 37, 'c', 'Selected recovery example')
    variants = test['summary']['variants']
    learned = next(n for n in variants if n.startswith('adopted+learned'))
    names = ['adopted', 'adopted+embedding', learned]
    for k, (metric, label, limits, ticks) in enumerate([
            ('pair_accuracy', 'Pair accuracy', (.82, .93), [.82, .87, .92]),
            ('trajectory_f1', 'Track F1', (.62, .71), [.62, .66, .70])]):
        plot = fig.add_axes([(22 + 33 * k) / W, 1 - 72 / H, 25 / W, 25 / H])
        for y, (name, color) in enumerate(zip(names, COLORS)):
            v = variants[name][metric]
            plot.scatter(v['per_seed'], [y] * 3, s=12, facecolors='white',
                         edgecolors=color, linewidths=.7, zorder=3)
            plot.scatter(v['mean'], y, s=26, c=color, zorder=4)
            plot.text(v['mean'], y - .25, f"{v['mean']:.3f}", ha='center',
                      va='bottom', fontsize=6, color=INK)
        plot.set(yticks=[0, 1, 2], yticklabels=['Geometric', '+ embedding', 'Learned'] if k == 0 else [''] * 3,
                 ylim=(2.45, -.6), xlim=limits, xticks=ticks)
        plot.set_title(label, fontsize=7, pad=4)
        plot.tick_params(axis='y', length=0, pad=3)
        plot.tick_params(axis='x', length=2)
        plot.grid(axis='x', color=GRID, linewidth=.5)
        for side in ('top', 'right', 'left'):
            plot.spines[side].set_visible(False)
    text(2, 78, '512 canvases; filled: mean, open: seeds; axes cropped.', fontsize=6.1)
    for x, label in [(89, 'Geometric'), (122, 'Learned')]:
        text(x + 15, 43, label, ha='center', fontsize=7)
    text(88, 78, 'test/00173; seed 42; two reference fibers.', fontsize=6.1)

    tmp = ROOT / 'tmp/pdfs'
    tmp.mkdir(parents=True, exist_ok=True)
    base = tmp / 'pairing_compact_base.pdf'
    fig.savefig(base)
    plt.close(fig)
    output = OUT / 'Figure_learned_pairing_compact.pdf'
    doc, source = pymupdf.open(base), pymupdf.open(original)
    def rect(x, y, w, h):
        return pymupdf.Rect(x * PT, y * PT, (x + w) * PT, (y + h) * PT)
    # Exact panel crops: input, ports, geometric tracks, learned tracks.
    for dest, clip in [((2, 11, 18, 18), (1, 8.5, 16, 16)),
                       ((24, 11, 18, 18), (53.8, 8.5, 16, 16)),
                       ((89, 47, 30, 30), (70, 94, 40, 40)),
                       ((122, 47, 30, 30), (112, 94, 40, 40))]:
        doc[0].show_pdf_page(rect(*dest), source, 0, clip=rect(*clip))
    doc.save(output, garbage=4, deflate=True)
    doc.close(); source.close()
    with pymupdf.open(output) as doc:
        doc[0].get_pixmap(dpi=220).save(output.with_suffix('.png'))
    provenance = dict(source_pdf=str(original.relative_to(ROOT)),
                      source_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                      width_mm=W, height_mm=H, source_height_mm=150,
                      reused_panels=['validation image', 'port masks', 'test/00173 tracks'],
                      omitted_panels=['validation cost sweep', 'per-layout scores', 'probability matrix'],
                      test_summary_sha256=hashlib.sha256((EVIDENCE/'test/summary.json').read_bytes()).hexdigest(),
                      example_selection=record['rules']['canvas'])
    (EVIDENCE / 'figure_compact.json').write_text(json.dumps(provenance, indent=2))
    print(output)


if __name__ == '__main__':
    main()
