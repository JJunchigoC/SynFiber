"""Publication tables and artwork for the newly trained current-version ablations."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
from run_module_ablation import OUT,DATA,CONFIGS,SEEDS,VARIANTS,read,sha,save,tag_for
from ablation_supplement import make_figure,table_tex,KEYS,LABELS

PAPER=ROOT/'docs/paper'
FIGURES=ROOT/'docs/figures'
NAMES=('Full BCFX-Net','Without context','Without rejection')
FIGURE='Figure_S7_module_ablation'
CAPTION=(
    'Module ablation of the current 18-channel BCFX-Net, retrained on a shared newly '
    'generated synthetic corpus (4,096 training, 256 validation and 512 test images). '
    'Each variant uses seeds 42, 43 and 44 and 2,400 optimization steps; checkpoints '
    'are selected on validation data only. (a) Image-macro overlap and structural scores; '
    'small points show individual seed means and error bars show sample seed SD. '
    '(b) Precision and recall at fixed evaluation thresholds, with marginal seed SD; '
    'these points are not a threshold-swept PR curve. (c) Change after module removal '
    'relative to the retrained full model, paired by seed and expressed in percentage '
    'points (mean +/- sample SD). Positive values indicate that removal increases the '
    'metric. The removed modules include their associated auxiliary supervision. '
    'Axes in (a) and (b) are cropped. This new controlled experiment is reported '
    'separately from the archived main comparison and is not a real-image evaluation.'
)


def collect():
    protocol=read(OUT/'protocol.json')
    if read(OUT/'status.json')['state']!='complete':
        raise ValueError('All nine training and test evaluations must finish before publication')
    for rel,digest in protocol['source_sha256'].items():
        if sha(OUT/'source_snapshot'/rel)!=digest:
            raise ValueError(f'Changed source snapshot: {rel}')
    if sha(DATA/'manifest.json')!=protocol['manifest_sha256']:
        raise ValueError('Changed dataset manifest')
    for rel,digest in protocol['input_sha256'].items():
        if sha(DATA/rel)!=digest:raise ValueError(f'Changed dataset input: {rel}')
    ids=[r['id'] for r in read(DATA/'manifest.json') if r['split']=='test']
    arrays,params={},{}
    evidence={}
    for variant in VARIANTS:
        runs=[]
        for seed in SEEDS:
            tag=tag_for(variant,seed);folder=OUT/'evaluations'/tag
            cfg=read(CONFIGS/f'{tag}.json')
            full=read(CONFIGS/f'{tag_for("full",seed)}.json')
            expected=json.loads(json.dumps(full))
            if variant!='full':expected['model']['use_context' if variant=='no_context' else 'use_rejection']=False
            if cfg!=expected or cfg!=protocol['configs'][tag]:
                raise ValueError(f'{tag}: configuration is not the intended controlled variant')
            prov=read(folder/'provenance.json')
            if prov!={'checkpoint_sha256':sha(ROOT/'runs'/tag/'best.pt'),
                      'protocol_sha256':sha(OUT/'protocol.json'),
                      'config_sha256':sha(CONFIGS/f'{tag}.json')}:
                raise ValueError(f'{tag}: provenance mismatch')
            rows=read(folder/'per_image.json')
            if len(rows)!=512 or [r['id'] for r in rows]!=ids:
                raise ValueError(f'{tag}: test image IDs differ')
            a=np.array([[r[k] for k in KEYS] for r in rows])
            if not np.isfinite(a).all() or np.any((a<0)|(a>1)):
                raise ValueError(f'{tag}: invalid scores')
            np.testing.assert_allclose(a.mean(0),[read(folder/'metrics.json')['mean'][k] for k in KEYS],rtol=0,atol=1e-12)
            summary=read(ROOT/'runs'/tag/'summary.json')
            if summary['steps']!=2400:raise ValueError(f'{tag}: incomplete training')
            params.setdefault(variant,summary['parameters'])
            if params[variant]!=summary['parameters']:raise ValueError(f'{tag}: parameter counts differ')
            runs.append(a)
            evidence[tag]=dict(per_image_sha256=sha(folder/'per_image.json'),**prov)
        arrays[variant]=np.stack(runs)
    return arrays,params,evidence


def build():
    PAPER.mkdir(parents=True,exist_ok=True)
    FIGURES.mkdir(parents=True,exist_ok=True)
    arrays,params,evidence=collect()
    means={v:a.mean(1) for v,a in arrays.items()}
    summary={v:dict(mean=m.mean(0).tolist(),sd=m.std(0,ddof=1).tolist(),
                    per_seed=m.tolist(),parameters=params[v]) for v,m in means.items()}
    deltas={v:100*(means[v]-means['full']) for v in VARIANTS[1:]}
    save(OUT/'report.json',dict(metrics=KEYS,summary=summary,
         removal_minus_full_pp={v:dict(mean=d.mean(0).tolist(),sd=d.std(0,ddof=1).tolist()) for v,d in deltas.items()},
         n_distinct_images=512,seeds=SEEDS,evidence=evidence,protocol_sha256=sha(OUT/'protocol.json'),
         source='new current-version training, independent of archived main-table scores',
         generator_sha256=sha(__file__)))
    with (OUT/'seed_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['variant','seed','images','parameters',*KEYS])
        for v in VARIANTS:
            for i,s in enumerate(SEEDS):w.writerow([v,s,512,params[v],*means[v][i]])
    rows=[];plain=[]
    for j,label in enumerate(LABELS):
        rows.append([label]+[f'{summary[v]["mean"][j]:.4f} $\\pm$ {summary[v]["sd"][j]:.4f}' for v in VARIANTS])
        plain.append([label]+[f'{summary[v]["mean"][j]:.4f} +/- {summary[v]["sd"][j]:.4f}' for v in VARIANTS])
    headers=['Metric',*NAMES]
    caption='Module ablation of the current BCFX-Net on 512 newly generated synthetic test images. All three variants are trained afresh with seeds 42, 43 and 44. Image-macro metrics are summarized as mean $\\pm$ sample seed SD. These results belong to a new controlled experiment and do not replace the archived main-table scores.'
    (PAPER/'ablation_S8_metrics.tex').write_text(table_tex(8,caption,headers,rows,'lccc'),encoding='utf-8')
    design=[[NAMES[i],'No' if i==1 else 'Yes','No' if i==2 else 'Yes',f'{params[v]:,}'] for i,v in enumerate(VARIANTS)]
    design_headers=['Variant','Context','Rejection','Parameters']
    design_caption='Controlled module configurations. Removing context also removes its auxiliary foreground head and loss, while retaining local feature fusion. Removing rejection also removes its nonnegative penalty and rejection/hard-negative losses. All other loss weights and training settings are held fixed, including 2,400 steps, batch size 8 and validation-only EMA selection. Within each seed, an independent data-loader generator matches batch order; single-process augmentation is also seeded identically. There is no combined-removal arm; interactions are not estimated.'
    (PAPER/'ablation_S9_design.tex').write_text(table_tex(9,design_caption,design_headers,design,'lccr'),encoding='utf-8')
    for name,hs,rs in [('S8_metrics.csv',headers,plain),('S9_design.csv',design_headers,design)]:
        with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(hs);w.writerows(rs)
    with (OUT/'paired_removal.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['removal','metric','mean_change_pp','paired_seed_sd_pp'])
        for v,d in deltas.items():
            for j,k in enumerate(KEYS):w.writerow([v,k,d[:,j].mean(),d[:,j].std(ddof=1)])
    fig=make_figure(means,VARIANTS,NAMES,
                    'New matched training  |  512 test images  |  3 seeds  |  Mean +/- sample SD')
    for suffix in ['pdf','svg','png','tif']:
        kw={'dpi':1000,'pil_kwargs':{'compression':'tiff_lzw'}} if suffix=='tif' else {'dpi':240}
        fig.savefig(FIGURES/f'{FIGURE}.{suffix}',**kw)
    with PdfPages(PAPER/'ablation_supplement.pdf') as pdf:
        pdf.savefig(fig)
        for number,title,hs,rs,note in [
            (8,'Current-version module ablation',headers,plain,
             'All 9 models trained afresh: 4,096 train / 256 validation / 512 test images; seeds 42, 43, 44.\n'
             'Metrics are image-macro means per seed, then mean +/- sample SD over seeds.\n'
             'The test corpus is newly generated; these results do not replace the archived main comparison.'),
            (9,'Controlled configuration and interpretation',design_headers,design,
             'Shared: 2,400 steps; batch 8; AdamW; learning rate 0.0012; weight decay 0.0001.\n'
             'Checkpoints selected by synthetic validation only; fixed evaluation thresholds.\n'
             'Context removal also removes the context mask head and auxiliary loss; local fusion stays.\n'
             'Rejection removal also removes the logit penalty and rejection/hard-negative losses.\n'
             'The study measures module-plus-supervision contributions, not isolated loss terms.\n'
             'Three seeds share one test collection; seed SD is not a confidence interval.\n'
             'No simultaneous-removal arm is included; module interactions are not quantified.')]:
            page=plt.figure(figsize=(10,6));ax=page.add_axes([.04,.36,.92,.43]);ax.axis('off')
            page.text(.05,.92,f'Table S{number}. {title}',fontsize=13,weight='bold')
            table=ax.table(cellText=rs,colLabels=hs,loc='center',cellLoc='center')
            table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.8)
            for (r,c),cell in table.get_celld().items():
                cell.set_edgecolor('#D5E0E3');cell.set_linewidth(.5)
                if r==0:cell.set_facecolor('#DFECEE');cell.set_text_props(weight='bold')
            page.text(.05,.27,note,fontsize=9,va='top',linespacing=1.5)
            pdf.savefig(page);plt.close(page)
    plt.close(fig)
    (PAPER/'Ablation_figure_captions.txt').write_text('Figure S7. '+CAPTION+'\n',encoding='utf-8')
    # Data-derived prose is kept in a separate input so future rebuilds retain exact values.
    full=summary['full']['mean'];context=summary['no_context']['mean'];reject=summary['no_rejection']['mean']
    context_dice=deltas['no_context'][:,0]
    context_note=(
        f'The Dice effect of context removal varies in sign across seeds '
        f'(range ${context_dice.min():+.3f}$ to ${context_dice.max():+.3f}$ percentage points), '
        'so the mean difference does not establish a uniform benefit of context. '
        if context_dice.min()<0<context_dice.max() else '')
    rejection_note=(
        'At all three matched seeds, rejection removal lowers precision and raises recall, '
        'consistent with a more selective foreground decision when rejection is enabled. '
        if np.all(deltas['no_rejection'][:,2]<0) and np.all(deltas['no_rejection'][:,3]>0) else '')
    text=(
        'Supplementary Tables S8 and S9 and Figure S7 report the newly trained module ablation. '
        f'The retrained full model obtains Dice {full[0]:.4f}, clDice {full[4]:.4f} and centerline F1 {full[5]:.4f}. '
        f'Removing context changes these scores to {context[0]:.4f}, {context[4]:.4f} and {context[5]:.4f}, respectively; '
        f'the mean Dice change is ${100*(context[0]-full[0]):+.3f}$ percentage points. '
        +context_note+
        f'Removing rejection yields Dice {reject[0]:.4f}, clDice {reject[4]:.4f} and centerline F1 {reject[5]:.4f}.\n\n'
        f'For the full model, precision and recall are {full[2]:.4f} and {full[3]:.4f}; '
        f'without rejection they are {reject[2]:.4f} and {reject[3]:.4f}. '
        +rejection_note+
        'Figure S7 therefore presents all six metric changes rather than ranking modules by Dice alone. '
        'Error bars for removal effects use differences between matched seed-level means. '
        'The results concern complete module removals with their associated supervision under the new shared corpus; '
        'they neither replace the archived main comparison nor establish effects on independent real photographs.\n')
    (PAPER/'ablation_results.tex').write_text(text,encoding='utf-8')
    guide=PAPER/'模块消融说明.md'
    intro=(guide.read_text(encoding='utf-8').split('\n## 实际结果',1)[0] if guide.exists()
           else '# 模块消融说明\n\n基于独立再生成语料和三种子实验记录；以根目录论文 PDF 为正文。\n')
    lines=['','## 实际结果','',
           '九次当前版本训练及测试已完成，图表由全部逐图记录重算。以下数值来自新生成的共享测试集，与历史主表分开报告。','',
           '| 指标 | 完整 BCFX-Net | 去上下文 | 去拒绝 |',
           '|---|---:|---:|---:|']
    lines += ['| '+' | '.join(row)+' |' for row in plain]
    lines += ['',f'![当前版本模块消融](../figures/{FIGURE}.png)','',
              '[补充材料 PDF](ablation_supplement.pdf) · [表 S8](ablation_S8_metrics.tex) · [表 S9](ablation_S9_design.tex)',
              '', '[逐种子指标](../../results/paper_cea/module_ablation_v1/seed_metrics.csv) · '
              '[配对移除效果](../../results/paper_cea/module_ablation_v1/paired_removal.csv)',
              '', '图中的误差条为三个种子之间的样本标准差；未进行显著性检验。',
              '', f'去上下文相对完整模型的 Dice 配对变化范围：{context_dice.min():+.3f} 至 {context_dice.max():+.3f} 个百分点。',
              ('本次变化有正有负，说明上下文效果存在种子波动，不能表述为每个种子均受益。'
               if context_dice.min()<0<context_dice.max() else '结果应结合三个种子的波动范围解释。')]
    guide.write_text(intro+'\n'.join(lines)+'\n',encoding='utf-8')
    report=read(OUT/'report.json')
    report['plotting_helper_sha256']=sha(Path(__file__).with_name('ablation_supplement.py'))
    report['figure']=dict(name=FIGURE,width_mm=183,height_mm=128,tiff_dpi=1000,
                         files_sha256={suffix:sha(FIGURES/f'{FIGURE}.{suffix}') for suffix in ['pdf','svg','png','tif']})
    save(OUT/'report.json',report)
    print('Generated current-version Figure S7, Tables S8-S9, numerical manuscript input and supplement PDF.')


if __name__=='__main__':build()
