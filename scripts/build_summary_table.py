"""Aggregate per-config metrics JSONs into a single markdown table."""
import os, json, glob, argparse

ROW_ORDER = [
    'cfg1_mood_3t__T1',
    'cfg2_mood_ixi_3t__T1',
    'cfg3_mood_ixi_3t_15t__T1',
    'cfg4_ixi_3t_t2__T2',
    'cfg5_ixi_15t_t2__T2',
    'cfg6_ixi_3t_15t_t2__T2',
    'cfg7_mood_ixi_3t_t1t2__T2',
    'cfg8_mood_ixi_3t_t1t2__T1',
    'cfg9_mood_ixi_all_t1t2__T1',
    'cfg10_mood_ixi_all_t1t2__T2',
]
PRETTY = {
    'cfg1_mood_3t__T1':            ('MOOD 3T',                'T1'),
    'cfg2_mood_ixi_3t__T1':        ('MOOD+IXI 3T',            'T1'),
    'cfg3_mood_ixi_3t_15t__T1':    ('MOOD+IXI 3T+1.5T',       'T1'),
    'cfg4_ixi_3t_t2__T2':          ('IXI 3T T2',              'T2'),
    'cfg5_ixi_15t_t2__T2':         ('IXI 1.5T T2',            'T2'),
    'cfg6_ixi_3t_15t_t2__T2':      ('IXI 3T+1.5T T2',         'T2'),
    'cfg7_mood_ixi_3t_t1t2__T2':   ('MOOD+IXI 3T T1+T2',      'T2'),
    'cfg8_mood_ixi_3t_t1t2__T1':   ('MOOD+IXI 3T T1+T2',      'T1'),
    'cfg9_mood_ixi_all_t1t2__T1':  ('MOOD+IXI ALL T1+T2',     'T1'),
    'cfg10_mood_ixi_all_t1t2__T2': ('MOOD+IXI ALL T1+T2',     'T2'),
}

def fmt(d):
    if d is None or 'median' not in d:
        return '—'
    return f'{d["median"]:.3f} [{d["q25"]:.3f}–{d["q75"]:.3f}]'

def fmt_ci(d):
    if d is None or 'median' not in d:
        return '—'
    return f'{d["median"]:.3f} ({d["ci_lo"]:.3f}–{d["ci_hi"]:.3f})'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='results/paper_full')
    ap.add_argument('--out', default='results/paper_full/SUMMARY.md')
    args = ap.parse_args()

    rows = {}
    for cfg in ROW_ORDER:
        p = os.path.join(args.dir, f'{cfg}.metrics.json')
        if os.path.exists(p):
            with open(p) as fp: rows[cfg] = json.load(fp)
        else:
            rows[cfg] = None

    lines = []
    lines.append('# StRegA reproduction — paper-faithful inference (full BraTS20)\n')
    lines.append('Pipeline: cceVAE2D (fmap=64,128,256; z=256), score = max(0, recon-input), '
                 'clamp(>0.2→1), per-slice Otsu, area_opening(256), brain-mask intersection, '
                 'CropOrPad to 256 frame for inference, resampled back to 240 native for Dice/AUROC.\n')
    lines.append('All metrics are median [IQR] and median (95% CI bootstrap, n=2000).\n')
    lines.append('Pixel-area buckets: small≤494, medium 494–2270, large>2270.\n')

    # === Table 1: per-slice Dice (overall + S/M/L) ===
    lines.append('\n## Slice Dice (median [IQR])\n')
    lines.append('| # | Train data | Mod | n_slices | Overall | Small | Medium | Large |')
    lines.append('|---|---|---|---:|---|---|---|---|')
    for i, cfg in enumerate(ROW_ORDER, 1):
        r = rows.get(cfg)
        if r is None:
            lines.append(f'| {i} | {PRETTY[cfg][0]} | {PRETTY[cfg][1]} | — | — | — | — | — |')
            continue
        sd = r['slice_dice']
        lines.append(f'| {i} | {PRETTY[cfg][0]} | {PRETTY[cfg][1]} | {sd["overall"]["n"]} | '
                     f'{fmt(sd["overall"])} | {fmt(sd.get("small"))} | {fmt(sd.get("medium"))} | {fmt(sd.get("large"))} |')

    # === Table 2: per-slice Dice with 95% CI ===
    lines.append('\n## Slice Dice (median, 95% CI)\n')
    lines.append('| # | Train data | Mod | Overall | Small | Medium | Large |')
    lines.append('|---|---|---|---|---|---|---|')
    for i, cfg in enumerate(ROW_ORDER, 1):
        r = rows.get(cfg)
        if r is None:
            lines.append(f'| {i} | {PRETTY[cfg][0]} | {PRETTY[cfg][1]} | — | — | — | — |')
            continue
        sd = r['slice_dice']
        lines.append(f'| {i} | {PRETTY[cfg][0]} | {PRETTY[cfg][1]} | '
                     f'{fmt_ci(sd["overall"])} | {fmt_ci(sd.get("small"))} | {fmt_ci(sd.get("medium"))} | {fmt_ci(sd.get("large"))} |')

    # === Table 3: volume Dice ===
    lines.append('\n## Volume Dice (median [IQR] / median 95% CI)\n')
    lines.append('| # | Train data | Mod | n_subj | median [IQR] | median (95% CI) |')
    lines.append('|---|---|---|---:|---|---|')
    for i, cfg in enumerate(ROW_ORDER, 1):
        r = rows.get(cfg)
        if r is None:
            lines.append(f'| {i} | {PRETTY[cfg][0]} | {PRETTY[cfg][1]} | — | — | — |')
            continue
        vd = r['volume_dice']
        lines.append(f'| {i} | {PRETTY[cfg][0]} | {PRETTY[cfg][1]} | {vd["overall"]["n"]} | '
                     f'{fmt(vd["overall"])} | {fmt_ci(vd["overall"])} |')

    # === Table 4: per-slice AUROC ===
    lines.append('\n## Slice AUROC (median [IQR])\n')
    lines.append('| # | Train data | Mod | Overall | Small | Medium | Large |')
    lines.append('|---|---|---|---|---|---|---|')
    for i, cfg in enumerate(ROW_ORDER, 1):
        r = rows.get(cfg)
        if r is None:
            lines.append(f'| {i} | {PRETTY[cfg][0]} | {PRETTY[cfg][1]} | — | — | — | — |')
            continue
        sa = r['slice_auroc']
        lines.append(f'| {i} | {PRETTY[cfg][0]} | {PRETTY[cfg][1]} | '
                     f'{fmt(sa["overall"])} | {fmt(sa.get("small"))} | {fmt(sa.get("medium"))} | {fmt(sa.get("large"))} |')

    out = '\n'.join(lines) + '\n'
    with open(args.out, 'w') as fp: fp.write(out)
    print(out)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
