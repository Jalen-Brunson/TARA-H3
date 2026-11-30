"""Render the illustrations of docs/TARA_REDISTRIBUTE.md (SVG + PNG).

Toy numbers for one output query; the shapes, not the values, are the point. The penalty curve uses the node
defaults (strength 2, window 0.2 s, falloff 0.25 s, cap 6). Results are the measured ranges from the README.
Usage: python docs/illustrations/render_tara_redistribute.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
BLUE, GREY, ORANGE, GREEN, RED, INK = '#2563eb', '#94a3b8', '#f59e0b', '#16a34a', '#dc2626', '#1e293b'


def save(fig, name):
    for ext in ('svg', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def penalty(dt, strength=2.0, window=0.2, falloff=0.25, cap=6.0):
    return np.minimum(strength * (np.maximum(np.abs(dt) - window, 0) / falloff) ** 2, cap)


def attention_modes():
    frames = 12
    times = np.arange(frames) * (4 / 24) * 4  # one latent frame = 4 video frames at 24 fps
    t_query = times[7]
    rng = np.random.default_rng(3)
    ref_logits = 0.4 * rng.standard_normal(frames)
    other_logits = {'text': 1.2, 'pictures': 0.9, 'output itself': 2.3}
    other = np.exp(np.array(list(other_logits.values())))
    ref = np.exp(ref_logits)

    def normalise(o, r):
        total = o.sum() + r.sum()
        return o / total, r / total

    native = normalise(other, ref)
    biased_ref = ref * np.exp(-penalty(times - t_query))
    bias_only = normalise(other, biased_ref)
    # redistribute: the motion video keeps its native total, reordered by the bias
    redistributed = biased_ref / biased_ref.sum() * native[1].sum()
    redistribute = (native[0], redistributed)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), sharey=True)
    labels = list(other_logits) + [f'{i}' for i in range(frames)]
    for ax, (title, (o, r)) in zip(axes, (('native H3', native), ('bias only', bias_only),
                                         ('redistribute', redistribute))):
        colors = [GREY] * len(o) + [ORANGE if i == 7 else BLUE for i in range(frames)]
        ax.bar(range(len(labels)), np.concatenate([o, r]), color=colors)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
        ax.axvline(len(o) - 0.5, color=INK, lw=0.8, ls=':')
        ax.set_title(f'{title}\nreference video share: {r.sum():.0%}   everything else: {o.sum():.0%}', fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('attention weight of one output token')
    fig.text(0.5, -0.14, 'grey: rest of the sequence   |   blue: reference video frames   |   orange: the reference frame at the same moment t',
             ha='center', fontsize=9, color=INK)
    fig.suptitle('Where one output token at time t looks', fontsize=12, y=1.03)
    save(fig, 'tara_redistribute_modes')


def timeline():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={'width_ratios': [1.6, 1]})
    n = 10
    cut = 6
    for i in range(n):
        ax.add_patch(plt.Rectangle((i, 1.4), 0.85, 0.6, color=BLUE if i < cut else GREEN, alpha=0.85))
        ax.add_patch(plt.Rectangle((i, 0), 0.85, 0.6, color='#cbd5e1'))
    ax.annotate('', xy=(5.42, 0.6), xytext=(5.42, 1.4), arrowprops=dict(arrowstyle='->', color=ORANGE, lw=2.5))
    for j, w in ((4, 0.5), (6, 0.5), (3, 0.15), (7, 0.15)):
        ax.annotate('', xy=(5.42, 0.6), xytext=(j + 0.42, 1.4),
                    arrowprops=dict(arrowstyle='->', color=ORANGE, lw=2.5 * w, alpha=0.8))
    ax.axvline(cut - 0.07, ymin=0.55, ymax=0.95, color=RED, lw=2)
    ax.text(cut - 0.07, 2.15, 'cut', color=RED, ha='center', fontsize=9)
    ax.text(-0.2, 1.7, 'reference\n<Video 1>', ha='right', va='center', fontsize=9)
    ax.text(-0.2, 0.3, 'output', ha='right', va='center', fontsize=9)
    ax.text(5.42, -0.35, 'frame t', ha='center', fontsize=9)
    ax.set_xlim(-1.6, n + 0.2)
    ax.set_ylim(-0.6, 2.4)
    ax.axis('off')
    ax.set_title('Each output frame reads the reference frame of the same moment', fontsize=10)

    dt = np.linspace(0, 1.4, 400)
    bx.plot(dt, penalty(dt), color=ORANGE, lw=2.5)
    bx.axvspan(0, 0.2, color=GREEN, alpha=0.12)
    bx.text(0.1, 5.2, 'window\n0.2 s\nno penalty', ha='center', fontsize=8, color=GREEN)
    bx.axhline(6, color=GREY, ls='--', lw=1)
    bx.text(1.38, 5.6, 'cap 6', ha='right', fontsize=8, color=GREY)
    bx.set_xlabel('time distance output vs reference frame (s)')
    bx.set_ylabel('logit penalty')
    bx.set_title('Penalty (strength 2, falloff 0.25 s)', fontsize=10)
    bx.spines[['top', 'right']].set_visible(False)
    save(fig, 'tara_redistribute_timeline')


def results():
    rows = [
        ('no LoRA, restyle\n(4 clips x 2 seeds)', (0.22, 0.93), (0.88, 0.97)),
        ('no LoRA, prompt swap\n(2 clips)', (0.55, 0.81), (0.94, 0.98)),
        ('Open Regenerate 2K IC\n(2 clips)', (0.29, 0.63), (0.85, 0.89)),
        ('Viggle Remake swap\n(3 clips x 2 seeds)', (0.73, 0.97), (0.93, 0.97)),
        ('Akatz Character Swap v1.5\n(2 clips x 2 seeds)', (0.70, 0.93), (0.94, 0.99)),
        ('Motion Transfer TARA v1.0\n(2 clips x 2 seeds)', (0.07, 0.87), (0.78, 0.99)),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for y, (name, nat, red) in enumerate(reversed(rows)):
        ax.plot(nat, [y + 0.12] * 2, color=GREY, lw=7, solid_capstyle='round')
        ax.plot(red, [y - 0.12] * 2, color=BLUE, lw=7, solid_capstyle='round')
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel('body-pose correlation with the reference (DWPose, clips with hard cuts; higher = in time)')
    ax.plot([], [], color=GREY, lw=7, label='native H3 (range)')
    ax.plot([], [], color=BLUE, lw=7, label='redistribute (range)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('Measured timing: native H3 vs redistribute', fontsize=11)
    save(fig, 'tara_redistribute_results')


if __name__ == '__main__':
    attention_modes()
    timeline()
    results()
    print('rendered', OUT)
