"""Compare the mean_profile_<build>.txt files in ../results/ with the DNS in reference/.

    python3 compare.py          prints tables, and writes ../results/compare.png if matplotlib is installed
"""
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), 'results')
COLS = ('u+', 'urms+', 'vrms+', 'wrms+', 'uv+')
POINTS = (1, 2, 5, 10, 15, 20, 30, 50, 70, 100)       # y+; stop at 100: above it our symmetry plane changes the flow


def read(path):
    """Rows (y+, u+, urms+, vrms+, wrms+, uv+); lines that are not numbers are comments."""
    rows = []
    for line in open(path):
        try:
            rows.append([float(x) for x in line.split()][1:7])
        except ValueError:
            pass
    return [r for r in rows if r]


def interp(rows, yp, c):
    for a, b in zip(rows, rows[1:]):
        if a[0] <= yp <= b[0]:
            return a[c] + (b[c] - a[c])*(yp - a[0])/(b[0] - a[0])
    return float('nan')                                # outside the profile


def main():
    dns = read(os.path.join(HERE, 'reference', 'chann180.dat'))
    runs = {os.path.basename(f)[13:-4]: read(f) for f in sorted(glob.glob(os.path.join(RESULTS, 'mean_profile_*.txt')))}
    if not runs:
        raise SystemExit('no mean_profile_*.txt in results/: run a build and move its mean_profile file there')
    for c, name in enumerate(COLS, 1):
        print('\n%-8s%9s' % (name, 'DNS') + ''.join('%9s' % r for r in runs))
        for yp in POINTS:
            print('y+ %-5g%9.3f' % (yp, interp(dns, yp, c)) + ''.join('%9.3f' % interp(r, yp, c) for r in runs.values()))
    try:
        import matplotlib
    except ImportError:
        return
    matplotlib.use('Agg')
    plot(dns, runs)
    print('\nwrote results/compare.png')


def plot(dns, runs):
    cut = lambda rows: [r for r in rows if r[0] <= POINTS[-1]]
    dns, runs = cut(dns), {n: cut(rows) for n, rows in runs.items()}
    import matplotlib.pyplot as plt
    ink, grey = '#191919', '#666666'
    styles = {'fp64': ('#257de0', '-'), 'fp32': ('#f47230', '--'), 'amp': ('#00b894', '-.'), 'smp': ('#f2a600', ':')}
    titles = ('Mean velocity, $u^+$', "Streamwise fluctuation, $u'^+$", "Wall-normal fluctuation, $v'^+$",
              "Spanwise fluctuation, $w'^+$", "Shear stress, $\\overline{u'v'}^+$")
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': grey, 'axes.labelcolor': grey, 'xtick.color': grey,
                         'ytick.color': grey, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), constrained_layout=True)
    for c, (ax, title) in enumerate(zip(axes.flat, titles), 1):
        ax.plot([r[0] for r in dns], [r[c] for r in dns], 'o', ms=4.5, mfc='white', mec=ink, mew=0.9, label='DNS')
        for name, rows in runs.items():
            color, line = styles.get(name, (grey, '-'))
            ax.plot([r[0] for r in rows], [r[c] for r in rows], color=color, ls=line, lw=2, label=name.upper())
        ax.set_title(title, loc='left', color=ink, fontsize=10)
        ax.set(xlabel='$y^+$', xlim=(0, POINTS[-1]))
        ax.grid(color='#e6e6e6', lw=0.6)
        ax.set_axisbelow(True)
    axes[0, 0].set(xscale='log', xlim=(0.7, POINTS[-1]))
    note = axes[1, 2]
    note.axis('off')
    note.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper left', frameon=False, fontsize=10, handlelength=3.2)
    note.text(0.04, 0.02, 'DNS: Bernardini, Pirozzoli & Orlandi (2014)', transform=note.transAxes, color=grey, va='bottom')
    fig.savefig(os.path.join(RESULTS, 'compare.png'), dpi=160)


if __name__ == '__main__':
    main()
