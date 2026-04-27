import sys
import numpy as np
import matplotlib.pyplot as plt
import colormaps as cmaps

sys.path.append("../")
import utils

plt.rcParams.update(
    {
        "text.usetex": True,
        "mathtext.fontset": "cm",
        "font.family": "cmu serif",
        "font.size": 16,
    }
)
plt.rc("text.latex", preamble=r"\usepackage{amsmath}")


def main():

    sizes = [utils.SystemSize.LARGE, utils.SystemSize.LARGE, utils.SystemSize.HUGE]
    k_vals = [500.0, 500.0, 500.0]
    run_nos = [2, 1, 2]

    plt.figure(figsize=(8, 6))

    colors = cmaps.bold
    shift = 0.0
    alpha = 0.3
    normalize = 11
    ind_pc = 6
    ind_without_pc = 11
    pc_col_base = colors(ind_pc / normalize)
    large_pc_col = adjust_color_brightness(pc_col_base, amount=0.8)
    no_pc_col = colors(ind_without_pc / normalize)
    huge_pc_col = adjust_color_brightness(pc_col_base, amount=1.2)

    line_cols = [large_pc_col, no_pc_col, huge_pc_col]
    labels = ["With PC", "Without PC", "With PC (4x size)"]
    line_styles = ["-", "-", "--"]

    handles = []
    for size, k, run_no, line_col, label, line_style in zip(
        sizes, k_vals, run_nos, line_cols, labels, line_styles
    ):
        save_dir = utils.get_save_dir(k, size, run_no=run_no)
        res_file = save_dir + "residuals.csv"
        res = parse_residuals(res_file)
        mean_res = np.nanmean(res, axis=0)
        std_res = np.nanstd(res, axis=0)

        x = np.arange(mean_res.shape[0])
        lower = np.clip(mean_res - std_res, a_min=np.finfo(float).tiny, a_max=None)
        upper = mean_res + std_res
        plt.fill_between(x, lower, upper, color=line_col, alpha=alpha)
        line = plt.plot(
            x, mean_res, label=label, linewidth=4, color=line_col, linestyle=line_style
        )
        handles.append(line[0])

    plt.yscale("log")
    plt.xscale("linear")

    plt.xlim(1, 60)
    plt.ylim(1e-5, 1)

    plt.xlabel("Iteration count")
    plt.ylabel("Residual")
    # plt.title(f"Residuals over Time (k={k}, size={size.value})")
    # plt.legend(
    #     [mean_pc[0], mean_no_pc[0]], ["With PC", "Without PC"], loc="lower right"
    # )
    plt.legend(
        [handles[0], handles[2], handles[1]],
        [labels[0], labels[2], labels[1]],
        loc="lower right",
    )
    plt.grid()
    # plt.show()
    plt.tight_layout()
    plt.savefig("res.svg", dpi=300)


# Source - https://stackoverflow.com/a/49601444
# Posted by Ian Hincks, modified by community. See post 'Timeline' for change history
# Retrieved 2026-04-27, License - CC BY-SA 4.0
def adjust_color_brightness(color, amount=1.0):
    """
    Lightens the given color by multiplying (1-luminosity) by the given amount.
    Input can be matplotlib color string, hex string, or RGB tuple.

    Values < 1 will lighten the color, values > 1 will darken the color.
    """
    import matplotlib.colors as mc
    import colorsys

    try:
        c = mc.cnames[color]
    except:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])


def parse_residuals(fname):

    ctr = 0
    with open(fname, "r") as f:
        lines = f.readlines()
        steps = []
        res_values = []
        for line in lines:
            parts = line.strip().split(",")
            steps.append(int(parts[0]))
            res_values.append([float(r) for r in parts[1:]])
            ctr += 1
            # if ctr > 10:
            # break

    max_len = max(len(r) for r in res_values)
    residuals_array = np.full((len(steps), max_len), np.nan)
    for i, res in enumerate(res_values):
        residuals_array[i, : len(res)] = res

    return residuals_array


if __name__ == "__main__":
    main()
