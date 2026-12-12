"""Figures of the gap-resolution round (600 dpi PNG + vector PDF), built only from result files written by the analysis
scripts; every figure has a CSV/JSON of its plotted data beside it in outputs/figures_v3/data.
Usage: python3 fig_v2.py [name ...]"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, cm
from lcbf_mc import OUT

FD = os.path.join(OUT, "figures_v3"); DD = os.path.join(FD, "data"); os.makedirs(DD, exist_ok=True)
CASES = ["Harare", "Regensburg", "Xian"]; LAB = {"Harare": "Harare dwelling", "Regensburg": "Regensburg office", "Xian": "Xi'an residential"}
ALGS = ["NSGA-II", "GA", "DE", "PSO", "SA", "Random"]
ACOL = {"NSGA-II": "#1f4e79", "GA": "#2e8b57", "DE": "#b8860b", "PSO": "#8b3a62", "SA": "#c0504d", "Random": "#7f7f7f", "DIRECT": "#000000", "Gurobi": "#ff7f0e"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def J(case, *p):
    fn = os.path.join(OUT, case.lower(), *p); return json.load(open(fn)) if os.path.exists(fn) else None


def save(fig, name, data=None):
    for ext in ("png", "pdf"): fig.savefig(os.path.join(FD, f"{name}.{ext}"), dpi=600)
    plt.close(fig)
    if data is not None:
        if isinstance(data, pd.DataFrame): data.to_csv(os.path.join(DD, f"{name}.csv"), index=False)
        else: json.dump(data, open(os.path.join(DD, f"{name}.json"), "w"), indent=0, default=float)
    print("saved", name)


# ------------------------------------------------------------------ 3D landscape
def landscape():
    from lcbf_mc import model as M
    from case_setup import setup
    from matplotlib.lines import Line2D
    VL = {"roof_pv": "roof-PV coverage (–)", "hood": "hood depth (m)", "bipv": "BIPV coverage (–)", "g1": "G$_1$ (W m$^{-2}$)", "g2": "G$_2$ (W m$^{-2}$)",
          "wwr_n": "north WWR (–)", "wwr_e": "east WWR (–)", "wall_ins": "wall insulation (m)", "roof_ins": "roof insulation (m)"}
    for case in CASES:
        fn = os.path.join(OUT, case.lower(), "optimisation_v3", "landscape.npz"); meta = J(case, "optimisation_v3", "landscape.json")
        if not os.path.exists(fn): continue
        d = np.load(fn); g1, g2, R, feas = d["g1"], d["g2"], d["R"], d["feas"]; W = R[..., 0]
        X, Y = np.meshgrid(g1, g2, indexing="ij"); v1, v2 = meta["vars"]
        b = setup(case)[0]; xb = M.vec_to_x(b, np.array(meta["base_design"])); bx, by = float(xb[v1]), float(xb[v2])
        fig = plt.figure(figsize=(7.2, 3.1))
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        norm = colors.Normalize(W.min(), W.max()); fc = cm.viridis(norm(W)); fc[~feas, 3] = 0.25
        ax.plot_surface(X, Y, W, facecolors=fc, rstride=1, cstride=1, linewidth=0.1, edgecolor=(0.3, 0.3, 0.3, 0.2), antialiased=True, shade=False)
        zoff = W.min() - 0.3 * (W.max() - W.min())
        ax.contour(X, Y, W, levels=14, zdir="z", offset=zoff, cmap="viridis", linewidths=0.5)
        if (~feas).any() and feas.any(): ax.contour(X, Y, feas.astype(float), levels=[0.5], zdir="z", offset=zoff, colors="k", linewidths=0.9)
        for m in meta["local_minima"]: ax.scatter([m["x1"]], [m["x2"]], [m["WLC"]], c="white", edgecolors="k", s=16, depthshade=False)
        ax.scatter([bx], [by], [meta["base_WLC"]], marker="*", c="#e41a1c", edgecolors="k", s=60, depthshade=False)
        ax.set_xlabel(VL.get(v1, v1), labelpad=-2); ax.set_ylabel(VL.get(v2, v2), labelpad=-2); ax.set_zlabel("WLC (kgCO$_2$e m$^{-2}$)", labelpad=0)
        ax.tick_params(pad=-2, labelsize=5.5); ax.set_zlim(zoff, W.max()); ax.view_init(elev=28, azim=-125); ax.set_title("(a) re-simulated WLC surface", loc="left")
        ax2 = fig.add_subplot(1, 2, 2)
        cf = ax2.contourf(X, Y, W, levels=20, cmap="viridis"); ax2.contour(X, Y, W, levels=20, colors="k", linewidths=0.2, alpha=0.4)
        if (~feas).any():
            ax2.contourf(X, Y, (~feas).astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"]); ax2.contourf(X, Y, (~feas).astype(float), levels=[0.5, 1.5], colors=["w"], alpha=0.45)
            if feas.any(): ax2.contour(X, Y, feas.astype(float), levels=[0.5], colors="k", linewidths=1.0)
        for m in meta["local_minima"]: ax2.scatter([m["x1"]], [m["x2"]], c="white", edgecolors="k", s=22, zorder=5)
        if feas.any():
            k = np.unravel_index(np.where(feas, W, np.inf).argmin(), W.shape); ax2.scatter([g1[k[0]]], [g2[k[1]]], marker="^", c="#ff7f0e", edgecolors="k", s=30, zorder=6)
            ax2.annotate(f"{W[k]:.1f}", (g1[k[0]], g2[k[1]]), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=5.5)
        ax2.scatter([bx], [by], marker="*", c="#e41a1c", edgecolors="k", s=70, zorder=7)
        ax2.annotate(f"{meta['base_WLC']:.1f}", (bx, by), xytext=(-4, -9), textcoords="offset points", ha="right", fontsize=5.5, color="#e41a1c")
        ax2.set_xlabel(VL.get(v1, v1)); ax2.set_ylabel(VL.get(v2, v2)); ax2.set_title("(b) contours, feasibility and minima", loc="left")
        cb = fig.colorbar(cf, ax=ax2, shrink=0.9, pad=0.02); cb.set_label("WLC (kgCO$_2$e m$^{-2}$)")
        h = [Line2D([], [], marker="*", ls="", mfc="#e41a1c", mec="k", ms=8, label="best verified design (B1)"),
             Line2D([], [], marker="^", ls="", mfc="#ff7f0e", mec="k", ms=5, label="feasible grid minimum of this slice"),
             Line2D([], [], marker="o", ls="", mfc="w", mec="k", ms=4, label="feasible local minimum (8-neighbour)"),
             Line2D([], [], color="k", lw=1, label="feasibility boundary (hatched = infeasible)")]
        fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=5.5, bbox_to_anchor=(0.5, -0.01))
        fig.suptitle(f"{LAB[case]}: two-variable slice through the {len(meta['base_design'])}-variable design space (other variables at the best B1 design)", fontsize=7)
        fig.subplots_adjust(left=0.02, right=0.95, bottom=0.17, top=0.88, wspace=0.18)
        save(fig, f"fig_landscape_{case}", dict(x1=g1.tolist(), x2=g2.tolist(), WLC=W.tolist(), feasible=feas.tolist(), best=[bx, by, meta["base_WLC"]], meta=meta))


# ------------------------------------------------------------------ switching heatmaps
def heatmaps(period_days=14):
    for case in CASES:
        fn = os.path.join(OUT, case.lower(), "optimisation_v3", "control_records.npz"); meta = J(case, "optimisation_v3", "control_records.json")
        if not os.path.exists(fn): continue
        z = np.load(fn); algs = [a for a in ["NSGA-II", "GA", "DE", "PSO", "SA", "Gurobi"] if f"{a}__heat" in z.files]
        facs = sorted({k.split("__")[2] for k in z.files if "__tint__" in k})
        cool = sum(z[f"{a}__cool"] for a in algs[:1]); daily_c = cool[:8760].reshape(365, 24).sum(1)
        start = int(np.argmax(np.convolve(daily_c, np.ones(period_days), "valid")))   # representative period: peak cooling fortnight
        days = np.arange(start, start + period_days)
        def counts(a, lo=0, hi=365):
            rows, labels = [], []
            for f in facs:
                t = z[f"{a}__tint__{f}"]; l = z[f"{a}__louv__{f}"]
                ct = np.r_[0, np.abs(np.diff(t.astype(int))) > 0].reshape(365, 24).sum(1); cl = np.r_[0, np.abs(np.diff(l.astype(int))) > 0].reshape(365, 24).sum(1)
                rows += [ct[lo:hi], cl[lo:hi]]; labels += [f"EC-{f}", f"LV-{f}"]
            return np.array(rows), labels
        allc = [counts(a, days[0], days[-1] + 1)[0] for a in algs]; vmax = max(1, max(c.max() for c in allc))
        ncol = 3 if len(algs) > 4 else 2; nrow = int(np.ceil(len(algs) / ncol))
        fig = plt.figure(figsize=(7.2, 2.15 * nrow + 0.4)); gs0 = fig.add_gridspec(nrow, ncol, hspace=0.42, wspace=0.30, left=0.06, right=0.885, top=0.86, bottom=0.07)
        data = {}
        for k, a in enumerate(algs):
            r, c = divmod(k, ncol); C, labels = counts(a, days[0], days[-1] + 1); sg = gs0[r, c].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08); ax = fig.add_subplot(sg[0])
            im = ax.imshow(C, aspect="auto", cmap="YlOrRd", vmin=0, vmax=vmax, interpolation="nearest")
            for i in range(C.shape[0]):
                for j in range(C.shape[1]):
                    ax.text(j, i, int(C[i, j]), ha="center", va="center", fontsize=4.2, color="k" if C[i, j] < 0.6 * vmax else "w")
            ax.set_yticks(range(len(labels))); ax.set_yticks(np.arange(-.5, len(labels)), minor=True); ax.set_yticklabels(labels, fontsize=5)
            ax.set_xticks(range(0, period_days, 2)); ax.set_xticklabels([]); ax.tick_params(length=1.5)
            Cy, _ = counts(a); tot = int(Cy.sum()); ph = meta["designs"][a]["phys"]
            ax.set_title(f"{a}: {tot} switches/yr; WLC {ph['WLC']:.0f}" + ("" if meta["designs"][a]["feasible"] else " (infeas.)"), fontsize=6, loc="left")
            ax2 = fig.add_subplot(sg[1]); h = z[f"{a}__heat"][:8760].reshape(365, 24).sum(1)[days]; cc = z[f"{a}__cool"][:8760].reshape(365, 24).sum(1)[days]
            ax2.bar(np.arange(period_days) - 0.2, h, 0.4, color="#c0504d", label="heating"); ax2.bar(np.arange(period_days) + 0.2, cc, 0.4, color="#4f81bd", label="cooling")
            ax2.set_xlim(-0.5, period_days - 0.5); ax2.set_xticks(range(0, period_days, 2)); ax2.set_xticklabels([str(d + 1) for d in days[::2]], fontsize=5)
            ax2.tick_params(length=1.5); ax2.set_ylabel("kWh d$^{-1}$", fontsize=5)
            if k == 0: fig.legend(*ax2.get_legend_handles_labels(), fontsize=5.5, frameon=False, ncol=1, loc="upper right", bbox_to_anchor=(0.995, 0.995), title="daily demand (bars)", title_fontsize=5.5)
            if r == nrow - 1: ax2.set_xlabel("day of the typical year", fontsize=5.5)
            data[a] = dict(counts=C.tolist(), labels=labels, heat=h.tolist(), cool=cc.tolist(), annual_total=tot)
        cax = fig.add_axes([0.935, 0.3, 0.012, 0.4]); fig.colorbar(im, cax=cax).set_label("state changes per day", fontsize=6)
        fig.suptitle(f"{LAB[case]}: daily EC/louvre state changes per actuator, B4 incumbents (α = 0) by algorithm\ndays {days[0]+1}–{days[-1]+1} "
                     f"(peak-cooling fortnight, typical year); EC and louvres required, LCC ≤ adaptive retrofit", fontsize=6.5, y=0.985)
        save(fig, f"fig_switching_heatmap_{case}", data)
        # annual version: weekly totals, annotated
        fig, axs = plt.subplots(len(algs), 1, figsize=(7.2, 0.95 * len(algs) + 0.5), sharex=True)
        wk_all = []
        for a in algs:
            C, labels = counts(a); W = C[:, :364].reshape(C.shape[0], 52, 7).sum(2); wk_all.append(W)
        vm = max(w.max() for w in wk_all)
        for ax, a, W in zip(np.atleast_1d(axs), algs, wk_all):
            im = ax.imshow(W, aspect="auto", cmap="YlOrRd", vmin=0, vmax=vm, interpolation="nearest")
            for i in range(W.shape[0]):
                for j in range(W.shape[1]):
                    if W[i, j] > 0: ax.text(j, i, int(W[i, j]), ha="center", va="center", fontsize=3, color="k" if W[i, j] < 0.6 * vm else "w")
            ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=4.5); ax.set_title(f"{a}: annual switches {int(W.sum())}", fontsize=6, loc="left")
        np.atleast_1d(axs)[-1].set_xlabel("week of the typical year")
        fig.colorbar(im, ax=axs, shrink=0.5).set_label("state changes per week", fontsize=6)
        save(fig, f"figS_switching_annual_{case}", {a: W.tolist() for a, W in zip(algs, wk_all)})


# ------------------------------------------------------------------ B1: convergence and final distributions
def b1():
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4)); rows = []
    for c, case in enumerate(CASES):
        d = J(case, "optimisation_v3", "b1_results.json")
        if d is None: continue
        U = d["UA"]; ax = axs[0, c]
        for a in ALGS:
            H = [h for h in U["hist"][a] if h]
            if not H: continue
            ev = np.array([p[0] for p in H[0]]) if a != "SA" else np.array([p[0] for p in H[0]])
            n = min(len(h) for h in H); Y = np.array([[p[1] for p in h[:n]] for h in H]); ev = np.array([p[0] for p in H[0][:n]])
            if a == "SA": ev = ev * 1  # one evaluation per step and chain
            med = np.median(Y, 0); q1, q3 = np.percentile(Y, [25, 75], 0)
            ax.plot(ev, med, color=ACOL[a], label=a); ax.fill_between(ev, q1, q3, color=ACOL[a], alpha=0.15, lw=0)
        if U["hist"].get("DIRECT"):
            h = U["hist"]["DIRECT"][0]; ax.plot([p[0] for p in h], np.minimum.accumulate([p[1] for p in h]), color="k", ls="--", label="DIRECT", drawstyle="steps-post")
        ax.set_xscale("log"); ax.set_xlim(30, 1.2e4); ax.set_xlabel("surrogate evaluations"); ax.set_title(f"({'abc'[c]}) {LAB[case]}", loc="left")
        ref = d["ref"]["WLC"]; lo = min(np.percentile([q["surr_pen"] for q in U["runs"]["NSGA-II"]], 0), ref) * 0.98
        ax.set_ylim(lo, ref * 1.15)
        if c == 0: ax.set_ylabel("best penalised WLC (surrogate)"); ax.legend(frameon=False, ncol=2)
        ax = axs[1, c]; vals = []; labs = []
        for a in ALGS:
            v = [q["final_WLC"] if q.get("final_WLC") is not None else np.nan for q in U["runs"][a]]; vals.append([x for x in v if x == x]); labs.append(a)
            for q in U["runs"][a]: rows.append(dict(case=case, alg=a, seed=q["seed"], WLC_phys=q["phys"]["WLC"], feasible=q["feasible"], final_WLC=q.get("final_WLC")))
        P = d.get("plain", {}).get("runs", {}).get("NSGA-II")
        if P:
            vals.append([q["final_WLC"] for q in P if q.get("final_WLC") is not None]); labs.append("NSGA-II plain")
            for q in P: rows.append(dict(case=case, alg="NSGA-II plain", seed=q.get("seed"), WLC_phys=q["phys"]["WLC"], feasible=q["feasible"], final_WLC=q.get("final_WLC")))
        bp = ax.boxplot(vals, widths=0.55, patch_artist=True, showfliers=True, flierprops=dict(markersize=2))
        for p, a in zip(bp["boxes"], labs):
            p.set_facecolor(ACOL.get(a, "white")); p.set_alpha(0.55)
            if a == "NSGA-II plain": p.set_hatch("////"); p.set_edgecolor(ACOL["NSGA-II"])
        for med in bp["medians"]: med.set_color("k")
        x = len(labs) + 1
        for key, mk, col in (("DIRECT", "D", "k"), ("Gurobi_UA", "*", "#ff7f0e")):
            q = U["runs"].get(key, [{}])[0]
            if q.get("phys"):
                ok = q.get("final_WLC") is not None; y = q["final_WLC"] if ok else q["phys"]["WLC"]
                ax.scatter([x], [y], marker=mk, c=col if ok else "none", s=25, zorder=5, edgecolors=("k" if col != "k" else None) if ok else "#c0392b", linewidths=0.8)
                if not ok: ax.annotate("infeasible", (x, y), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=4.5, color="#c0392b")
                labs.append(key.replace("_UA", "")); rows.append(dict(case=case, alg=key, seed=None, WLC_phys=q["phys"]["WLC"], feasible=q["feasible"], final_WLC=q.get("final_WLC"))); x += 1
        ax.axhline(d["ref"]["WLC"], color="0.4", lw=0.6, ls=":"); ax.text(0.6, d["ref"]["WLC"], " as drawn", fontsize=5, va="bottom", color="0.3")
        ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(labs, rotation=45, ha="right")
        if c == 0: ax.set_ylabel("WLC after re-simulation\nand repair (kgCO$_2$e m$^{-2}$)")
        S_ = U["summary"]; ax.set_title(f"NSGA-II feasible after re-simulation: {S_['NSGA-II']['feasible_after_resim']}/30", loc="left", fontsize=6)
    fig.tight_layout(); save(fig, "fig_b1_convergence_distribution", pd.DataFrame(rows))


def b2_b4():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3)); rows = []
    for c, case in enumerate(CASES):
        d = J(case, "optimisation_v3", "b2_results.json")
        if d is None: continue
        ax = axs[c]; vals = [d["per_seed"][a]["HV"] for a in ALGS]
        bp = ax.boxplot(vals, widths=0.55, patch_artist=True, flierprops=dict(markersize=2))
        for p, a in zip(bp["boxes"], ALGS): p.set_facecolor(ACOL[a]); p.set_alpha(0.55)
        for m in bp["medians"]: m.set_color("k")
        ax.set_xticks(range(1, 7)); ax.set_xticklabels(ALGS, rotation=45, ha="right"); ax.set_title(f"({'abc'[c]}) {LAB[case]}", loc="left")
        if c == 0: ax.set_ylabel("normalised hypervolume of re-simulated\nfeasible four-objective front (–)")
        for a in ALGS:
            for s, v in enumerate(d["per_seed"][a]["HV"]): rows.append(dict(case=case, alg=a, seed=s, HV=v, IGD=d["per_seed"][a]["IGD"][s]))
    fig.tight_layout(); save(fig, "fig_b2_hypervolume", pd.DataFrame(rows))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3)); rows = []
    for c, case in enumerate(CASES):
        d = J(case, "optimisation_v3", "b4_results.json")
        if d is None: continue
        ax = axs[c]; al = d["alphas"]
        for order, col in (("physics", "#1f4e79"), ("surrogate", "#c0504d")):
            L = [np.mean([r[order][str(a)]["L1"] for r in d["runs"] if str(a) in r[order]]) for a in al]
            P = [np.mean([(r[order][str(a)]["WLC"] / r[order]["0"]["WLC"] - 1) * 100 for r in d["runs"] if str(a) in r[order] and "0" in r[order]]) for a in al]
            ax.plot(np.array(al) * 100, L, "-o", color=col, ms=3, label=f"L1, {order} order")
            for a, l_, p_ in zip(al, L, P): rows.append(dict(case=case, order=order, alpha=a, L1_mean=l_, WLC_penalty_pct=p_))
            ax2 = ax.twinx() if order == "physics" else ax2
            ax2.plot(np.array(al) * 100, P, "--s", color=col, ms=2.5, alpha=0.7, label=f"WLC penalty, {order} order")
        ax.set_xlabel("tolerance α (%)"); ax.set_title(f"({'abc'[c]}) {LAB[case]}", loc="left")
        if c == 0: ax.set_ylabel("mean control signal variation L$_1$ (–)")
        ax2.set_ylabel("WLC penalty vs α = 0 (%)" if c == 2 else "")
        if c == 0:
            h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, "fig_b4_tolerance", pd.DataFrame(rows))


def pareto():
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8)); rows = []
    for c, case in enumerate(CASES):
        d = J(case, "optimisation_v3", "moo_results.json"); fd = J(case, "optimisation_v3", "final_designs.json")
        if d is None: continue
        ax = axs[c]; oh = np.concatenate([[q["overheat_h"] for q in d[t]["front"]] for t in ("O1", "O2")]); ohmax = max(oh.max(), 1)
        for tag, mk in (("O1", "o"), ("O2", "s")):
            F = pd.DataFrame(d[tag]["front"]); f = F[F.feasible]
            sc = ax.scatter(f.WLC, f.LCC, c=f.UDI, cmap="cividis", s=4 + 30 * f.overheat_h / ohmax, marker=mk, vmin=0, vmax=1, edgecolors="none", alpha=0.9)
            ax.scatter(F[~F.feasible].WLC, F[~F.feasible].LCC, s=6, marker="x", c="0.55", lw=0.5)
            for _, q in F.iterrows(): rows.append(dict(case=case, front=tag, **q.to_dict()))
        for key, mk, col, lab in (("D0", "D", "k", "D0"), ("D0_ECL", "v", "0.35", "D0$_{EC+L}$"), ("O1", "*", "#ff7f0e", "O1"), ("O2", "*", "#ff7f0e", "O2"), ("B1_best", "P", "#e41a1c", "B1 best")):
            if fd and key in fd:
                r = fd[key]["r"]; ax.scatter([r["WLC"]], [r["LCC"]], marker=mk, s=60 if mk == "*" else 26, c=col, edgecolors="k", lw=0.5, zorder=6)
                ax.annotate(lab, (r["WLC"], r["LCC"]), fontsize=5.5, xytext=(-5, 3) if key == "D0_ECL" else (4, 3), ha="right" if key == "D0_ECL" else "left", textcoords="offset points", zorder=7)
        ax.set_xlabel("WLC (kgCO$_2$e m$^{-2}$)"); ax.set_title(f"({'abc'[c]}) {LAB[case]}", loc="left"); ax.margins(x=0.12, y=0.1)
        if c == 0: ax.set_ylabel("LCC (USD m$^{-2}$)")
    h = [Line2D([], [], marker="o", ls="", mfc="0.5", mec="none", label="front of O1 problem (feasible)"), Line2D([], [], marker="s", ls="", mfc="0.5", mec="none", label="front of O2 problem (EC + louvres)"),
         Line2D([], [], marker="x", ls="", mec="0.55", label="infeasible after re-simulation"), Line2D([], [], marker="o", ls="", mfc="w", mec="0.3", ms=2, label="marker area ∝ overheating hours")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=5.5)
    fig.subplots_adjust(left=0.07, right=0.88, bottom=0.25, top=0.9, wspace=0.28)
    cax = fig.add_axes([0.9, 0.25, 0.012, 0.65]); fig.colorbar(sc, cax=cax).set_label("UDI (–)"); save(fig, "fig_pareto_v3", pd.DataFrame(rows))


# ------------------------------------------------------------------ calibration and residuals
def calibration():
    R = J("Regensburg", "calibration", "bayes_results.json"); X = J("Xian", "calibration", "bayes_results.json")
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.0)); m = np.arange(1, 13); rows = []
    for c, (key, yr) in enumerate((("calibration_2017", "2017 (calibration)"), ("validation_2018", "2018 (validation)"))):
        ax = axs[0, c]
        for out, col in (("heat", "#c0504d"), ("cool", "#4f81bd")):
            q = R[key][out]; ax.fill_between(m, q["pi95_lo"], q["pi95_hi"], color=col, alpha=0.2, lw=0)
            ax.plot(m, q["sim_mean"], color=col, label=f"{out} posterior mean"); ax.plot(m, q["meas"], "o", color=col, ms=3, mfc="w", label=f"{out} metered (H2)")
            g = q["gof"]; ax.text(0.02 + 0.5 * (out == "cool"), 0.97, f"{out}: NMBE {g['NMBE']:.1f}%\nCV(RMSE) {g['CVRMSE']:.1f}%\nPI95 coverage {q['coverage95']:.2f}", transform=ax.transAxes, fontsize=4.8, color=col, va="top")
            for i in range(12): rows.append(dict(case="Regensburg", year=yr, out=out, month=i + 1, meas=q["meas"][i], sim=q["sim_mean"][i], lo=q["pi95_lo"][i], hi=q["pi95_hi"][i]))
            axs[1, c].bar(m + (-0.2 if out == "heat" else 0.2), np.array(q["meas"]) - np.array(q["sim_mean"]), 0.4, color=col, label=out)
        ax.set_title(f"({'ab'[c]}) Regensburg {yr}", loc="left"); ax.set_xticks(m); ax.set_ylim(top=ax.get_ylim()[1] * 1.3)
        if c == 0: ax.set_ylabel("energy (kWh month$^{-1}$)"); ax.legend(frameon=False, fontsize=4.8, loc="center right")
        axs[1, c].axhline(0, color="k", lw=0.5); axs[1, c].set_xticks(m); axs[1, c].set_xlabel("month")
        if c == 0: axs[1, c].set_ylabel("residual metered − simulated (kWh)")
    ax = axs[0, 2]; meas = np.array(X["measured"]); cal = X["calibrated"]; lo = X["loo_cv"]
    ax.fill_between(m, cal["pi95_lo"], cal["pi95_hi"], color="#2e8b57", alpha=0.2, lw=0); ax.plot(m, cal["sim_mean"], color="#2e8b57", label="posterior mean")
    ax.errorbar(m + 0.15, lo["sim_mean"], yerr=[np.array(lo["sim_mean"]) - np.array(lo["pi95_lo"]), np.array(lo["pi95_hi"]) - np.array(lo["sim_mean"])], fmt="s", ms=2, color="#8b3a62", lw=0.6, label="LOMO prediction")
    ax.plot(m, meas, "o", color="k", ms=3, mfc="w", label="utility bills 2022")
    g = cal["gof"]; gl = lo["gof"]; ax.text(0.02, 0.97, f"fit: NMBE {g['NMBE']:.2f}%, CV(RMSE) {g['CVRMSE']:.1f}%, R² {g['R2']:.2f}\nLOMO: NMBE {gl['NMBE']:.2f}%, CV(RMSE) {gl['CVRMSE']:.1f}%, R² {gl['R2']:.2f}", transform=ax.transAxes, fontsize=4.8, va="top")
    ax.set_title("(c) Xi'an 2022 (electricity)", loc="left"); ax.set_xticks(m); ax.set_ylim(top=ax.get_ylim()[1] * 1.25); ax.set_ylim(top=ax.get_ylim()[1] * 1.08); ax.legend(frameon=False, fontsize=4.5, loc="upper left", bbox_to_anchor=(0.0, 0.87), ncol=3, handletextpad=0.3, columnspacing=0.8)
    axs[1, 2].bar(m - 0.2, meas - np.array(cal["sim_mean"]), 0.4, color="#2e8b57", label="calibrated"); axs[1, 2].bar(m + 0.2, meas - np.array(lo["sim_mean"]), 0.4, color="#8b3a62", label="LOMO")
    axs[1, 2].axhline(0, color="k", lw=0.5); axs[1, 2].set_xticks(m); axs[1, 2].set_xlabel("month"); axs[1, 2].legend(frameon=False, fontsize=4.8)
    for i in range(12): rows.append(dict(case="Xian", year="2022", out="electricity", month=i + 1, meas=meas[i], sim=cal["sim_mean"][i], lo=cal["pi95_lo"][i], hi=cal["pi95_hi"][i], loo=lo["sim_mean"][i]))
    fig.tight_layout(); save(fig, "fig_calibration_v2", pd.DataFrame(rows))


# ------------------------------------------------------------------ uncertainty and Sobol
SNM = {"inf_mult": "infiltration", "gain_mult": "internal gains", "cop": "COP", "weather": "weather year", "grid": "grid pathway", "structure": "wind load",
       "F_ec_igu": "EC-glazing factor", "F_al_primary": "aluminium factor", "F_pv_std": "PV factor", "F_a4_frac": "transport share", "emb_mult": "embodied multiplier",
       "corr_err": "surrogate error", "irradiance": "irradiance", "geometry": "geometry", "model_form": "model form", "service_life": "service lives", "pv_yield": "PV yield (measured error)",
       "vent_ach": "ventilation rate", "hr_eff": "heat recovery", "setback": "set-back", "dT_cool": "cooling set-point", "equip_w_m2": "equipment gains",
       "inf_ach": "infiltration", "cop_heat": "heating COP", "cop_cool": "cooling COP", "base_w_m2": "base load", "dhw_l_per_m2_day": "hot water"}


def uncertainty():
    """Fig. 9: Monte Carlo WLC by grid pathway (top) and total/first-order Sobol indices of the O1 reduction (bottom)."""
    DL = {"D0": "D0", "D0_ECL": "D0$_{EC+L}$", "O1": "O1", "B1_best": "B1", "O2": "O2", "B4_a0.05": "B4"}
    SC = [("static", "#c0504d"), ("moderate", "#b8860b"), ("deep", "#2e8b57")]
    plt.rcParams.update({"font.size": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
    fig, axs = plt.subplots(2, 3, figsize=(7.48, 4.3), gridspec_kw=dict(height_ratios=[1.15, 1])); rows = []
    for c, case in enumerate(CASES):
        d = J(case, "uncertainty_v3", "mc_results.json"); fn = os.path.join(OUT, case.lower(), "uncertainty_v3", "mc_samples.npz")
        if d is None or not os.path.exists(fn): axs[0, c].axis("off"); axs[1, c].axis("off"); continue
        z = np.load(fn); keys = [k for k in DL if f"{k}__WLC" in z.files]; ax = axs[0, c]
        sc = np.asarray(z["scen"]); labs = sorted(set(sc.tolist())) if sc.dtype.kind in "US" else None
        for j, (sn, col) in enumerate(SC):
            m = (sc == sn) if labs is not None else (sc == j)
            pos = np.arange(len(keys)) + (j - 1) * 0.26
            bp = ax.boxplot([z[f"{k}__WLC"][m] for k in keys], positions=pos, widths=0.22, patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=0.7), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
            for pb in bp["boxes"]: pb.set_facecolor(col); pb.set_alpha(0.75); pb.set_linewidth(0.5)
            if c == 0: ax.plot([], [], "s", color=col, alpha=0.75, label=f"{sn} grid pathway")
            for k in keys: rows.append(dict(panel="mc", case=case, design=k, scen=sn, median=float(np.median(z[f"{k}__WLC"][m]))))
        DS = {"D0": "D0", "D0_ECL": "D0$^+$", "O1": "O1", "B1_best": "B1", "O2": "O2", "B4_a0.05": "B4"}
        ax.set_xticks(range(len(keys))); ax.set_xticklabels([DS[k] + "\n" + (("1.0" if d['vs_D0'][k]['prob_lower_WLC'] > 0.995 else f"{d['vs_D0'][k]['prob_lower_WLC']:.2f}"[1:]) if k in d["vs_D0"] else "–") for k in keys], fontsize=5.8)
        ax.text(-0.02, -0.115, "P(<D0)", transform=ax.transAxes, ha="right", va="center", fontsize=5.8, style="italic")
        ax.set_title(f"({'abc'[c]}) {LAB[case]}", loc="left", fontsize=7.5)
        if c == 0: ax.set_ylabel("WLC (kgCO$_2$e m$^{-2}$, 60 a)")
        ax.grid(axis="y", lw=0.3, alpha=0.5)
        sb = J(case, "uncertainty_v3", "sobol_results.json"); ax = axs[1, c]
        if sb is None: ax.axis("off"); continue
        names = sb["names"]; S1 = np.array(sb["reduction_pct"]["S1"]); ST = np.array(sb["reduction_pct"]["ST"]); STc = np.array(sb["reduction_pct"]["ST_conf"])
        o = np.argsort(ST)[-6:]; y = np.arange(len(o))
        ax.barh(y - 0.2, ST[o], 0.4, xerr=STc[o], color="#1f4e79", label="total S$_T$", error_kw=dict(lw=0.5, capsize=1))
        ax.barh(y + 0.2, np.clip(S1[o], 0, None), 0.4, color="#9dc3e6", label="first order S$_1$")
        ax.set_yticks(y); ax.set_yticklabels([SNM.get(names[i], names[i]) for i in o], fontsize=6.5)
        ax.set_title(f"({'def'[c]}) Sobol indices, O1 reduction", loc="left", fontsize=7.5); ax.set_xlabel("Sobol index"); ax.set_xlim(0, 1)
        for i, n in enumerate(names): rows.append(dict(panel="sobol", case=case, factor=n, S1=S1[i], ST=ST[i], ST_conf=STc[i]))
    h1, l1 = axs[0, 0].get_legend_handles_labels(); h2, l2 = axs[1, 0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=5, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=0.6, w_pad=0.6); save(fig, "fig_mc_sobol_v3", pd.DataFrame(rows))


def wlc_modules():
    rows = []
    for case in CASES:
        d = J(case, "optimisation_v3", "final_designs.json")
        if d is None: continue
        for k, v in d.items():
            r = v["r"]; inc = r["upfront"] + r["B4"] + r["B6"] + r["C"]
            rows.append(dict(case=case, design=k, existing=r["WLC"] - inc, A1_A5=r["upfront"], B4=r["B4"], B6=r["B6"], C=r["C"], WLC=r["WLC"], D=r.get("D_increment", 0), scope=v.get("scope")))
    if not rows: return
    df = pd.DataFrame(rows); fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for c, case in enumerate(CASES):
        s = df[df.case == case]; ax = axs[c]; x = np.arange(len(s)); bot = np.zeros(len(s))
        for col, lab, cl in (("existing", "retained existing fabric (A1–A5, B4, C; Harare only)", "#d9d9d9"), ("A1_A5", "A1–A5 upfront (added components)", "#7f6000"), ("B4", "B4 replacement", "#bf9000"), ("B6", "B6 operational", "#4f81bd"), ("C", "C3–C4 end of life", "#7f7f7f")):
            ax.bar(x, s[col].values, 0.6, bottom=bot, color=cl, label=lab); bot += s[col].values
        ax.scatter(x, s.D.values * -1 if False else s.D.values, marker="_", s=60, c="#2e8b57", label="module D (reported separately)")
        DL = {"D0": "D0", "D0_ECL": "D0$_{EC+L}$", "O1": "O1", "O2": "O2", "B1_best": "B1", "B4_a0": "B4 α=0", "B4_a0.05": "B4 α=5%"}
        ax.set_xticks(x); ax.set_xticklabels([DL.get(d, d) for d in s.design], rotation=30, ha="right"); ax.set_title(f"({'abc'[c]}) {LAB[case]}" + (" (whole building)" if case == "Harare" else " (retrofit scope)"), loc="left", fontsize=6.5)
        ax.axhline(0, color="k", lw=0.4); ax.grid(axis="y", lw=0.3, alpha=0.5)
        if c == 0: ax.set_ylabel("kgCO$_2$e m$^{-2}$ over 60 a")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(); save(fig, "fig_wlc_modules_v3", df)


def surrogates():
    rows = []
    for case in CASES:
        d = J(case, "optimisation_v3", "surrogate_results.json")
        if d is None: continue
        for o, v in d["holdout"].items():
            for k, q in v.items(): rows.append(dict(case=case, output=o, learner=k, R2=q["R2"], CVRMSE=q["CVRMSE"], selected=d["selected"][o] == k,
                                                     PI90_cov=d["coverage90"].get(o, {}).get(k, {}).get("coverage")))
    if not rows: return
    df = pd.DataFrame(rows); outs = ["WLC", "LCC", "UDI", "overheat_h", "fglare", "L1", "upfront"]; lrn = ["GBT", "RF", "GP", "MLP", "RS"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for c, case in enumerate(CASES):
        s = df[df.case == case]; M_ = np.full((len(outs), len(lrn)), np.nan); ax = axs[c]
        for i, o in enumerate(outs):
            for j, l in enumerate(lrn):
                q = s[(s.output == o) & (s.learner == l)]
                if len(q): M_[i, j] = q.R2.values[0]
        im = ax.imshow(np.clip(M_, 0, 1), cmap="Greens", vmin=0, vmax=1, aspect="auto")
        for i in range(len(outs)):
            for j in range(len(lrn)):
                if M_[i, j] == M_[i, j]:
                    sel = bool(s[(s.output == outs[i]) & (s.learner == lrn[j])].selected.values[0])
                    ax.text(j, i, f"{M_[i, j]:.2f}", ha="center", va="center", fontsize=5, fontweight="bold" if sel else "normal", color="k" if M_[i, j] < 0.8 else "w")
        ax.set_xticks(range(len(lrn))); ax.set_xticklabels(lrn); ax.set_yticks(range(len(outs))); ax.set_yticklabels(["WLC", "LCC", "UDI", "overheating", "glare fraction", "L$_1$", "upfront carbon"] if c == 0 else [])
        ax.set_title(f"({'abc'[c]}) {LAB[case]}", loc="left", fontsize=6.5)
    fig.colorbar(im, ax=axs, shrink=0.8).set_label("R² (bold = selected)"); save(fig, "fig_surrogates_v2", df)


def radiance():
    DES = ["D0", "D0_ECL", "O1", "O2", "B1_best", "B4_a0", "B4_a0.05"]
    DL = {"D0": "D0", "D0_ECL": "D0$_{EC+L}$", "O1": "O1", "O2": "O2", "B1_best": "B1", "B4_a0": "B4 α=0", "B4_a0.05": "B4 α=5%"}
    rows = []
    for case in CASES:
        rr = J(case, "radiance", "radiance_results.json") or {}; ase = J(case, "radiance", "ase_v2.json") or {}
        eb = J(case, "radiance", "ec_bound.json") or {}; g = J(case, "radiance", "glare_calibration.json") or {}
        for d in DES:
            if d not in rr: continue
            m = rr[d]["mean_over_zones"]
            rows.append(dict(case=case, design=d, UDI=m["UDI"], UDI_splitflux=m["splitflux_UDI"], sDA=m["sDA300_50"],
                             sDA_bound=(eb.get(d) or {}).get("corrected", {}).get("sDA300_50", np.nan),
                             ASE=(ase.get(d) or {}).get("mean_over_zones", {}).get("ASE1000_250", np.nan),
                             fglare=m["fglare_DGPs040"], fglare_proxy=m["proxy_fglare"],
                             fglare_old_rule=g.get("f_proxy_old") if d == "D0" else np.nan))
    if not rows: return
    df = pd.DataFrame(rows)
    fig, axs = plt.subplots(3, 4, figsize=(7.2, 5.6), sharey="col")
    x = np.arange(len(DES)); w = 0.38
    for i, case in enumerate(CASES):
        q = df[df.case == case].set_index("design").reindex(DES)
        ax = axs[i, 0]; ax.bar(x - w / 2, q.UDI, w, color="#1f4e79", label="Radiance"); ax.bar(x + w / 2, q.UDI_splitflux, w, color="#9dc3e6", label="split-flux (optimisation)")
        ax.set_ylim(0, 1); ax.set_ylabel(f"{LAB[case]}\n\nUDI$_{{100-2000}}$ (–)" if True else "")
        ax = axs[i, 1]; ax.bar(x, q.sDA, 0.6, color="#2e8b57", label="VT scaling")
        lo = q.sDA_bound.values.astype(float); ax.vlines(x, lo, q.sDA.values, color="k", lw=0.8); ax.plot(x, lo, "k_", ms=5, label="tint bound")
        ax.set_ylim(0, 1.05); ax.set_ylabel("sDA$_{300/50\\%}$ (–)")
        ax = axs[i, 2]; ax.bar(x, q.ASE, 0.6, color="#b8860b"); ax.set_ylim(0, 1); ax.set_ylabel("ASE$_{1000/250}$ (–)")
        ax = axs[i, 3]; ax.bar(x - w / 2, q.fglare, w, color="#c0504d", label="Radiance DGPs"); ax.bar(x + w / 2, q.fglare_proxy, w, color="#f4b183", label="recalibrated proxy")
        ax.plot(x, q.fglare_old_rule, "kx", ms=4, label="original rule (D0)"); ax.set_ylabel("hours DGPs > 0.40 (–)")
        for ax in axs[i]:
            ax.set_xticks(x); ax.set_xticklabels([DL[d] for d in DES] if i == 2 else [], rotation=60, ha="right", fontsize=5.5)
            ax.grid(axis="y", lw=0.3, alpha=0.5)
    for j, t in enumerate(["(a) useful daylight", "(b) spatial daylight autonomy", "(c) annual sunlight exposure", "(d) glare"]): axs[0, j].set_title(t, loc="left")
    h = []; l = []
    for ax in (axs[0, 0], axs[0, 1], axs[0, 3]):
        hh, ll = ax.get_legend_handles_labels(); h += hh; l += ll
    fig.legend(h, l, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.035))
    fig.tight_layout(rect=(0, 0.02, 1, 1)); save(fig, "fig_radiance_glare_v2", df)


def renders():
    from PIL import Image
    ims = []
    for case in CASES:
        for d in ("D0", "B1_best"):
            p = os.path.join(OUT, case.lower(), "bim_v3", f"{case}_{d}_render.png")
            if os.path.exists(p): ims.append((case, d, p))
    if not ims: return
    cols = 2; rows_ = int(np.ceil(len(ims) / cols)); fig, axs = plt.subplots(rows_, cols, figsize=(7.2, 2.45 * rows_))
    for ax in np.atleast_1d(axs).ravel(): ax.axis("off")
    for ax, (case, d, p) in zip(np.atleast_1d(axs).ravel(), ims):
        ax.imshow(Image.open(p)); ax.set_title(f"{LAB[case]}, {'as drawn or found (D0)' if d == 'D0' else 'best B1 design'}", fontsize=6.5, loc="left")
    fig.tight_layout(); save(fig, "fig_bim_renders_v3", [dict(case=c, design=d, file=os.path.relpath(p, OUT)) for c, d, p in ims])


# ------------------------------------------------------------------ classifier and screen tests (independent 5,000 physics designs)
def classifier():
    from sklearn.metrics import roc_curve, precision_recall_curve
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
    fig, axs = plt.subplots(3, 5, figsize=(7.48, 7.0), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.35, 1.15]))
    data = {}
    for i, case in enumerate(CASES):
        fn = os.path.join(OUT, case.lower(), "optimisation_v3", "clf_test_scores.npz"); t = J(case, "optimisation_v3", "clf_independent_test.json")
        if not os.path.exists(fn): continue
        z = np.load(fn); y = z["y"]; d = {}
        for key, lab, col, ls in (("p_original", "original", "#7f7f7f", "--"), ("p_used", "revised", "#1f4e79", "-")):
            p = z[key]
            if p.size == 0: continue
            fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
            tk = "original" if key == "p_original" else "used_classifier"
            axs[i, 0].plot(fpr, tpr, ls=ls, color=col, label=f"{ {"original": "orig.", "revised": "rev."}[lab]} {t[tk]['AUC']:.3f}")
            axs[i, 1].plot(rc, pr, ls=ls, color=col, label=f"{ {"original": "orig.", "revised": "rev."}[lab]} {t[tk]['PR_AUC']:.3f}")
            d[lab] = dict(fpr=fpr[::max(1, len(fpr) // 300)].tolist(), tpr=tpr[::max(1, len(tpr) // 300)].tolist())
        axs[i, 0].plot([0, 1], [0, 1], color="0.8", lw=0.6); axs[i, 1].axhline(y.mean(), color="0.8", lw=0.6)
        axs[i, 0].set_ylabel(f"{LAB[case]}\ntrue-positive rate"); axs[i, 1].set_ylabel("precision")
        axs[i, 0].legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=6, loc="lower right", handlelength=1.4, title="AUC", title_fontsize=6); axs[i, 1].legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=6, loc="lower left", handlelength=1.4, title="AP", title_fontsize=6)
        sw = pd.DataFrame(t["used_classifier"]["sweep"])
        for m, c in (("precision", "#c0504d"), ("recall", "#2e8b57"), ("F1", "#1f4e79")): axs[i, 2].plot(sw["thr"], sw[m], color=c, label=m)
        axs[i, 2].axvline(t["used_classifier"]["threshold"], color="k", lw=0.6, ls=":"); axs[i, 2].set_ylim(0, 1.02); axs[i, 2].set_ylabel("score"); axs[i, 2].set_xticks([0, 0.5, 1]); axs[i, 2].set_xlim(0, 1)
        if i == 0: axs[i, 2].legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=6, loc="lower right")
        ax = axs[i, 3]; ax.axis("off")
        for j, (tk, lab) in enumerate((("original", "original"), ("used_classifier", "revised"))):
            cm_ = t[tk]["confusion"]; M_ = np.array([[cm_["TN"], cm_["FP"]], [cm_["FN"], cm_["TP"]]])
            x0 = 0.02 + 0.5 * j
            ax.text(x0 + 0.22, 0.88, lab, ha="center", fontsize=7, transform=ax.transAxes)
            for r_ in range(2):
                for c_ in range(2):
                    good = r_ == c_
                    ax.add_patch(plt.Rectangle((x0 + 0.22 * c_, 0.5 - 0.3 * r_), 0.21, 0.29, transform=ax.transAxes, color="#dfe9f3" if good else "#f6dcdc"))
                    ax.text(x0 + 0.22 * c_ + 0.105, 0.645 - 0.3 * r_, f"{M_[r_, c_]:,}", ha="center", va="center", fontsize=6.5, transform=ax.transAxes)
        ax.text(0.5, 0.04, "rows: true infeas./feas.\ncols: predicted infeas./feas.", ha="center", fontsize=6, transform=ax.transAxes)
        sc = t["screens"]; keys = ["plain", "margins", "classifier_only", "margins_and_classifier"]; lab = ["mean", "margin", "clf.", "both"]
        xx = np.arange(len(keys)); ax = axs[i, 4]
        ax.bar(xx - 0.2, [100 * sc[k]["violation_rate"] for k in keys], 0.4, color="#c0504d", label="accepted but infeasible (%)")
        ax.bar(xx + 0.2, [100 * sc[k]["missed_feasible_rate"] for k in keys], 0.4, color="#7f7f7f", label="feasible but rejected (%)")
        for k_, kk in enumerate(keys):
            p = sc[kk]["WLC_penalty_of_screen_pct"]; ax.text(k_, 104, "–" if p is None else f"+{p:.1f}", ha="center", fontsize=6, color="#1f4e79")
        ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=6.5, rotation=35); ax.set_ylim(0, 116); ax.set_ylabel("%")
        pass
        data[case] = dict(roc=d, sweep=t["used_classifier"]["sweep"], confusion={k: t[k]["confusion"] for k in ("original", "used_classifier")}, screens=sc, n=int(len(y)), n_feasible=int(y.sum()))
    axs[2, 0].set_xlabel("false-positive rate"); axs[2, 1].set_xlabel("recall"); axs[2, 2].set_xlabel("decision threshold"); axs[2, 4].set_xlabel("constraint screen")
    for j, tt in enumerate(["(a) ROC", "(b) precision–recall", "(c) threshold", "(d) confusion", "(e) screens"]): axs[0, j].set_title(tt, loc="left", fontsize=7.5)
    hh, ll = axs[0, 4].get_legend_handles_labels()
    fig.legend(hh + [plt.Line2D([], [], ls="none")], ll + ["blue numbers above bars: WLC penalty of the screen (%)"], loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(h_pad=1.0, w_pad=0.5, rect=(0, 0.035, 1, 1))
    save(fig, "fig_classifier_v3", data)


if __name__ == "__main__":
    names = sys.argv[1:] or ["classifier", "landscape", "heatmaps", "b1", "b2_b4", "pareto", "calibration", "uncertainty", "wlc_modules", "surrogates", "radiance", "renders"]
    for n in names:
        try: globals()[n]()
        except Exception as e: print("FAILED", n, repr(e))
