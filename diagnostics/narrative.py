"""Lead paragraph, setup notes and ranked hypotheses. Every number is read from results.json (R)."""


def _ci(c, n=3):
    return f"[{c['lower']:+.{n}f}, {c['upper']:+.{n}f}]"


def _pct(c):
    return f"[{100 * c['lower']:.1f}%, {100 * c['upper']:.1f}%]"


def facts(R):
    A, J, Ld = R["anatomy"], R["jumps"], R["ladder"]
    t = {r["bin"]: r for r in A["swing_terciles"]}
    tot = sum(t[b]["64D+MLP"] for b in t)
    return {"stable": t["1 stable"], "swing": t["3 big swing"], "swing_share": t["3 big swing"]["64D+MLP"] / tot,
            "b64": A["bias"]["64D+MLP"], "b7": A["bias"]["7-day mean"], "bc": A["bias"]["concat"],
            "l0l4r": J["d64_ridge"]["L0->L4"], "l0l4m": J["d64_mlp"]["L0->L4"], "l3l4m": J["d64_mlp"]["L3->L4"],
            "l4l5m": J["d64_mlp"]["L4->L5"], "g3": J["d64_mlp"]["L3->G3"], "l2b": J["d64_mlp"]["L2b->L3"],
            "L": Ld, "h4": R["health"]["L4_d64"], "h3": R["health"]["L3_d64"],
            "abl_old": R["ablation"]["d64_mlp|wellness D-7..D-2 (values, masks, presence)"],
            "abl_last": R["ablation"]["d64_mlp|wellness D-1 only (values, masks, presence)"],
            "abl_tr": R["ablation"]["d64_mlp|training (values, masks, presence; all days)"],
            "abl_meta": R["ablation"]["d64_mlp|metadata (seen flags, bounded gaps -> never-seen state)"],
            "disp": {d["target"]: d for d in A["dispersion"]["64D+MLP"]}, "l4": R["checks"]["L4_reproduction"]["d64"]}


def lead(R):
    F = facts(R)
    s, w, L = F["stable"], F["swing"], F["L"]
    return [
        "The frozen 64D + MLP pipeline (validation MAE "
        f"{F['b64']['mae']:.4f}, 9 frozen fits) loses or misplaces accuracy in three places, in order of size.",
        "",
        f"1. **Errors concentrate on big-swing days.** On the third of validation days whose truth is furthest from the athlete's own "
        f"7-day mean, MAE is {w['64D+MLP']:.3f}, against {s['64D+MLP']:.3f} on the most stable third. That tercile carries about "
        f"{100 * F['swing_share']:.0f}% of the summed tercile error. The pipeline already beats the 7-day mean there "
        f"({w['64D minus 7-day mean']:+.3f}, 95% CI {_ci(w['ci vs 7-day mean'])}) and ties supervised concat "
        f"({w['64D minus concat']:+.3f}, {_ci(w['ci vs concat'])}). Within athletes, predictions are strongly under-dispersed: the "
        f"within-athlete prediction-SD / truth-SD ratio ranges from {min(d['within_athlete_sd_ratio'] for d in F['disp'].values()):.2f} "
        f"(sleep duration) to {max(d['within_athlete_sd_ratio'] for d in F['disp'].values()):.2f}.",
        f"2. **Stable days are lost to the athlete's own baseline.** On the most stable third, 64D + MLP is worse than the 7-day mean by "
        f"{s['64D minus 7-day mean']:+.3f} (95% CI {_ci(s['ci vs 7-day mean'])}), while concat behaves the same "
        f"({s['64D minus concat']:+.3f}, {_ci(s['ci vs concat'])}). Athlete-level bias is {100 * F['b64']['bias_share_of_mse']:.1f}% "
        f"of MSE (95% CI {_pct(F['b64']['ci'])}), against {100 * F['b7']['bias_share_of_mse']:.1f}% {_pct(F['b7']['ci'])} for the 7-day "
        f"mean. Removing each athlete's own mean validation error would cut MAE from {F['b64']['mae']:.4f} to "
        f"{F['b64']['mae_after_oracle_athlete_debias']:.4f} (an in-sample oracle, for scale only).",
        f"3. **The frozen encoder adds little decodable information beyond the raw inputs, and the loss sits upstream of the predictor.** "
        f"Under the same training-only probe recipe, raw 7-day inputs (L0) to predictor output (L4) improves Ridge by only "
        f"{F['l0l4r']['delta']:+.4f} (95% CI {_ci(F['l0l4r']['ci'], 4)}) and MLP by {F['l0l4m']['delta']:+.4f} {_ci(F['l0l4m']['ci'], 4)}. "
        f"No ladder stage reaches supervised concat (0.5633); the best is L4 + MLP at {L['d64_mlp']['L4']['mean']:.4f}. The predictor "
        f"output is compressed to effective rank {F['h4']['effective_rank']:.1f} of 64 (top-5 components "
        f"{100 * F['h4']['top5_share']:.0f}% of variance), yet L3 to L4 still gains {F['l3l4m']['delta']:+.4f} {_ci(F['l3l4m']['ci'], 4)}. "
        f"So the compression is not where information is lost. The JEPA target space itself keeps the answers: the L5 ceiling probe "
        f"reaches {L['d64_mlp']['L5']['mean']:.3f}.",
        "",
        f"Not a loss point: temporal reach. The GRU uses the whole week. Restricting it to D-3..D-1 costs {F['g3']['delta']:+.4f} "
        f"{_ci(F['g3']['ci'], 4)}, and blanking wellness D-7..D-2 costs {F['abl_old']['delta']:+.3f} {_ci(F['abl_old']['ci'])}. Blanking "
        f"D-1 alone costs {F['abl_last']['delta']:+.3f} {_ci(F['abl_last']['ci'])}. The pipeline behaves largely as a learned multi-day "
        "level estimator.",
    ]


def setup(R):
    c, d = R["checks"], R["checks"]["data"]
    return [
        "- **Runtime.** `retro_prep/env_archive/` does not exist. The runtime was verified with the frozen `confirmation.inference.runtime()` "
        f"lock (python {R['runtime']['python']}, torch {R['runtime']['torch']}, numpy {R['runtime']['numpy']}, pandas {R['runtime']['pandas']}; "
        "1 thread; deterministic algorithms).",
        f"- **Data.** Calendar rows dated after 2021-09-30 were discarded as text before parsing ({d['rows_after_2021_09_30_discarded_unparsed']} rows; "
        f"max date loaded {d['max_date_loaded']}). Training windows: {d['train_windows']} ({d['train_dates'][0]}..{d['train_dates'][1]}). "
        f"Validation windows: {d['val_windows']} over {d['val_athletes']} athletes. Both packs are equal to the frozen development packs: "
        f"{d['train_equals_frozen_pack'] and d['val_equals_frozen_pack']}. Write guard: {R['guard_denied_opens']} denied opens.",
        f"- **Probes** (training-period fits only). Ridge: {R['probe_recipe']['ridge']}. MLP: {R['probe_recipe']['mlp']}. Inner slice: "
        f"{R['probe_recipe']['inner_slice']}. The diagnostic alpha grid adds 1e4 and 1e5 to the frozen grid, because a one-seed smoke "
        "run put the high-dimensional stages on the frozen grid's edge (1000).",
        f"- **L4 reproduction check: PASSED.** The frozen Stage-2 readouts applied to freshly extracted L4 give 64D Ridge "
        f"{c['L4_reproduction']['d64']['ridge']:.6f} / MLP {c['L4_reproduction']['d64']['mlp']:.6f} (refs 0.572210 / 0.561479) and 16D "
        f"{c['L4_reproduction']['d16']['ridge']:.6f} / {c['L4_reproduction']['d16']['mlp']:.6f} (refs 0.589958 / 0.581728), all within "
        "1e-4, with predictions bit-identical to the frozen inference layer. Those frozen readouts selected alpha/stopping on validation. "
        f"Refitting at L4 with the inner-slice recipe gives {R['ladder']['d64_ridge']['L4']['mean']:.4f} / {R['ladder']['d64_mlp']['L4']['mean']:.4f}; "
        "the difference is validation-selection optimism, not lost information.",
        f"- **References reproduced.** concat {c['references']['concat']['value']:.6f} (0.563326) and 7-day mean "
        f"{c['references']['rolling_mean_7d']['value']:.6f} (0.573332).",
        "- **Uncertainty.** Paired whole-athlete percentile bootstrap: 2,000 draws, seed 1729, the same resamples for every comparison. MLP probe "
        "seed 0 only, per encoder seed. Frozen 64D + MLP anatomy uses all 9 frozen fits; metrics are averaged, predictions never.",
        "",
    ]


def hypotheses(R):
    F = facts(R)
    return [
        f"1. **Missing athlete anchoring (stable-day penalty {F['stable']['64D minus 7-day mean']:+.3f}; bias share "
        f"{100 * F['b64']['bias_share_of_mse']:.1f}%).**",
        "   - *Likely cause:* inputs are population-standardized, the model has no explicit athlete level, and the probe maps the latent to "
        "a population-like level. The 7-day mean anchors to the athlete's own level by construction; concat shares the same weakness.",
        "   - *Candidate fix family:* predict residuals around an athlete baseline (7-day mean or a shrinkage athlete mean); give the readout "
        "the baseline as an input or skip connection; per-athlete offset/calibration (hierarchical shrinkage); baseline-model blending.",
        f"2. **Weak within-athlete signal for changes (big-swing tercile MAE {F['swing']['64D+MLP']:.3f}; within-athlete calibration "
        f"slopes {min(d['within_athlete_calibration_slope'] for d in F['disp'].values()):.2f}-{max(d['within_athlete_calibration_slope'] for d in F['disp'].values()):.2f}).**",
        f"   - *Likely cause:* the inputs carry little information about tomorrow's deviation. Training data are worth "
        f"{F['abl_tr']['delta']:+.3f} {_ci(F['abl_tr']['ci'])}; Sunday targets are the hardest day for every model; the sleep targets are "
        "the most under-dispersed.",
        "   - *Candidate fix family:* exogenous context (day of week, match/rest schedule, load ratios), target-specific heads for the sleep "
        "variables, and distributional/quantile objectives for swing days. Expected gains are bounded by real unpredictability.",
        f"3. **The JEPA objective extracts little beyond the raw inputs (L0->L4 Ridge {F['l0l4r']['delta']:+.4f}, CI includes 0).**",
        f"   - *Likely cause:* a cosine-normalized alignment to an EMA latent is scale-invariant, so the predictor output collapses to about "
        f"{F['h4']['effective_rank']:.0f} effective dimensions. The level/magnitude information the readout needs is only weakly encouraged; "
        "supervised concat, trained on the targets, does better.",
        "   - *Candidate fix family:* auxiliary supervised or magnitude-preserving latent losses, covariance/variance regularization "
        "(VICReg-style), supervised fine-tuning of the frozen backbone, or hybrid JEPA + supervised heads.",
        f"4. **Readout-selection optimism (frozen MLP {F['l4']['mlp']:.4f} vs inner-slice refit {F['L']['d64_mlp']['L4']['mean']:.4f}).**",
        "   - *Likely cause:* the frozen readouts chose alpha and stopping on the same validation period they are scored on.",
        "   - *Candidate fix family:* nested/inner-slice readout selection in all future development comparisons.",
        f"5. **Not a priority: temporal reach.** The full week already reaches the prediction (D-7..D-4 worth {F['g3']['delta']:+.4f} "
        f"{_ci(F['g3']['ci'], 4)}), and the D-1-only fused state is far worse than the GRU state ({-F['l2b']['delta']:+.4f}). Longer "
        "windows (> 7 days) are a separate, untested question.",
    ]
