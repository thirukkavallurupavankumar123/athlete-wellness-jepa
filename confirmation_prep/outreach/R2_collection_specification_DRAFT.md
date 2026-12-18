# R2 prospective collection specification: DRAFT, NOT SENT

Status: ready-to-share draft for candidate clubs. **Not sent.** It requires authorization of R2 outreach and of the club search. It implements PREREGISTRATION_v1, frozen in `confirmation_prep/FREEZE_v1.json`.

R2 answers a different question from R1: does the frozen 64D advantage hold for athletes and a club the model has never seen? R2 is a separate population, with its own estimate, interval and claim. **It is never pooled with R1.**

| Element | Specification |
|---|---|
| Claim | New-club, unseen-athlete, future-period generalization, limited to the declared population (sport, sex, level, age band, country) |
| Population | Declared before collection. Adult athletes only, unless a separate ethics review approves otherwise. A population close to development (elite or sub-elite women's soccer) gives the cleanest test; anything else adds a named transfer question |
| Instrument | The development wellness questionnaire delivered verbatim (same wording, anchors, scale, direction, recall period, language). Satisfies the wellness contract (PREREGISTRATION_v1 14.1) |
| Training capture | Per-session duration (minutes) and RPE on the development scale, with a stable session ID. Multiple sessions per day are allowed and are summed by the frozen code. Exact duplicates of one session are removed by the data manager, with counts reported |
| Precision target | **h = 0.009**: the 95% athlete-bootstrap half-width of Δ = MAE(64D + Ridge) − MAE(16D + Ridge). This is a precision target, not an effect threshold |
| Roster | **≥ 25 athletes in this population**, across one or more clubs declared in advance |
| Duration: blinded stopping rule (D6) | At the end of each calendar month from month 4, where month 1 contains the collection start, a neutral data manager computes eligible-target counts per athlete and per day from record presence only. There are no values and no predictions. The data manager then projects the half-width with the frozen variance components: `h_proj = 1.959964 · sqrt(τ²/N + σw²·Dw/(N·ñ) + σc²·Dc/T)`, where τ² = 3.429e-4, σw² = 3.736e-3, Dw = 1.198, σc² = 3.075e-5, Dc = 1.097, N = athletes with ≥ 14 eligible targets, ñ = harmonic mean of their counts, and T = distinct target days. **Collection ends at the first checkpoint with h_proj ≤ 0.0081, or at 12 months, whichever is first.** Analysts see only the projection and the counts. Planning reference: 25 athletes at 70% completeness project to about 0.0084 at 3 months and 0.0078 at 6 months (`precision_report.md`), so a stop around months 5–6 is plausible |
| Data freeze (event-date primary) | One export taken **14 days after the last target date**. Every record is used as it stands in that snapshot, corrections included, attached to its event date. An export start date is declared; nothing earlier is ever delivered. Each athlete's calendar starts at their first record in the export |
| Timestamp capture | Server-side submission timestamps (UTC plus IANA zone) and the full version/edit history for every wellness and session record, built into the collection app from day one. These are needed only for the descriptive availability-time analysis (cutoff 00:00 local on D, with the declared target deadline). Without them that analysis is NOT ESTIMABLE |
| Duplicates | The delivered export holds at most one wellness report per athlete × event date. Where several exist, the data manager keeps the latest version present in the data-freeze snapshot, without regard to values, and reports counts per athlete. The analysis harness refuses any export that violates this |
| Missingness | No report, blank field, invalid value and valid zero must all be distinguishable (PREREGISTRATION_v1 14.3). Days without a session record stay unknown, never zero |
| Eligibility | A target is eligible only if the frozen window builder creates it (7 calendar rows of the athlete's export calendar, complete 7-variable target), at least one of the 7 history days has a usable wellness value, the date is within membership and consent, and the athlete has ≥ 14 such targets |
| Multi-club | Allowed if declared in advance. Club is an extra clustering level and is stated in the annex |
| Compliance target | At least 70% complete daily wellness, monitored weekly via counts only, never outcome values |
| Sealed outcomes | A neutral data manager holds all records. Before analysis, the analysts receive only non-outcome metadata (enrollment, counts, coverage, exclusion codes, duplicate counts) |
| Baseline fallbacks | Every R2 athlete is new, so whenever a variable has no observation in D − 7..D − 1, persistence and the 7-day rolling mean predict the frozen 2020–2021 SoccerMon population training mean (normalizer means; PREREGISTRATION_v1 section 8). This is declared in advance |
| Consent and governance | Informed consent covering research use and model evaluation; a named data controller; a data processing agreement; ethics approval where required |
| Exposure | Data from the collection period is never used for any model change, now or later |
| Annex | Before any outcome access the club completes the source-specific annex (PREREGISTRATION_v1 section 19): population, IANA zone, target deadline, collection and export start dates, data-freeze date, roster, membership and consent dates, timestamp availability, crosswalk status (none for R2), session IDs and the data manager |

Do not start collection until the protocol, the data contract and the source are approved.
