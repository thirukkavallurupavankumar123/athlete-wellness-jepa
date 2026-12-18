# NUMBER AUDIT (STEP 0)

Script `paper/figures/number_audit.py`. Matrix `paper/manuscript/EVIDENCE_MATRIX.md`: 26 lettered claim rows (A1, A2, A3, A4, B1, B2, B3, B4, B5, B6, C1, C2, C3, C4, D1, D2, D3, D4, E1, E2, E3, E4, E5, F1, F2, F3). Sections G (Table 5) and H (missing data) have no lettered rows; their numbers are checked in the additional section at the end.

Each matrix number is read from the cited committed file (JSON key, or the cited text where the source is a DECISIONS row or report text) and formatted at the matrix's precision. "derived" = a percentage, count or argmin/argmax that the matrix states, computed from file values. A check passes only if the token occurs in the matrix row **and** equals the source value at that precision.

**Summary: 151 checks, 151 PASS, 0 FAIL; claims without a check: 0.**

| Claim | Item | Matrix | Source at matrix precision | Source (full) | File and key | Derived | Result |
|---|---|---|---|---|---|---|---|
| A1 | SoccerMon V2 primary | `0.4722` | `0.4722` | `0.4721603106556282` | v2/results/ri/results.json mean_over_quarters.D0.primary |  | **PASS** |
| A1 | SoccerMon 7-day median primary | `0.4930` | `0.4930` | `0.4929553404574021` | v2/results/ri/results.json mean_over_quarters.median.primary |  | **PASS** |
| A1 | SoccerMon relative change | `-4.2%` | `-4.2%` | `-4.218440920526123` | v2/results/ri/results.json 100*(D0/median-1) | yes | **PASS** |
| A1 | SoccerMon Δ | `-0.0208` | `-0.0208` | `-0.020795029801773807` | v2/results/ri/results.json combined.'RI* (RI-D0) - 7-day median [primary]'.mean_delta |  | **PASS** |
| A1 | SoccerMon Δ CI lower | `-0.0290` | `-0.0290` | `-0.029001975093944702` | v2/results/ri/results.json combined[...].combined_ci |  | **PASS** |
| A1 | SoccerMon Δ CI upper | `-0.0135` | `-0.0135` | `-0.013543370032225641` | v2/results/ri/results.json combined[...].combined_ci |  | **PASS** |
| A1 | SoccerMon quarters | `4/4` | `4/4` | `(4, 4)` | v2/results/ri/results.json combined[...].quarters_favouring_first |  | **PASS** |
| A1 | PMData M0 primary | `0.5341` | `0.5341` | `0.5340818486417237` | paper/results/pmdata/results.json results.A-R1.scores.M0.pooled.primary.mean |  | **PASS** |
| A1 | PMData 7-day median primary | `0.5578` | `0.5578` | `0.5577928446840388` | paper/results/pmdata/results.json results.A-R1.scores.median.pooled.primary.mean |  | **PASS** |
| A1 | PMData relative change | `-4.3%` | `-4.3%` | `-4.25086056020424` | paper/results/pmdata/results.json 100*(M0/median-1) | yes | **PASS** |
| A1 | PMData Δ (C2) | `-0.0237` | `-0.0237` | `-0.023710996042315108` | paper/results/pmdata/results.json results.A-R1.contrasts.'C2 M0 - median [primary]'.pooled.delta |  | **PASS** |
| A1 | PMData Δ (C2) CI lower | `-0.0356` | `-0.0356` | `-0.03559057690069721` | paper/results/pmdata/results.json ...C2[primary].pooled.ci |  | **PASS** |
| A1 | PMData Δ (C2) CI upper | `-0.0123` | `-0.0123` | `-0.012346940511335185` | paper/results/pmdata/results.json ...C2[primary].pooled.ci |  | **PASS** |
| A1 | PMData sign count | `15/16` | `15/16` | `(15, 16)` | paper/results/pmdata/results.json ...C2.pooled.favour_first/n_untied |  | **PASS** |
| A1 | PMData months | `3/3` | `3/3` | `(3, 3)` | paper/results/pmdata/results.json ...C2.per_fold.*.delta < 0 | yes | **PASS** |
| A2 | soccermon S1 Δ | `+0.0042` | `+0.0042` | `0.0041993921254119045` | paper/results/supp_baselines/results.json results.soccermon.contrasts.'S1 V2 - BPB [primary]' |  | **PASS** |
| A2 | soccermon S1 Δ CI lower | `-0.0012` | `-0.0012` | `-0.0011734854511704297` | paper/results/supp_baselines/results.json results.soccermon.contrasts.'S1 V2 - BPB [primary]' |  | **PASS** |
| A2 | soccermon S1 Δ CI upper | `+0.0094` | `+0.0094` | `0.009356853373810472` | paper/results/supp_baselines/results.json results.soccermon.contrasts.'S1 V2 - BPB [primary]' |  | **PASS** |
| A2 | soccermon S1 label | `inconclusive` | `inconclusive` | `inconclusive` | paper/results/supp_baselines/results.json results.soccermon.contrasts.'S1 ...'.label |  | **PASS** |
| A2 | pmdata S1 Δ | `+0.0158` | `+0.0158` | `0.015796256904120516` | paper/results/supp_baselines/results.json results.pmdata.contrasts.'S1 V2 - BPB [primary]' |  | **PASS** |
| A2 | pmdata S1 Δ CI lower | `-0.0023` | `-0.0023` | `-0.0023127519096320806` | paper/results/supp_baselines/results.json results.pmdata.contrasts.'S1 V2 - BPB [primary]' |  | **PASS** |
| A2 | pmdata S1 Δ CI upper | `+0.0354` | `+0.0354` | `0.03543006198019881` | paper/results/supp_baselines/results.json results.pmdata.contrasts.'S1 V2 - BPB [primary]' |  | **PASS** |
| A2 | pmdata S1 label | `inconclusive` | `inconclusive` | `inconclusive` | paper/results/supp_baselines/results.json results.pmdata.contrasts.'S1 ...'.label |  | **PASS** |
| A3 | SoccerMon med28 primary | `0.4716` | `0.4716` | `0.4715866857157378` | paper/results/supp_baselines/results.json results.soccermon.scores.med28.primary_mean |  | **PASS** |
| A3 | SoccerMon ewm14 primary | `0.4701` | `0.4701` | `0.47010003863448757` | paper/results/supp_baselines/results.json results.soccermon.scores.ewm14.primary_mean |  | **PASS** |
| A3 | SoccerMon ewm7 primary | `0.4703` | `0.4703` | `0.4702578910937925` | paper/results/supp_baselines/results.json results.soccermon.scores.ewm7.primary_mean |  | **PASS** |
| A3 | SoccerMon V2 primary | `0.4722` | `0.4722` | `0.4721603106556282` | paper/results/supp_baselines/results.json results.soccermon.scores.V2.primary_mean |  | **PASS** |
| A3 | PMData ewm14 primary | `0.5095` | `0.5095` | `0.5094762731344028` | paper/results/supp_baselines/results.json results.pmdata.scores.ewm14.pooled.primary.mean |  | **PASS** |
| A3 | PMData M0 primary (supp run) | `0.5341` | `0.5341` | `0.5340818486417237` | paper/results/supp_baselines/results.json results.pmdata.scores.V2.pooled.primary.mean |  | **PASS** |
| A3 | BPB chose med7 (cells) | `2 of 49` | `2 of 49` | `2 of 49` | paper/results/supp_baselines/results.json selections.BPB (count) | yes | **PASS** |
| A4 | SoccerMon ewm14 RMSE | `0.7142` | `0.7142` | `0.7142267305293853` | paper/results/supp_baselines/results.json results.soccermon.scores.ewm14.secondary_mean |  | **PASS** |
| A4 | SoccerMon V2 RMSE | `0.7204` | `0.7204` | `0.7204366254330191` | paper/results/supp_baselines/results.json results.soccermon.scores.V2.secondary_mean |  | **PASS** |
| A4 | SoccerMon EN RMSE | `0.7174` | `0.7174` | `0.7173877475230538` | paper/results/supp_baselines/results.json results.soccermon.scores.EN.secondary_mean |  | **PASS** |
| A4 | PMData ewm14 RMSE | `0.7519` | `0.7519` | `0.7518958978846166` | paper/results/supp_baselines/results.json results.pmdata.scores.ewm14.pooled.secondary.mean |  | **PASS** |
| A4 | PMData V2 RMSE | `0.7723` | `0.7723` | `0.7723230232273791` | paper/results/supp_baselines/results.json results.pmdata.scores.V2.pooled.secondary.mean |  | **PASS** |
| A4 | PMData EN RMSE | `0.7668` | `0.7668` | `0.7667701817341799` | paper/results/supp_baselines/results.json results.pmdata.scores.EN.pooled.secondary.mean |  | **PASS** |
| A4 | SoccerMon ewm14 is the lowest RMSE of all arms | `EWM-14` | `EWM-14` | `EWM-14` | paper/results/supp_baselines/results.json results.soccermon.scores.*.secondary_mean (argmin) | yes | **PASS** |
| A4 | PMData ewm14 is the lowest RMSE of all arms | `EWM-14` | `EWM-14` | `EWM-14` | paper/results/supp_baselines/results.json results.pmdata.scores.*.pooled.secondary.mean (argmin) | yes | **PASS** |
| B1 | SoccerMon S2 Δ | `+0.0125` | `+0.0125` | `0.012485282319101567` | paper/results/supp_baselines/results.json results.soccermon.contrasts.'S2 V2 - EN [primary]'.delta |  | **PASS** |
| B1 | SoccerMon S2 Δ CI lower | `+0.0058` | `+0.0058` | `0.0057614226869297635` | paper/results/supp_baselines/results.json ...S2[primary].ci |  | **PASS** |
| B1 | SoccerMon S2 Δ CI upper | `+0.0185` | `+0.0185` | `0.01851593573452672` | paper/results/supp_baselines/results.json ...S2[primary].ci |  | **PASS** |
| B1 | quarters favouring V2 | `0/4` | `0/4` | `(0, 4)` | paper/results/supp_baselines/results.json ...S2[primary].quarters_favouring_V2 |  | **PASS** |
| B1 | label | `robust` | `robust` | `robust` | paper/results/supp_baselines/results.json ...S2[primary].label |  | **PASS** |
| B2 | SoccerMon S2 RMSE Δ | `+0.0030` | `+0.0030` | `0.0030488779099652895` | paper/results/supp_baselines/results.json ...soccermon S2[secondary].delta |  | **PASS** |
| B2 | SoccerMon S2 RMSE Δ CI lower | `-0.0054` | `-0.0054` | `-0.005374306118374695` | paper/results/supp_baselines/results.json ...soccermon S2[secondary].ci |  | **PASS** |
| B2 | SoccerMon S2 RMSE Δ CI upper | `+0.0115` | `+0.0115` | `0.011490062698112235` | paper/results/supp_baselines/results.json ...soccermon S2[secondary].ci |  | **PASS** |
| B2 | PMData S2 primary Δ | `+0.0151` | `+0.0151` | `0.015078230356585755` | paper/results/supp_baselines/results.json results.pmdata.contrasts.'S2 V2 - EN [primary]'.pooled.delta |  | **PASS** |
| B2 | PMData S2 primary Δ CI lower | `-0.0002` | `-0.0002` | `-0.00024964228484809016` | paper/results/supp_baselines/results.json ...pmdata S2[primary].pooled.ci |  | **PASS** |
| B2 | PMData S2 primary Δ CI upper | `+0.0318` | `+0.0318` | `0.03178311790203081` | paper/results/supp_baselines/results.json ...pmdata S2[primary].pooled.ci |  | **PASS** |
| B2 | PMData S2 secondary Δ | `+0.0056` | `+0.0056` | `0.005552841493199255` | paper/results/supp_baselines/results.json results.pmdata.contrasts.'S2 V2 - EN [secondary]'.pooled.delta |  | **PASS** |
| B2 | PMData S2 secondary Δ CI lower | `-0.0087` | `-0.0087` | `-0.008727777773728166` | paper/results/supp_baselines/results.json ...pmdata S2[secondary].pooled.ci |  | **PASS** |
| B2 | PMData S2 secondary Δ CI upper | `+0.0198` | `+0.0198` | `0.0198460578134898` | paper/results/supp_baselines/results.json ...pmdata S2[secondary].pooled.ci |  | **PASS** |
| B3 | soccermon S3 Δ | `+0.0067` | `+0.0067` | `0.0067106193561417195` | paper/results/supp_baselines/results.json results.soccermon.contrasts.'S3 V2 - LGBM [primary]' |  | **PASS** |
| B3 | soccermon S3 Δ CI lower | `-0.0035` | `-0.0035` | `-0.0034655466376009685` | paper/results/supp_baselines/results.json results.soccermon.contrasts.'S3 ...' |  | **PASS** |
| B3 | soccermon S3 Δ CI upper | `+0.0151` | `+0.0151` | `0.015101341077020663` | paper/results/supp_baselines/results.json results.soccermon.contrasts.'S3 ...' |  | **PASS** |
| B3 | pmdata S3 Δ | `+0.0020` | `+0.0020` | `0.0019785024605396013` | paper/results/supp_baselines/results.json results.pmdata.contrasts.'S3 V2 - LGBM [primary]' |  | **PASS** |
| B3 | pmdata S3 Δ CI lower | `-0.0230` | `-0.0230` | `-0.022981078228743828` | paper/results/supp_baselines/results.json results.pmdata.contrasts.'S3 ...' |  | **PASS** |
| B3 | pmdata S3 Δ CI upper | `+0.0270` | `+0.0270` | `0.02700815799497947` | paper/results/supp_baselines/results.json results.pmdata.contrasts.'S3 ...' |  | **PASS** |
| B3 | PMData LightGBM fits with <= 2 rounds | `33 of 63` | `33 of 63` | `33 of 63` | paper/results/supp_baselines/results.json selections.LGBM.'PMData *'.best_iter (count) | yes | **PASS** |
| B4 | L2 - L0 primary Δ | `-0.0012` | `-0.0012` | `-0.0012365724628280034` | v2/results/l/results.json combined.'JEPA value: L2 - L0 [primary]'.mean_delta |  | **PASS** |
| B4 | L2 - L0 primary Δ CI lower | `-0.0036` | `-0.0036` | `-0.0035792166560271155` | v2/results/l/results.json combined[...].combined_ci |  | **PASS** |
| B4 | L2 - L0 primary Δ CI upper | `+0.0011` | `+0.0011` | `0.001083535207882312` | v2/results/l/results.json combined[...].combined_ci |  | **PASS** |
| B4 | quarters favouring supervised | `3/4` | `3/4` | `(3, 4)` | v2/results/l/results.json combined[...].quarters_favouring_first |  | **PASS** |
| B4 | L2 - L0 RMSE Δ | `-0.0002` | `-0.0002` | `-0.0002317072408153098` | v2/results/l/results.json combined.'JEPA value: L2 - L0 [secondary]'.mean_delta |  | **PASS** |
| B4 | L2 - L0 RMSE Δ CI lower | `-0.0017` | `-0.0017` | `-0.0016754295456313667` | v2/results/l/results.json combined[...secondary].combined_ci |  | **PASS** |
| B4 | L2 - L0 RMSE Δ CI upper | `+0.0014` | `+0.0014` | `0.0013825699265996836` | v2/results/l/results.json combined[...secondary].combined_ci |  | **PASS** |
| B5 | V3 - V2 primary Δ | `+0.0107` | `+0.0107` | `+0.0107` | origin/v3-dev:v3/DECISIONS.md row 9 (text) |  | **PASS** |
| B5 | V3 - V2 primary CI | `[+0.0046, +0.0171]` | `[+0.0046, +0.0171]` | `[+0.0046, +0.0171]` | origin/v3-dev:v3/DECISIONS.md row 9 (text) |  | **PASS** |
| B5 | V3 better in quarters | `1/4` | `1/4` | `1/4` | origin/v3-dev:v3/DECISIONS.md row 9 (text) |  | **PASS** |
| B5 | V3 - V2 RMSE Δ and CI | `+0.0216 [+0.0154, +0.0283], 0/4` | `+0.0216 [+0.0154, +0.0283], 0/4` | `+0.0216 [+0.0154, +0.0283], 0/4` | origin/v3-dev:v3/DECISIONS.md row 9 (text) |  | **PASS** |
| B6 | V2 - V1 final Δ | `-0.0048` | `-0.0048` | `-0.004845936535150475` | v2/results/ri/results.json combined.'RI* (RI-D0) - V1 final [primary]'.mean_delta |  | **PASS** |
| B6 | V2 - V1 final Δ CI lower | `-0.0067` | `-0.0067` | `-0.006698143834216525` | v2/results/ri/results.json combined[...].combined_ci |  | **PASS** |
| B6 | V2 - V1 final Δ CI upper | `-0.0028` | `-0.0028` | `-0.0027693554292922266` | v2/results/ri/results.json combined[...].combined_ci |  | **PASS** |
| B6 | quarters | `4/4` | `4/4` | `(4, 4)` | v2/results/ri/results.json combined[...].quarters_favouring_first |  | **PASS** |
| C1 | SoccerMon S4 primary Δ | `-0.0075` | `-0.0075` | `-0.007549172966609622` | paper/results/supp_baselines/results.json results.soccermon.contrasts.'S4 V2 - WO [primary]'.delta |  | **PASS** |
| C1 | SoccerMon S4 primary Δ CI lower | `-0.0104` | `-0.0104` | `-0.010388427760413944` | paper/results/supp_baselines/results.json ...S4[primary].ci |  | **PASS** |
| C1 | SoccerMon S4 primary Δ CI upper | `-0.0047` | `-0.0047` | `-0.004739907898222533` | paper/results/supp_baselines/results.json ...S4[primary].ci |  | **PASS** |
| C1 | SoccerMon S4 secondary Δ | `-0.0087` | `-0.0087` | `-0.008729188305307166` | paper/results/supp_baselines/results.json results.soccermon.contrasts.'S4 V2 - WO [secondary]'.delta |  | **PASS** |
| C1 | SoccerMon S4 secondary Δ CI lower | `-0.0117` | `-0.0117` | `-0.011674715242035045` | paper/results/supp_baselines/results.json ...S4[secondary].ci |  | **PASS** |
| C1 | SoccerMon S4 secondary Δ CI upper | `-0.0061` | `-0.0061` | `-0.006089395934300486` | paper/results/supp_baselines/results.json ...S4[secondary].ci |  | **PASS** |
| C1 | quarters favouring V2 | `4/4` | `4/4` | `(4, 4)` | paper/results/supp_baselines/results.json ...soccermon S4[primary].quarters_favouring_V2 |  | **PASS** |
| C2 | PMData S4 Δ | `+0.0026` | `+0.0026` | `0.002563568095288388` | paper/results/supp_baselines/results.json results.pmdata.contrasts.'S4 V2 - WO [primary]'.pooled.delta |  | **PASS** |
| C2 | PMData S4 Δ CI lower | `-0.0040` | `-0.0040` | `-0.004013888144019085` | paper/results/supp_baselines/results.json ...pmdata S4.pooled.ci |  | **PASS** |
| C2 | PMData S4 Δ CI upper | `+0.0088` | `+0.0088` | `0.00880080123111898` | paper/results/supp_baselines/results.json ...pmdata S4.pooled.ci |  | **PASS** |
| C2 | sign count V2/comparator | `5/11` | `5/11` | `(5, 11)` | paper/results/supp_baselines/results.json ...pmdata S4.pooled.favour_first/second |  | **PASS** |
| C3 | M1 - M0 Δ | `-0.0016` | `-0.0016` | `-0.0015578735146149457` | paper/results/pmdata/results.json results.A-R1.contrasts.'C1 M1 - M0 [primary]'.pooled.delta |  | **PASS** |
| C3 | M1 - M0 Δ CI lower | `-0.0053` | `-0.0053` | `-0.005328227255270776` | paper/results/pmdata/results.json ...C1.pooled.ci |  | **PASS** |
| C3 | M1 - M0 Δ CI upper | `+0.0017` | `+0.0017` | `0.0016747646858719938` | paper/results/pmdata/results.json ...C1.pooled.ci |  | **PASS** |
| C3 | sign count | `9/7` | `9/7` | `(9, 7)` | paper/results/pmdata/results.json ...C1.pooled.favour_first/second |  | **PASS** |
| C3 | months favouring M1 | `1/3` | `1/3` | `(1, 3)` | paper/results/pmdata/results.json ...C1.per_fold | yes | **PASS** |
| C3 | largest gain not excluded, as % of M0 error | `1%` | `1%` | `0.9976424528977192` | paper/results/pmdata/results.json -100*C1.ci_lower/M0 | yes | **PASS** |
| C4 | A-R0 M1 - M0 Δ | `+0.0043` | `+0.0043` | `0.004287350341129474` | paper/results/pmdata/results.json results.A-R0.contrasts.'C1 M1 - M0 [primary]'.pooled.delta |  | **PASS** |
| C4 | A-R0 M1 - M0 Δ CI lower | `+0.0014` | `+0.0014` | `0.0014309393867593361` | paper/results/pmdata/results.json ...A-R0 C1.pooled.ci |  | **PASS** |
| C4 | A-R0 M1 - M0 Δ CI upper | `+0.0072` | `+0.0072` | `0.007239262942962391` | paper/results/pmdata/results.json ...A-R0 C1.pooled.ci |  | **PASS** |
| C4 | sign count | `5/11` | `5/11` | `(5, 11)` | paper/results/pmdata/results.json ...A-R0 C1.pooled |  | **PASS** |
| C4 | not robust | `not robust` | `not robust` | `not robust` | paper/results/pmdata/results.json ...A-R0 C1.label |  | **PASS** |
| D1 | C2 robust | `robustly` | `robustly` | `robustly` | paper/results/pmdata/results.json results.A-R1.contrasts.'C2 M0 - median [primary]'.label |  | **PASS** |
| D1 | C3 robust | `robustly` | `robustly` | `robustly` | paper/results/pmdata/results.json results.A-R1.contrasts.'C3 M1 - median [primary]'.label |  | **PASS** |
| D2 | cross-team V2 - median | `-0.0006 [-0.0101, +0.0085], 3/8` | `-0.0006 [-0.0101, +0.0085], 3/8` | `-0.0006 [-0.0101, +0.0085], 3/8` | v2/DECISIONS.md row 22 (text) |  | **PASS** |
| D2 | PMData design B M0 - median | `-0.0048` | `-0.0048` | `-0.0048460454573921435` | paper/results/pmdata/results.json results.B-R1.contrasts.'C2 M0 - median [primary]'.pooled.delta |  | **PASS** |
| D2 | PMData design B M0 - median CI lower | `-0.0245` | `-0.0245` | `-0.02445624468796716` | paper/results/pmdata/results.json ...B-R1 C2.pooled.ci |  | **PASS** |
| D2 | PMData design B M0 - median CI upper | `+0.0159` | `+0.0159` | `0.01587934895438522` | paper/results/pmdata/results.json ...B-R1 C2.pooled.ci |  | **PASS** |
| D3 | 2021-Q4 V2 - median | `-0.0544` | `-0.0544` | `-0.054411312848771265` | v2/results/q4_local/run_20261207T043123Z/results.json contrasts.'V2-INC - 7-day median [primary]'.delta |  | **PASS** |
| D3 | 2021-Q4 V2 - median CI lower | `-0.0800` | `-0.0800` | `-0.07996015204216848` | v2/results/q4_local/run_20261207T043123Z/results.json contrasts[...].ci |  | **PASS** |
| D3 | 2021-Q4 V2 - median CI upper | `-0.0318` | `-0.0318` | `-0.03179315894109857` | v2/results/q4_local/run_20261207T043123Z/results.json contrasts[...].ci |  | **PASS** |
| D4 | M0 - persistence | `-0.0964` | `-0.0964` | `-0.09638007964046957` | paper/results/pmdata/results.json results.A-R1.contrasts.'D2 M0 - persistence [primary]'.pooled.delta |  | **PASS** |
| D4 | M0 - persistence CI lower | `-0.1314` | `-0.1314` | `-0.13135229626370187` | paper/results/pmdata/results.json ...D2.pooled.ci |  | **PASS** |
| D4 | M0 - persistence CI upper | `-0.0620` | `-0.0620` | `-0.06202864976584209` | paper/results/pmdata/results.json ...D2.pooled.ci |  | **PASS** |
| E1 | S1 V2 AUROC | `0.568` | `0.568` | `0.5680171484417987` | paper/results/swing_cal/results.json results.a.within_athlete.S1_V2.pooled |  | **PASS** |
| E1 | S1 V2 AUROC CI lower | `0.554` | `0.554` | `0.5543986874316782` | paper/results/swing_cal/results.json ...S1_V2.ci |  | **PASS** |
| E1 | S1 V2 AUROC CI upper | `0.580` | `0.580` | `0.5801872801224364` | paper/results/swing_cal/results.json ...S1_V2.ci |  | **PASS** |
| E1 | S2 SD7 AUROC | `0.569` | `0.569` | `0.569127795033494` | paper/results/swing_cal/results.json results.a.within_athlete.S2_SD7.pooled |  | **PASS** |
| E1 | S2 SD7 AUROC CI lower | `0.557` | `0.557` | `0.557206621692693` | paper/results/swing_cal/results.json ...S2_SD7.ci |  | **PASS** |
| E1 | S2 SD7 AUROC CI upper | `0.581` | `0.581` | `0.5812894062802163` | paper/results/swing_cal/results.json ...S2_SD7.ci |  | **PASS** |
| E1 | A1 Δ | `-0.0011` | `-0.0011` | `-0.0011106465916952074` | paper/results/swing_cal/results.json ...A1_delta.pooled |  | **PASS** |
| E1 | A1 Δ CI lower | `-0.0147` | `-0.0147` | `-0.014698184338533406` | paper/results/swing_cal/results.json ...A1_delta.ci |  | **PASS** |
| E1 | A1 Δ CI upper | `+0.0126` | `+0.0126` | `0.012590984065534097` | paper/results/swing_cal/results.json ...A1_delta.ci |  | **PASS** |
| E1 | quarters with Δ > 0 | `2/4` | `2/4` | `(2, 4)` | paper/results/swing_cal/results.json ...A1_delta.quarters | yes | **PASS** |
| E2 | readiness Δ | `+0.084` | `+0.084` | `0.08361409984661906` | paper/results/swing_cal/results.json ...per_answer.readiness.delta.value |  | **PASS** |
| E2 | readiness Δ CI lower | `0.049` | `0.049` | `0.04934586441938349` | paper/results/swing_cal/results.json ...per_answer.readiness.delta.ci |  | **PASS** |
| E2 | readiness Δ CI upper | `0.116` | `0.116` | `0.11646255141026782` | paper/results/swing_cal/results.json ...per_answer.readiness.delta.ci |  | **PASS** |
| E2 | stress Δ | `-0.071` | `-0.071` | `-0.0706401096902661` | paper/results/swing_cal/results.json ...per_answer.stress.delta.value |  | **PASS** |
| E2 | mood Δ | `-0.078` | `-0.078` | `-0.07770426839306215` | paper/results/swing_cal/results.json ...per_answer.mood.delta.value |  | **PASS** |
| E3 | 80% coverage | `0.808` | `0.808` | `0.8081147593117182` | paper/results/swing_cal/results.json results.b.levels.'80%'.window_level |  | **PASS** |
| E3 | 80% coverage CI lower | `0.778` | `0.778` | `0.777675809445039` | paper/results/swing_cal/results.json results.b.levels.'80%'.window_level_ci |  | **PASS** |
| E3 | 80% coverage CI upper | `0.836` | `0.836` | `0.8363778095402379` | paper/results/swing_cal/results.json results.b.levels.'80%'.window_level_ci |  | **PASS** |
| E3 | 90% coverage | `0.908` | `0.908` | `0.9077169961789298` | paper/results/swing_cal/results.json results.b.levels.'90%'.window_level |  | **PASS** |
| E3 | 90% coverage CI lower | `0.889` | `0.889` | `0.8894330348912983` | paper/results/swing_cal/results.json results.b.levels.'90%'.window_level_ci |  | **PASS** |
| E3 | 90% coverage CI upper | `0.924` | `0.924` | `0.9244263619191088` | paper/results/swing_cal/results.json results.b.levels.'90%'.window_level_ci |  | **PASS** |
| E4 | 80% across-athlete min | `0.53` | `0.53` | `0.5259497057249866` | paper/results/swing_cal/results.json results.b.levels.'80%'.spread_all_answers.min |  | **PASS** |
| E4 | 80% across-athlete p10 | `0.66` | `0.66` | `0.6638985088985089` | paper/results/swing_cal/results.json results.b.levels.'80%'.spread_all_answers.p10 |  | **PASS** |
| E4 | 80% across-athlete p50 | `0.80` | `0.80` | `0.8015913508260447` | paper/results/swing_cal/results.json results.b.levels.'80%'.spread_all_answers.p50 |  | **PASS** |
| E4 | 80% across-athlete p90 | `0.92` | `0.92` | `0.9152975355640153` | paper/results/swing_cal/results.json results.b.levels.'80%'.spread_all_answers.p90 |  | **PASS** |
| E4 | share > 10 points short | `20.0%` | `20.0%` | `20.0` | paper/results/swing_cal/results.json ...share_below_nominal_minus_10pts |  | **PASS** |
| E5 | 80% narrowest width (mood) | `0.97` | `0.97` | `0.9701264075318564` | paper/results/swing_cal/results.json results.b.levels.'80%'.width_raw_mean.mood |  | **PASS** |
| E5 | 80% widest width (readiness) | `2.10` | `2.10` | `2.1044932516977792` | paper/results/swing_cal/results.json results.b.levels.'80%'.width_raw_mean.readiness |  | **PASS** |
| E5 | 80% mood is min and readiness is max | `0.97` | `0.97` | `0.97` | paper/results/swing_cal/results.json width_raw_mean argmin/argmax | yes | **PASS** |
| E5 | 90% narrowest width (mood) | `1.66` | `1.66` | `1.657763950095055` | paper/results/swing_cal/results.json results.b.levels.'90%'.width_raw_mean.mood |  | **PASS** |
| E5 | 90% widest width (readiness) | `2.98` | `2.98` | `2.9809148679313417` | paper/results/swing_cal/results.json results.b.levels.'90%'.width_raw_mean.readiness |  | **PASS** |
| E5 | 90% mood is min and readiness is max | `1.66` | `1.66` | `1.66` | paper/results/swing_cal/results.json width_raw_mean argmin/argmax | yes | **PASS** |
| F1 | V2-INC reproduction max |diff| | `0.0` | `0.0` | `0.0` | paper/results/supp_baselines/checks.json stage1.reproduction_soccermon.per_seed.*.max_abs_diff_* |  | **PASS** |
| F1 | PMData M0 reproduction max |diff| | `1.1e-16` | `1.1e-16` | `1.1e-16` | paper/results/supp_baselines/checks.json stage1.reproduction_pmdata.max_abs_diff |  | **PASS** |
| F2 | targets unchanged | `1,400/1,400` | `1,400/1,400` | `1,400/1,400` | paper/results/supp_baselines/checks.json leakage.*.unchanged/targets | yes | **PASS** |
| F2 | positive control per fold | `200/200` | `200/200` | `200/200` | paper/results/supp_baselines/checks.json leakage.*.control_changed | yes | **PASS** |
| F3 | V2 configurations | `14 of a 15` | `14 of a 15` | `14 of a 15` | v2/DECISIONS.md row 21 (text) |  | **PASS** |
| F3 | PMData fits | `60 fits` | `60 fits` | `60 fits` | paper/results/pmdata/REPORT.md (text) |  | **PASS** |
| F3 | PMData learned + baselines | `2 learned + 3 baselines` | `2 learned + 3 baselines` | `2 learned + 3 baselines` | paper/results/pmdata/REPORT.md (text) |  | **PASS** |
| F3 | supplementary V2 fits | `78 V2 fits` | `78 V2 fits` | `78 V2 fits` | paper/results/supp_baselines/checks.json stage1.forecasts_verified |  | **PASS** |
| F3 | LightGBM trainings | `1,995` | `1,995` | `1995` | paper/results/supp_baselines/checks.json fit_counts.lgb_trainings |  | **PASS** |
| F3 | Elastic Net fits | `784` | `784` | `784` | paper/results/supp_baselines/checks.json fit_counts.en_fits |  | **PASS** |
| F3 | supplementary contrasts | `8 contrasts` | `8 contrasts` | `8 contrasts` | paper/results/supp_baselines/results.json results.*.contrasts (primary keys) | yes | **PASS** |

## Additional checks (correction prompt step 4: Table 5 composites and the missing-data counts in T1)

**49 checks, 49 PASS, 0 FAIL.** The shown value must equal the source value, and the committed value where one with the same definition exists.

| Section | Item | Shown in asset | Source | Committed (same definition) | Source file | Committed source | Result |
|---|---|---|---|---|---|---|---|
| G | Table 5 composite relative change, SoccerMon (csv -> md) | `-4.2%` | `-4.2%` | `` | paper/table5/table5.csv rel |  | **PASS** |
| G | Table 5 composite relative change, SoccerMon (csv vs committed scores) | `-4.2%` | `-4.2%` | `` | v2/results/ri/results.json 100*(D0/median-1) primary |  | **PASS** |
| G | Table 5 composite relative change, SoccerMon (matrix G text) | `-4.2%` | `-4.2%` | `` | EVIDENCE_MATRIX §G |  | **PASS** |
| G | Table 5 composite relative change, PMData (csv -> md) | `-4.3%` | `-4.3%` | `` | paper/table5/table5.csv rel |  | **PASS** |
| G | Table 5 composite relative change, PMData (csv vs committed scores) | `-4.3%` | `-4.3%` | `` | paper/results/pmdata/results.json 100*(M0/median-1) primary |  | **PASS** |
| G | Table 5 composite relative change, PMData (matrix G text) | `-4.3%` | `-4.3%` | `` | EVIDENCE_MATRIX §G |  | **PASS** |
| G | Table 5 sign: V2 composite below median, SoccerMon | `negative` | `negative` | `` | paper/table5/table5.csv rel = 100*(V2/median-1) |  | **PASS** |
| G | Table 5 sign: V2 composite below median, PMData | `negative` | `negative` | `` | paper/table5/table5.csv rel = 100*(V2/median-1) |  | **PASS** |
| G | Table 5 RMSE-block note present under the RMSE block | `present` | `present` | `` | paper/table5/table5.md |  | **PASS** |
| H | T1 SoccerMon calendar rows | `23076` | `23076` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 SoccerMon report days | `15072` | `15072` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 SoccerMon complete days | `14998` | `14998` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 SoccerMon eligible targets | `14605` | `14605` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 SoccerMon evaluation windows (sum) | `9733` | `9733` | `9733` | paper/audit/missing_data.csv | v2/results/STEP1.md split table (sum of Eval) | **PASS** |
| H | T1 PMData calendar rows | `2299` | `2299` | `2299` | paper/audit/missing_data.csv | paper/audit/PMDATA_AUDIT.md §2 | **PASS** |
| H | T1 PMData report days | `1724` | `1724` | `1724` | paper/audit/missing_data.csv | paper/audit/PMDATA_AUDIT.md §2 | **PASS** |
| H | T1 PMData complete days (R1) | `1651` | `1651` | `1651` | paper/audit/missing_data.csv | paper/audit/PMDATA_AUDIT.md §2 | **PASS** |
| H | T1 PMData complete days (R0) | `1720` | `1720` | `1720` | paper/audit/missing_data.csv | paper/audit/PMDATA_AUDIT.md §2 | **PASS** |
| H | T1 PMData eligible targets | `1546` | `1546` | `1546` | paper/audit/missing_data.csv | paper/audit/PMDATA_AUDIT.md §4 | **PASS** |
| H | T1 PMData fold A evaluation windows | `995` | `995` | `995` | paper/audit/missing_data.csv | paper/results/pmdata/results.json results.A-R1.eval_targets | **PASS** |
| H | T1 PMData readiness invalid (R1) = reports of 0 | `71` | `71` | `71` | paper/audit/missing_data.csv | paper/audit/PMDATA_AUDIT.md §3 | **PASS** |
| H | T1 SoccerMon readiness: valid/invalid/item missing/no report | `15061/0/11/8004` | `15061/0/11/8004` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 SoccerMon readiness: classes partition the calendar rows | `23076` | `23076` | `23076` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 PMData readiness: valid/invalid/item missing/no report | `1653/71/0/575` | `1653/71/0/575` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 PMData readiness: classes partition the calendar rows | `2299` | `2299` | `2299` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 SoccerMon fatigue: valid/invalid/item missing/no report | `15056/0/16/8004` | `15056/0/16/8004` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 SoccerMon fatigue: classes partition the calendar rows | `23076` | `23076` | `23076` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 PMData fatigue: valid/invalid/item missing/no report | `1722/2/0/575` | `1722/2/0/575` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 PMData fatigue: classes partition the calendar rows | `2299` | `2299` | `2299` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 SoccerMon sleep_duration: valid/invalid/item missing/no report | `15048/0/24/8004` | `15048/0/24/8004` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 SoccerMon sleep_duration: classes partition the calendar rows | `23076` | `23076` | `23076` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 PMData sleep_duration: valid/invalid/item missing/no report | `1724/0/0/575` | `1724/0/0/575` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 PMData sleep_duration: classes partition the calendar rows | `2299` | `2299` | `2299` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 SoccerMon sleep_quality: valid/invalid/item missing/no report | `15058/0/14/8004` | `15058/0/14/8004` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 SoccerMon sleep_quality: classes partition the calendar rows | `23076` | `23076` | `23076` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 PMData sleep_quality: valid/invalid/item missing/no report | `1722/2/0/575` | `1722/2/0/575` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 PMData sleep_quality: classes partition the calendar rows | `2299` | `2299` | `2299` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 SoccerMon stress: valid/invalid/item missing/no report | `15061/0/11/8004` | `15061/0/11/8004` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 SoccerMon stress: classes partition the calendar rows | `23076` | `23076` | `23076` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 PMData stress: valid/invalid/item missing/no report | `1721/3/0/575` | `1721/3/0/575` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 PMData stress: classes partition the calendar rows | `2299` | `2299` | `2299` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 SoccerMon soreness: valid/invalid/item missing/no report | `15063/0/9/8004` | `15063/0/9/8004` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 SoccerMon soreness: classes partition the calendar rows | `23076` | `23076` | `23076` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 PMData soreness: valid/invalid/item missing/no report | `1722/2/0/575` | `1722/2/0/575` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 PMData soreness: classes partition the calendar rows | `2299` | `2299` | `2299` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 SoccerMon mood: valid/invalid/item missing/no report | `15063/0/9/8004` | `15063/0/9/8004` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 SoccerMon mood: classes partition the calendar rows | `23076` | `23076` | `23076` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
| H | T1 PMData mood: valid/invalid/item missing/no report | `1721/3/0/575` | `1721/3/0/575` | `` | paper/audit/missing_data.csv |  | **PASS** |
| H | T1 PMData mood: classes partition the calendar rows | `2299` | `2299` | `2299` | paper/audit/missing_data.csv | no report = rows - report days | **PASS** |
