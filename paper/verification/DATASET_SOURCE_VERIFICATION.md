# Primary-source verification: SoccerMon and PMData (2026-12-09)

Scope: dataset sources only. The manuscript was not modified, and no experiment was run. Every quotation below comes
from the original publication or the official dataset page or repository, never from a secondary summary. Pages were
read with a web-fetch tool that returns extracted text, so exact wording should be checked once against the source
before it is quoted in the manuscript.

## Sources consulted

| Source | URL / DOI | Access |
|---|---|---|
| PMData paper (MMSys '20) | https://doi.org/10.1145/3339825.3394926 ; author copy https://cms.simula.no/sites/default/files/publications/files/3339825.3394926.pdf | Full text (author PDF from the authors' institution); the ACM page itself failed to load |
| PMData Crossref record | https://api.crossref.org/works/10.1145/3339825.3394926 | Metadata |
| PMData Simula dataset page | https://datasets.simula.no/pmdata/ | Full page (tool gave a stored copy, date unknown) |
| PMData OSF repository | https://osf.io/vx4bk/ (named in the paper) | **Not readable**: page is script-rendered, and the OSF API is blocked to the fetch tool |
| PMData OSF preprint | https://doi.org/10.31219/osf.io/k2apb (linked from Crossref) | **Not readable** (script-rendered) |
| SoccerMon paper (Scientific Data) | https://doi.org/10.1038/s41597-024-03386-x ; PMC11139986 | Full text (PubMed Central) |
| SoccerMon Crossref record | https://api.crossref.org/works/10.1038/s41597-024-03386-x | Metadata |
| SoccerMon Zenodo record | https://doi.org/10.5281/zenodo.10033832 | Landing page (stored copy, 2026-12-05) |
| SoccerMon Simula dataset page | https://datasets.simula.no/soccermon/ | Full page (stored copy, date unknown) |
| Project audits | `synth/docs/DATA_AUDIT.md`, `paper/audit/PMDATA_AUDIT.md` | Internal; used only for observed values |

## 1. PMData

| Item | Verified information | Source and location | Manuscript |
|---|---|---|---|
| Publication | Thambawita V, Hicks SA, Borgli H, et al. (26 authors). "PMData: A Sports Logging Dataset." *Proc. 11th ACM Multimedia Systems Conference (MMSys '20)*, 2020, pp. 231–236. DOI 10.1145/3339825.3394926 | Crossref record; paper p. 1. Crossref lists no correction or retraction. Its only relation is the preprint 10.31219/osf.io/k2apb | Matches references.bib. No change. |
| Participants | 16 persons: "PMData contains data collected from 16 persons: twelve men and three women, in the age range 25–60 years, with an average age of 34 years." | Paper, Section 3 (Dataset Details) | Count (16) and the 12 + 3 discrepancy already stated. Optional: add age range 25–60, mean 34. |
| Discrepancy 16 vs 12 + 3 | The paper's own sentence sums to 15; the sex of one participant is not given. The current Simula page gives a **third** description: "A lifelogging dataset of 12 persons during 3 months". That page cites the February 2020 OSF preprint, which suggests it describes an earlier release. The release used here (downloaded 2026-12-07 from datasets.simula.no) has 16 participant folders (PMDATA_AUDIT.md). | Paper §3; Simula page header | Wording is correct as is. Optional: say the provider's page describes 12 persons over 3 months. **Unresolved:** sex of the 16th participant. The release file `participant-overview.xlsx`, kept locally by the project owner, may record it; check it locally and report the count only. |
| Readiness scale | "readiness (scale 0-10) is an overall subjective measure of how ready you are to exercise, i.e., 0 means not ready at all, and 10 indicates that you cannot feel any better". The Simula page agrees ("0 means not ready at all"). | Paper §3.2 (PMSys); Simula page | Correct ("defines 0 as a valid score (not ready at all)"). No change. |
| Other scales | "Fatigue, sleep quality, soreness, stress, and mood all have a 1-5 scale … Score 3 is normal, and 1-2 are scores below normal, and 4-5 are scores above normal." Sleep length "in hours". | Paper §3.2 | Correct. Our audit found four reports with 0 on a 1–5 item, treated as invalid; this is consistent with the paper. |
| Consent | "All participants have been informed about the collection and publication of the data related to this project and signed a form consenting to this." The Simula page: "each participant has signed a form allowing us to collect and publish the data". | Paper §3; Simula page | Correct. No change. |
| Ethics / NSD | "The Norwegian Centre for Research Data (NSD) has evaluated the project and found it to be in accordance with Norwegian and EU data protection laws." No NSD reference number, no REC approval or exemption, and no other ethics committee is mentioned. | Paper §3 | Correct ("evaluated by the Norwegian Centre for Research Data"). Do not add a reference number or an approval. This is the original investigators' evaluation, not this study's ethics determination. |
| Collection dates | "The reporting period is from the start of November 2019 to the end of March 2020." The Simula page says "during 3 months". | Paper §3; Simula page | Correct (1 Nov 2019–31 Mar 2020; matches our audit). No change. |
| Hosting | "available at the Open Science Framework (OSF) at the following URL: https://osf.io/vx4bk/; or at the Simula datasets site: https://datasets.simula.no/pmdata/." | Paper §3 | Optional: give the OSF URL in Data availability. |
| **Licence** | **Paper:** "The dataset is free to use for research and teaching purposes under the license Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)." **Current Simula page:** "PMData is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) License." **OSF repository:** not readable here. The paper's own copyright block is separate: "© 2020 Copyright held by the owner/author(s)" (ACM personal/classroom-use notice). | Paper §3 and p. 1; Simula page | **Needs revision** (Sections 2.1 and Data availability). See analysis below. |

### Licence analysis (PMData)

- The two authoritative sources disagree. The original publication (2020) states CC BY-NC 4.0. The provider's current
  page states CC BY 4.0, and its date is unknown.
- I found no release-specific licence record. The page shows no version, changelog or date, and the OSF project,
  whose licence field would show the repository's own licence, could not be read. Whether a licence file was inside the
  zip downloaded on 2026-12-07 is not recorded in PMDATA_AUDIT.md.
- So it cannot be shown from here which licence attaches to the copy used. The current page's CC BY 4.0 should not
  be assumed to apply to earlier releases, and the paper's CC BY-NC 4.0 should not be assumed to be current.
- Practical position: this study is non-commercial research, which satisfies both licences. Attribution is given
  under both. No use here depends on which one applies.
- The present wording, "the dataset is distributed under a CC BY-NC 4.0 licence" (Section 2.1, and "under a CC BY-NC
  4.0 licence" in Data availability), states as current fact something the provider's current page contradicts.
  Suggested wording (not applied): "The original publication states that the dataset is free to use for research and
  teaching under CC BY-NC 4.0 [Thambawita2020]; the provider's dataset page currently states CC BY 4.0. This
  non-commercial research complies with both."
- **Provider confirmation:** not required for lawful use, since the stricter terms are met. It is advisable before
  publication if the paper is to name one licence. Ask the dataset contact (via the Simula page) which licence applies
  to the release downloaded on 2026-12-07, and whether a licence file is in the zip. Two local checks are also
  possible: look for a LICENSE or README file in the downloaded zip, and read the OSF project's licence field in a
  browser.

## 2. SoccerMon

| Item | Verified information | Source and location | Manuscript |
|---|---|---|---|
| Publication | Midoglu C, Kjæreng Winther A, Boeker M, et al. (15 authors). "A large-scale multivariate soccer athlete health, performance, and position monitoring dataset." *Scientific Data* 2024;11:553. DOI 10.1038/s41597-024-03386-x. Published 30 May 2024. The article itself is CC BY 4.0. | Crossref record (no update or correction entries); PMC11139986 | Matches references.bib. No change. |
| Dataset record | Zenodo, "SoccerMon: A Large-Scale Multivariate Soccer Athlete Health, Performance, and Position Monitoring Dataset", v1, published 5 September 2022, DOI 10.5281/zenodo.10033832; 8 creators. The paper says "The SoccerMon dataset is available from Zenodo". The Simula page links an OSF repository instead (https://osf.io/uryz9/). | Zenodo landing page; paper, Data Records; Simula page | Optional: cite the Zenodo DOI in Data availability. The OSF copy was not inspected. |
| Participants / population | Subjective reports "from a total of 50 players, with 27 players from Team A and 23 players from Team B"; objective (GPS) reports from 76 players (39 and 37). Two teams "in the Norwegian women's elite soccer league Toppserien". No age or other demographics are reported. | Paper, Data Records (Subjective metrics; Table 4); Background & Summary | Correct (50; 27/23; elite women's teams, Toppserien). No change. |
| Collection period | "over two years (during the 2020 and 2021 seasons)". GPS seasons started in June 2020 and May 2021 (COVID-19). No exact start or end dates are given. Our audit: subjective records from 2020-01-09 to 2021-12-31. | Paper, Methods; Fig. 11 note; DATA_AUDIT.md | Correct ("2020 and 2021 seasons"). No change. |
| Consent | "All players have given their written informed consent to participate, including the open publication of the recorded data." | Paper, Methods | Correct. No change. |
| Data protection | "The study was approved by the Norwegian Privacy Data Protection Authority (reference number: 296155), and exempted from further user consent." | Paper, Methods | Reference 296155 confirmed. The manuscript says "the Norwegian data protection authority". Suggest the source's exact name, "Norwegian Privacy Data Protection Authority", and optionally "exempted from further user consent". **Unresolved:** the paper does not say which Norwegian body this is (for example the Data Protection Authority or the Norwegian Centre for Research Data). Do not substitute another body's name without provider confirmation. |
| Ethics review | "The study was also exempted from approval by the Regional Committee for Medical and Health Research Ethics - South East Norway and the Regional Committee for Medical and Health Research Ethics - Northern Norway, as the collection of the data did not include a bio-bank, medical or health data related to illness, or interfere with the normal operation of the players." No REC reference numbers are given. | Paper, Methods | Correct. These are the original investigators' approvals, not this study's determination; the manuscript already keeps them separate. |
| Licence | Paper: "SoccerMon is open access and licensed under Creative Commons Attribution 4.0 International (CC BY 4.0)." Zenodo: "Creative Commons Attribution 4.0 International". Simula page: "licensed under CC-By Attribution 4.0 International". | Paper, Data Records; Zenodo; Simula page | Consistent across all three. Correct. No change. |
| Questionnaire scales (source-defined) | Text: "Readiness is reported on a scale from 1 to 10, sleep duration in hours and minutes … The remaining metrics [fatigue, mood, sleep quality, soreness, stress] are reported on a scale from 1 to 5." Table 1, however, lists "Stress (1–10)" while listing the other four items as 1–5. RPE is 1–10. | Paper, Methods (Wellness Reports) and Table 1 | Correct: the manuscript notes the table/text conflict. |
| Stress (observed) | Our audit: stress integers 1–5 (n = 16,997, minimum 1, maximum 5, mean 3.202, no zeros). The other four items are also 1–5, readiness 1–10, sleep duration 1–12 h. | DATA_AUDIT.md, "Wellness values, scales and missingness" | Correct: "recorded values lie between 1 and 5 and were analysed on that scale". This is an observed property of the release, not a source definition. The observed values agree with the paper's text and contradict only Table 1. |

### Additional observation (SoccerMon, for awareness)

The paper reports 16,261 training-load reports and 17,002 wellness reports. Our audit counted 16,265 session records
and 17,008 questionnaire days in the release used. The differences are small (4 and 6), and the unit counted may
differ: reports versus athlete-days, with duplicates. If the manuscript quotes the paper's counts anywhere, check
which figure it uses. This was not verified further, as it is outside the requested scope.

## 3. Summary of manuscript changes recommended (none applied)

1. **PMData licence** (Section 2.1 and Data availability): replace the single-licence statement with the
   two-source wording above, or confirm the release licence with the provider first.
2. **SoccerMon data-protection body** (Section 2.1): use the source's name, "Norwegian Privacy Data Protection
   Authority", with reference 296155; optionally add "and exempted from further user consent".
3. Optional: PMData age range (25–60, mean 34); the provider page's "12 persons during 3 months" description; the OSF
   URL https://osf.io/vx4bk/; the SoccerMon Zenodo DOI 10.5281/zenodo.10033832.

## 4. Unresolved questions

- PMData: the licence of the specific release used (provider confirmation, or a licence file in the downloaded zip,
  or the OSF licence field read in a browser).
- PMData: the sex of the 16th participant (possibly in `participant-overview.xlsx`, checked locally).
- PMData: when and why the Simula page changed to "12 persons during 3 months" and CC BY 4.0 (provider).
- SoccerMon: which official body "Norwegian Privacy Data Protection Authority" refers to, for reference 296155
  (provider).
- PMData OSF repository and preprint could not be read here.
