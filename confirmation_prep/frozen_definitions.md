# Frozen definitions (verbatim)

Generated 2026-10-10T09:03:50.543319+00:00 by confirmation_prep/extract_definitions.py (read-only). Every code block is an exact, unedited line range of the frozen file named above it. Line numbers are 1-based and inclusive. Text outside code blocks is commentary, not a paraphrase used in place of the code.

## a. Historical primary-history wellness eligibility rule (H=7 windows)

A window exists for target day D of athlete a when ALL of the following hold (quoted below): (1) D has a complete seven-variable wellness report (`wellness_complete`); (2) D has at least H=7 preceding rows in the athlete's calendar, which starts at the athlete's first evidence date (`candidates >= H`), so D-7..D-1 are exactly the seven preceding calendar days; (3) the development windows are restricted to `cohort_inclusive`, i.e. `n_wellness_days > 0`: at least ONE of D-7..D-1 has at least one usable wellness variable (`wellness_observed` = any of the seven `obs_*` masks). Nothing is required of training history (training-present is a reporting cohort only). The split label comes from the target date with a 7-day purge at the start of validation/test. Stage-2 reads exactly these frozen manifests (11,775 train / 2,607 validation windows) and re-checks that the history is the seven causal calendar days.

`synth/synth_v0/calendar_pipeline.py:204-235` (sha256 `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411`)

```python
 204  def build_window_manifest(day: pd.DataFrame, cfg: CalendarConfig) -> pd.DataFrame:
 205      """All complete-target H-position windows, with two explicit cohort flags."""
 206      validate_calendar_days(day)
 207      H = cfg.history_days
 208      hist, target = [], []
 209      for _, group in day.groupby("athlete_id", sort=False):
 210          ids = group.day_index.to_numpy()
 211          candidates = np.flatnonzero(group.wellness_complete.to_numpy())
 212          candidates = candidates[candidates >= H]
 213          if len(candidates):
 214              hist.append(ids[candidates[:, None] + np.arange(-H, 0)[None, :]])
 215              target.append(ids[candidates])
 216      h = np.concatenate(hist) if hist else np.empty((0, H), dtype="int64")
 217      t = np.concatenate(target) if target else np.empty(0, dtype="int64")
 218      windows = day.iloc[t][["athlete_id", "team", "date"]].reset_index(drop=True).rename(columns={"date": "target_date"})
 219      windows["target_day_index"] = t
 220      windows["window_id"] = [f"{aid}|{date:%Y-%m-%d}|H{H}" for aid, date in zip(windows.athlete_id, windows.target_date)]
 221      windows["history_start"] = day.date.to_numpy()[h[:, 0]]
 222      windows["history_end"] = day.date.to_numpy()[h[:, -1]]
 223      for i in range(H):
 224          windows[f"history_{i+1:02d}_day_index"] = h[:, i]
 225          windows[f"history_{i+1:02d}_date"] = day.date.to_numpy()[h[:, i]]
 226      windows["n_training_days"] = day.training_observed.to_numpy()[h].sum(axis=1)
 227      windows["n_wellness_days"] = day.wellness_observed.to_numpy()[h].sum(axis=1)
 228      windows["n_complete_wellness_days"] = day.wellness_complete.to_numpy()[h].sum(axis=1)
 229      windows["n_empty_days"] = day.both_missing.to_numpy()[h].sum(axis=1)
 230      windows["cohort_inclusive"] = windows.n_wellness_days.gt(0)
 231      windows["cohort_training_present"] = windows.cohort_inclusive & windows.n_training_days.gt(0)
 232      windows["cohort_no_training_history"] = windows.cohort_inclusive & windows.n_training_days.eq(0)
 233      windows["split"] = assign_calendar_split(windows.target_date, cfg)
 234      validate_window_manifest(day, windows, cfg)
 235      return windows
```

`synth/synth_v0/calendar_pipeline.py:128-135` (sha256 `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411`)

```python
 128      day["source_record_count"] = day.source_record_count.fillna(0).astype("int32")
 129      day["training_observed"] = day.source_record_count.gt(0)
 130      for c in [*TRAINING_MASKS, "zero_duration_day", "wellness_reported"]:
 131          day[c] = day[c].fillna(False).astype(bool)
 132      for v in WELLNESS:
 133          day[f"obs_{v}"] = day[v].notna()
 134      day["wellness_observed"] = day[WELLNESS_MASKS].any(axis=1)
 135      day["wellness_complete"] = day[WELLNESS_MASKS].all(axis=1)
```

`synth/synth_v0/calendar_pipeline.py:193-201` (sha256 `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411`)

```python
 193  def assign_calendar_split(dates: pd.Series, cfg: CalendarConfig) -> np.ndarray:
 194      dates = pd.to_datetime(dates)
 195      result = np.full(len(dates), "out", dtype=object)
 196      result[dates.between(cfg.train_start, cfg.train_end).to_numpy()] = "train"
 197      for split, start, end in [("val", cfg.val_start, cfg.val_end), ("test", cfg.test_start, cfg.test_end)]:
 198          in_range = dates.between(start, end).to_numpy()
 199          result[in_range] = split
 200          result[in_range & (dates < _iso_day(start) + pd.Timedelta(days=cfg.purge)).to_numpy()] = "purged"
 201      return result
```

`synth/synth_v0/calendar_pipeline.py:260-264` (sha256 `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411`)

```python
 260      expected = target_dates[:, None] + np.arange(-H, 0).astype("timedelta64[D]")[None, :]
 261      if not np.array_equal(dates[h], expected) or not np.array_equal(dates[t], target_dates):
 262          raise ValueError("History is not the exact preceding H calendar dates")
 263      if not np.all(day.wellness_complete.to_numpy()[t]):
 264          raise ValueError("Incomplete future wellness cannot be a V0 target")
```

`synth/run_calendar_baselines.py:85-92` (sha256 `d54c741a7ba785b57f4ebf372fd3b8cfe75fe728b99f6a0fb2e703c0bd430284`)

```python
  85      train_selection = manifest.cohort_inclusive & manifest.split.eq("train")
  86      val_selection = manifest.cohort_inclusive & manifest.split.eq("val")
  87      if not train_selection.any() or not val_selection.any():
  88          raise ValueError("Protocol has no inclusive training or validation windows")
  89      scaler = DayStandardizer.fit(day, cfg, fold)
  90      means = MeanReference.fit(day, cfg, fold)
  91      train = gather_windows(day, gather_manifest.loc[train_selection], scaler, cfg)
  92      val = gather_windows(day, gather_manifest.loc[val_selection], scaler, cfg)
```

`synth/synth_v1/stage2/data.py:39-42` (sha256 `84d7ecb3b0fe3f2def29f43283b6f282cffb136974d51187ed53dfb16e189774`)

```python
  39      dates = windows.target_date.astype('datetime64[D]')
  40      for i in range(1,8):
  41          observed = pd.to_datetime(manifest[f'history_{i:02d}_date']).to_numpy('datetime64[D]')
  42          require(np.array_equal(observed,dates-np.timedelta64(8-i,'D')), 'History is not seven causal calendar days')
```

`synth/synth_v1/stage2/data.py:46-60` (sha256 `84d7ecb3b0fe3f2def29f43283b6f282cffb136974d51187ed53dfb16e189774`)

```python
  46  def load_development():
  47      scaler = DayStandardizer.from_dict(json.loads((JEPA_ROOT/'normalization.json').read_text()))
  48      require(scaler.provenance['unique_calendar_rows'] == 18613 and len(scaler.provenance['fit_athlete_ids']) == 46 and
  49              scaler.provenance['permitted_date_range'] == ['2020-01-01','2021-06-30'] and scaler.provenance['fold'] is None,
  50              'Normalization fitting population changed')
  51      result = {}
  52      for split,n,a in [('train',11775,45),('validation',2607,47)]:
  53          manifest = pd.read_csv(JEPA_ROOT/f'{split}_window_manifest.csv')
  54          with np.load(BASELINE_ROOT/f'{split}_tensors.npz',allow_pickle=False) as z:
  55              windows = CalendarWindows(**{k:z[k].copy() for k in CalendarWindows.__dataclass_fields__})
  56          validate_pack(windows,manifest,scaler,split)
  57          require(len(manifest) == n and len(np.unique(windows.athlete_id)) == a, 'Development population mismatch')
  58          result[split] = (windows,manifest)
  59      require(not set(result['train'][0].window_id)&set(result['validation'][0].window_id),'Split overlap')
  60      return result,scaler
```

## b. Metadata builder: training_seen, wellness_seen, bounded gaps, G_cap, start of history

G_cap = `days_since_cap` = **28** days. For each modality m, `last` is the most recent date at or before day t (inclusive of t itself) on which m was observed, forward-filled within athlete. `m_seen = last.notna()`. The gap is `t - last` in days, so it is **0 on a day with an observation of m**; when m has never been observed the gap is NaN and is filled with G_cap, then clipped to G_cap. The model input is `bounded_log_gap_m = log1p(min(gap, 28)) / log1p(28)` in [0, 1]. Start of history: each athlete's calendar starts at the first evidence date (first session record OR first non-blank wellness report, whichever modality comes first) and runs to the export end. Before the first observation of a modality, `m_seen = False` and the bounded gap is 1.0 (gap = 28). Note for the package's run-in rule A: the frozen code uses L <= t (same-day observation gives gap 0), not L < t.

`synth/synth_v0/calendar_pipeline.py:31-41` (sha256 `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411`)

```python
  31  @dataclass(frozen=True)
  32  class CalendarConfig:
  33      history_days: int = 7
  34      train_start: str = "2020-01-01"
  35      train_end: str = "2021-06-30"
  36      val_start: str = "2021-07-01"
  37      val_end: str = "2021-09-30"
  38      test_start: str = "2021-10-01"
  39      test_end: str = "2021-12-31"
  40      purge_days: int | None = None  # defaults to H, never an independent stale7
  41      days_since_cap: int = 28
```

`synth/synth_v0/calendar_pipeline.py:67-72` (sha256 `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411`)

```python
  67  def _report_gap(day, observed, cap):
  68      last = day["date"].where(observed).groupby(day.athlete_id, sort=False).ffill()
  69      seen = last.notna()
  70      gap = (day.date - last).dt.days
  71      capped = gap.fillna(cap).clip(upper=cap).astype("int32")
  72      return seen, gap, capped, np.log1p(capped) / np.log1p(cap)
```

`synth/synth_v0/calendar_pipeline.py:115-122` (sha256 `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411`)

```python
 115      evidence = pd.concat([s[keys], w.loc[w.wellness_reported, keys]], ignore_index=True)
 116      starts = evidence.groupby("athlete_id").date.min()
 117      pieces = []
 118      for aid in sorted(starts.index):
 119          pieces.append(pd.DataFrame({"athlete_id": aid, "date": pd.date_range(starts[aid], source.export_dates.max())}))
 120      if not pieces:
 121          raise ValueError("No observed session/wellness reports in export")
 122      day = pd.concat(pieces, ignore_index=True)
```

`synth/synth_v0/calendar_pipeline.py:128-142` (sha256 `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411`)

```python
 128      day["source_record_count"] = day.source_record_count.fillna(0).astype("int32")
 129      day["training_observed"] = day.source_record_count.gt(0)
 130      for c in [*TRAINING_MASKS, "zero_duration_day", "wellness_reported"]:
 131          day[c] = day[c].fillna(False).astype(bool)
 132      for v in WELLNESS:
 133          day[f"obs_{v}"] = day[v].notna()
 134      day["wellness_observed"] = day[WELLNESS_MASKS].any(axis=1)
 135      day["wellness_complete"] = day[WELLNESS_MASKS].all(axis=1)
 136      for modality, flag in [("training", day.training_observed), ("wellness", day.wellness_observed)]:
 137          seen, uncapped, capped, bounded = _report_gap(day, flag, cfg.days_since_cap)
 138          day[f"{modality}_seen"] = seen
 139          day[f"days_since_{modality}_uncapped"] = uncapped
 140          day[f"days_since_{modality}"] = capped
 141          day[f"bounded_log_gap_{modality}"] = bounded
 142      day["both_missing"] = ~day.training_observed & ~day.wellness_observed
```

`synth/synth_v0/soccermon.py:25-34` (sha256 `334be9cfccc65d87de049d9f553725fb97f5e53af2271c9b6de809413213e699`)

```python
  25  POLICIES = {
  26      "training_source": "session.json; supplied daily_load is QA only",
  27      "duplicates": "retain identical session tuples; reject duplicate source keys",
  28      "missing_training": "unknown exposure, never inferred rest",
  29      "session_zeros": "retain explicit zero duration/RPE, count in QA",
  30      "wellness_zeros": "sleep hours zero valid; ordinal zero quarantined",
  31      "invalid_values": "preserve raw cell in quarantine; value unavailable to model",
  32      "first_evidence": "first session record or nonblank wellness report",
  33      "report_gaps": "most recent usable report at or before day; capped 28",
  34  }
```

`synth/synth_v0/calendar_features.py:96-104` (sha256 `55dab319d0f779e41650c850dc1c28f695d60d1146a87d14caa750b3a787d0e6`)

```python
  96          z = np.where(valid, (x - self.mean) / self.scale, 0.)
  97          training = np.concatenate([z[:, :3], valid[:, :3]], axis=1)
  98          wellness = np.concatenate([z[:, 3:], valid[:, 3:]], axis=1)
  99          metadata = rows[METADATA].to_numpy(float)
 100          if not np.isfinite(metadata).all() or not np.isin(metadata[:, :4], [0, 1]).all():
 101              raise ValueError("Reporting flags must be binary and metadata finite")
 102          if ((metadata[:, 4:] < 0) | (metadata[:, 4:] > 1)).any():
 103              raise ValueError("Gap metadata outside its fixed bounded transform")
 104          return training, wellness, metadata
```

## c. Persistence baseline and its no-observation fallback

Per variable, persistence predicts the LAST OBSERVED raw value of that variable inside the H7 history D-7..D-1 (most recent day first). If the variable has no observation in D-7..D-1, it predicts the athlete's training-period mean of that variable (`own`), and if the athlete has no training-period mean (absent from the fit rows), the training-period population mean. The athlete and population means come from `MeanReference.fit` on calendar rows with date in 2020-01-01..2021-06-30.

`synth/synth_v0/calendar_baselines.py:26-52` (sha256 `0d43158df27f66319d701464dcad527a602aa4c63f4f779a3a80f6399dda6845`)

```python
  26  @dataclass
  27  class MeanReference:
  28      athlete_means: object
  29      population_mean: np.ndarray
  30      fit_ids: set
  31  
  32      @classmethod
  33      def fit(cls, day, cfg, fold=None):
  34          observed = day.loc[training_day_mask(day, cfg, fold)]
  35          pop = observed[WELLNESS].mean().to_numpy(float)
  36          if not np.isfinite(pop).all():
  37              raise ValueError("Missing training population mean")
  38          return cls(observed.groupby("athlete_id")[WELLNESS].mean(), pop, set(observed.athlete_id))
  39  
  40      def predict(self, ids):
  41          own = self.athlete_means.reindex(ids).to_numpy(float)
  42          return np.where(np.isnan(own), self.population_mean[None, :], own)
  43  
  44  
  45  def last_observed(history):
  46      last = np.full((len(history), 7), np.nan)
  47      gap = np.full_like(last, np.nan)
  48      for offset in range(1, history.shape[1] + 1):
  49          observed = np.isnan(last) & np.isfinite(history[:, -offset])
  50          last[observed] = history[:, -offset][observed]
  51          gap[observed] = offset
  52      return last, gap
```

`synth/synth_v0/calendar_baselines.py:55-61` (sha256 `0d43158df27f66319d701464dcad527a602aa4c63f4f779a3a80f6399dda6845`)

```python
  55  def history_predictions(windows, means):
  56      if windows.history_raw.shape[1] != 7:
  57          raise ValueError("Named rolling references require the frozen full H7 history")
  58      own = means.predict(windows.athlete_id)
  59      last, gap = last_observed(windows.history_raw)
  60      filled_last = np.where(np.isnan(last), own, last)
  61      predictions = {"population_mean": np.broadcast_to(means.population_mean, own.shape).copy(),
```

`synth/synth_v0/calendar_pipeline.py:322-327` (sha256 `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411`)

```python
 322  def training_day_mask(day, cfg, fold=None):
 323      """Future scalers must use this unique-day mask, never complete windows."""
 324      mask = day.date.between(cfg.train_start, cfg.train_end)
 325      if fold is not None:
 326          mask &= day.athlete_id.isin(fold["train"])
 327      return mask.to_numpy()
```

## d. 7-day rolling mean and fallback order

Per variable, `rolling_mean_7d` is the mean of the finite raw values in the last k=7 history days (all of D-7..D-1). If the count is 0 it falls back to `filled_last` (the persistence prediction). With k = H = 7, count = 0 implies no observation in the window, so the effective fallback order is: 7-day mean -> athlete training-period mean -> training-period population mean.

`synth/synth_v0/calendar_baselines.py:55-69` (sha256 `0d43158df27f66319d701464dcad527a602aa4c63f4f779a3a80f6399dda6845`)

```python
  55  def history_predictions(windows, means):
  56      if windows.history_raw.shape[1] != 7:
  57          raise ValueError("Named rolling references require the frozen full H7 history")
  58      own = means.predict(windows.athlete_id)
  59      last, gap = last_observed(windows.history_raw)
  60      filled_last = np.where(np.isnan(last), own, last)
  61      predictions = {"population_mean": np.broadcast_to(means.population_mean, own.shape).copy(),
  62                     "athlete_mean": own, "persistence": filled_last}
  63      for k in [3, 7]:
  64          history = windows.history_raw[:, -k:]
  65          count = np.isfinite(history).sum(1)
  66          average = np.divide(np.nansum(history, axis=1), count,
  67                              out=np.full_like(own, np.nan), where=count > 0)
  68          predictions[f"rolling_mean_{k}d"] = np.where(np.isnan(average), filled_last, average)
  69      return predictions, gap
```

## e. Event date vs availability/submission timestamp

Windows and inputs are built by **EVENT DATE** only. Wellness dates are the row dates of the wide CSV matrices (DD.MM.YYYY); session dates are the `date` field of each session.json record, whose schema is exactly {date, duration, rpe, srpe}. No submission/availability timestamp is read anywhere in the adapter, and history rows are selected purely as the seven calendar dates preceding D.

`synth/synth_v0/soccermon.py:70-73` (sha256 `334be9cfccc65d87de049d9f553725fb97f5e53af2271c9b6de809413213e699`)

```python
  70  def _source_date(value: str) -> pd.Timestamp:
  71      if not isinstance(value, str) or not re.fullmatch(r"\d{2}\.\d{2}\.\d{4}", value):
  72          raise ValueError(f"Expected DD.MM.YYYY source date, got {value!r}")
  73      return pd.to_datetime(value, format="%d.%m.%Y", errors="raise")
```

`synth/synth_v0/soccermon.py:89-95` (sha256 `334be9cfccc65d87de049d9f553725fb97f5e53af2271c9b6de809413213e699`)

```python
  89      dates = pd.DatetimeIndex([_source_date(row[0]) for row in body])
  90      if dates.has_duplicates:
  91          raise ValueError(f"Duplicate date rows in {path}")
  92      frame = pd.DataFrame([row[1:] for row in body], index=dates, columns=ids)
  93      frame = frame.sort_index().sort_index(axis=1)
  94      if not frame.index.equals(pd.date_range(frame.index.min(), frame.index.max())):
  95          raise ValueError(f"Missing calendar date rows in {path}; use blank cells instead")
```

`synth/synth_v0/soccermon.py:145-159` (sha256 `334be9cfccc65d87de049d9f553725fb97f5e53af2271c9b6de809413213e699`)

```python
 145          for record_number, item in enumerate(parsed[aid]):
 146              if not isinstance(item, dict) or set(item) != {"date", "duration", "rpe", "srpe"}:
 147                  raise ValueError(f"Unsupported session schema for {aid}, record {record_number}")
 148              day = _source_date(item["date"])
 149              if day not in date_set:
 150                  raise ValueError(f"Session date outside export calendar: {aid}, {day}")
 151              context = {"source": "training-load/session.json", "athlete_id": aid,
 152                         "date": day.strftime("%Y-%m-%d"), "source_record": record_number}
 153              duration = _value(item["duration"], "duration_min", 0, 600, quarantine, context)
 154              rpe = _value(item["rpe"], "rpe", 0, 10, quarantine, context)
 155              srpe = _value(item["srpe"], "supplied_srpe", 0, float("inf"), quarantine, context)
 156              records.append({"athlete_id": aid, "date": day, "source_record": record_number,
 157                              "duration_min": duration, "rpe": rpe, "supplied_srpe": srpe,
 158                              "duration_valid": bool(np.isfinite(duration)),
 159                              "rpe_valid": bool(np.isfinite(rpe))})
```

`synth/synth_v0/soccermon.py:167-180` (sha256 `334be9cfccc65d87de049d9f553725fb97f5e53af2271c9b6de809413213e699`)

```python
 167      grid = pd.MultiIndex.from_product([ids, dates], names=["athlete_id", "date"])
 168      wellness = pd.DataFrame(index=grid)
 169      reported = np.zeros(len(grid), dtype=bool)
 170      for v in WELLNESS:
 171          values = []
 172          for (aid, day), raw in zip(grid, matrices[v].T.to_numpy().ravel()):
 173              present = bool(raw.strip())
 174              reported[len(values)] |= present
 175              context = {"source": f"wellness/{v}.csv", "athlete_id": aid,
 176                         "date": day.strftime("%Y-%m-%d"), "source_record": ""}
 177              lo, hi = (0, 24) if v == "sleep_duration" else (1, 10) if v == "readiness" else (1, 5)
 178              values.append(_value(raw, v, lo, hi, quarantine, context, integer=v != "sleep_duration"))
 179          wellness[v] = values
 180      wellness["wellness_reported"] = reported
```

`synth/synth_v0/calendar_pipeline.py:260-262` (sha256 `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411`)

```python
 260      expected = target_dates[:, None] + np.arange(-H, 0).astype("timedelta64[D]")[None, :]
 261      if not np.array_equal(dates[h], expected) or not np.array_equal(dates[t], target_dates):
 262          raise ValueError("History is not the exact preceding H calendar dates")
```

## f. Primary-metric implementation

Aggregation order: per athlete and per variable, mean |prediction - truth| over that athlete's windows -> mean over athletes (equal weight) -> divide by the variable's frozen training SD -> mean over the 7 variables. (Division by a per-variable constant commutes with the athlete mean, so this equals the package's stated order.) Target SDs are `DayStandardizer.wellness_scale` = population SD (ddof=0, NaN-skipping) of each wellness variable over UNIQUE calendar rows with date in 2020-01-01..2021-06-30 (training_day_mask), not over repeated window copies; a constant SD (<1e-6) would be replaced by 1. Stage-2 asserts that the normalizer was fitted on 18,613 unique calendar rows of 46 athletes with permitted range ['2020-01-01','2021-06-30'] and no fold. Yes: SDs were fitted on training-period rows only.

`synth/synth_v0/calendar_metrics.py:19-24` (sha256 `23f20c88e875be6bb34eef9916bf22478d0aa730553766daed1fbfe601dffa4c`)

```python
  19  def athlete_errors(y, pred, ids):
  20      athletes = np.unique(ids)
  21      err = pred - y
  22      mae = np.array([np.abs(err[ids == a]).mean(0) for a in athletes])
  23      rmse = np.array([np.sqrt(np.square(err[ids == a]).mean(0)) for a in athletes])
  24      return athletes, mae, rmse
```

`synth/synth_v0/calendar_metrics.py:27-36` (sha256 `23f20c88e875be6bb34eef9916bf22478d0aa730553766daed1fbfe601dffa4c`)

```python
  27  def level_metrics(y, pred, ids, scale, reference):
  28      if not len(y) or y.shape != pred.shape or y.shape != reference.shape or y.shape[1] != 7:
  29          raise ValueError("Metrics require matching nonempty seven-variable targets")
  30      if not all(np.isfinite(v).all() for v in [y, pred, reference, scale]) or (scale <= 0).any():
  31          raise ValueError("Metrics require finite observations and positive train scales")
  32      athletes, mae_a, rmse_a = athlete_errors(y, pred, ids)
  33      _, ref_mae_a, ref_rmse_a = athlete_errors(y, reference, ids)
  34      mae, rmse = np.abs(pred-y).mean(0), np.sqrt(np.square(pred-y).mean(0))
  35      ref_mae, ref_rmse = np.abs(reference-y).mean(0), np.sqrt(np.square(reference-y).mean(0))
  36      eq_mae, eq_rmse = mae_a.mean(0), rmse_a.mean(0)
```

`synth/synth_v0/calendar_metrics.py:50-54` (sha256 `23f20c88e875be6bb34eef9916bf22478d0aa730553766daed1fbfe601dffa4c`)

```python
  50      allrow = {"variable": "ALL", "windows": len(y), "athletes": len(athletes),
  51                "sample_MAE_raw": np.nan, "sample_RMSE_raw": np.nan,
  52                "equal_athlete_MAE_raw": np.nan, "equal_athlete_RMSE_raw": np.nan,
  53                "sample_MAE_std": (mae/scale).mean(), "sample_RMSE_std": (rmse/scale).mean(),
  54                "equal_athlete_MAE_std": (eq_mae/scale).mean(), "equal_athlete_RMSE_std": (eq_rmse/scale).mean(),
```

`synth/synth_v1/stage1_metrics.py:7-25` (sha256 `16506edc320c39df64c9457d66aebd492613bbb34dd7763032e4d44304c5bea0`)

```python
   7  def athlete_mae(truth, prediction, ids):
   8      truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
   9      ids = np.asarray(ids, str)
  10      if truth.ndim != 2 or truth.shape[1] != 7 or truth.shape != prediction.shape or len(ids) != len(truth) or not len(ids):
  11          raise ValueError("Expected matching nonempty [N,7] forecasts and athlete IDs")
  12      if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
  13          raise ValueError("Nonfinite forecast/label")
  14      athletes, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
  15      sums = np.zeros((len(athletes), 7), dtype=float)
  16      np.add.at(sums, inverse, np.abs(prediction-truth))
  17      return athletes, sums/counts[:, None]
  18  
  19  
  20  def score_matched_forecasts(truth, prediction, ids, scale):
  21      scale = np.asarray(scale, float)
  22      if scale.shape != (7,) or not np.isfinite(scale).all() or (scale <= 0).any():
  23          raise ValueError("Expected seven positive, finite frozen training scales")
  24      _, errors = athlete_mae(truth, prediction, ids)
  25      return float((errors.mean(0)/scale).mean())
```

`synth/synth_v1/stage2/evaluation.py:99-104` (sha256 `5914a87529aadcda25e5fec231dca48770a36dbc69b490426d776fa2b28d0c3e`)

```python
  99          for cohort,take in cohorts.items():
 100              table=level_metrics(windows.y_raw[take],fit['prediction'][take],windows.athlete_id[take],scaler.wellness_scale,references['persistence'][0][take])
 101              for name,value in identity.items():table[name]=value
 102              table['cohort']=cohort;tables.append(table)
 103              if cohort=='inclusive':
 104                  scores.append({**identity,'primary_mae':float(table[table.variable=='ALL'].equal_athlete_MAE_std.iloc[0])})
```

`synth/synth_v0/calendar_features.py:31-46` (sha256 `55dab319d0f779e41650c850dc1c28f695d60d1146a87d14caa750b3a787d0e6`)

```python
  31      def fit(cls, day, cfg, fold=None):
  32          validate_calendar_days(day)
  33          fit = day.loc[training_day_mask(day, cfg, fold)].copy()
  34          if fit.empty:
  35              raise ValueError("No permitted training calendar rows")
  36          x = fit[VALUES].to_numpy(float)
  37          valid = fit[MASKS].to_numpy(bool)
  38          if not np.array_equal(valid, np.isfinite(x)):
  39              raise ValueError("Numeric values must be finite exactly where valid")
  40          counts = valid.sum(0)
  41          if (counts == 0).any():
  42              raise ValueError(f"No training observations for {[VALUES[i] for i in np.flatnonzero(counts == 0)]}")
  43          mean = np.nanmean(x, axis=0)
  44          sd = np.nanstd(x, axis=0, ddof=0)
  45          constant = sd < 1e-6
  46          scale = np.where(constant, 1., sd)
```

`synth/synth_v0/calendar_features.py:58-62` (sha256 `55dab319d0f779e41650c850dc1c28f695d60d1146a87d14caa750b3a787d0e6`)

```python
  58          provenance = {"version": "unique-training-days-v1", "columns": VALUES,
  59                        "ddof": 0, "constant_sd_threshold": 1e-6,
  60                        "unique_calendar_rows": len(fit), "fit_athlete_ids": sorted(fit.athlete_id.unique()),
  61                        "first_fit_date": str(fit.date.min().date()), "last_fit_date": str(fit.date.max().date()),
  62                        "permitted_date_range": [cfg.train_start, cfg.train_end],
```

`synth/synth_v0/calendar_features.py:83-89` (sha256 `55dab319d0f779e41650c850dc1c28f695d60d1146a87d14caa750b3a787d0e6`)

```python
  83      @property
  84      def wellness_mean(self):
  85          return self.mean[3:]
  86  
  87      @property
  88      def wellness_scale(self):
  89          return self.scale[3:]
```

`synth/synth_v0/calendar_pipeline.py:322-327` (sha256 `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411`)

```python
 322  def training_day_mask(day, cfg, fold=None):
 323      """Future scalers must use this unique-day mask, never complete windows."""
 324      mask = day.date.between(cfg.train_start, cfg.train_end)
 325      if fold is not None:
 326          mask &= day.athlete_id.isin(fold["train"])
 327      return mask.to_numpy()
```

`synth/synth_v1/stage2/data.py:47-50` (sha256 `84d7ecb3b0fe3f2def29f43283b6f282cffb136974d51187ed53dfb16e189774`)

```python
  47      scaler = DayStandardizer.from_dict(json.loads((JEPA_ROOT/'normalization.json').read_text()))
  48      require(scaler.provenance['unique_calendar_rows'] == 18613 and len(scaler.provenance['fit_athlete_ids']) == 46 and
  49              scaler.provenance['permitted_date_range'] == ['2020-01-01','2021-06-30'] and scaler.provenance['fold'] is None,
  50              'Normalization fitting population changed')
```

## Feature order (supporting item 8)

Per day: training 6 (3 standardized values + 3 validity masks), wellness 14 (7 standardized values + 7 masks), metadata 6, i.e. 26 inputs per day x 7 days. Missing values are zero AFTER scaling, with the mask kept at 0.

`synth/synth_v0/calendar_pipeline.py:18-22` (sha256 `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411`)

```python
  18  TRAINING_VALUES = ["session_count", "reported_duration_min", "duration_weighted_rpe"]
  19  TRAINING_MASKS = ["session_count_valid", "duration_valid", "rpe_valid"]
  20  WELLNESS_MASKS = [f"obs_{v}" for v in WELLNESS]
  21  METADATA = ["training_observed", "wellness_observed", "training_seen", "wellness_seen",
  22              "bounded_log_gap_training", "bounded_log_gap_wellness"]
```

`synth/synth_v0/supervised_gru.py:41-50` (sha256 `effff2221bb5f7ae9f7efdcd39e3707c52426d255116e3763bd88d71669e4213`)

```python
  41  def prepare_daily_inputs(windows, variant):
  42      if variant not in ["both", "wellness_only"]:
  43          raise ValueError("Only both and strict wellness_only GRU variants are permitted")
  44      x = np.concatenate([windows.training, windows.wellness, windows.metadata], axis=2).astype(np.float32)
  45      if x.shape != (len(windows.window_id), 7, 26) or not np.isfinite(x).all():
  46          raise ValueError("Expected finite H7 daily input [N,7,26]")
  47      if variant == "wellness_only":
  48          x[:, :, :6] = 0.
  49          x[:, :, [20, 22, 24]] = 0.
  50      return x
```

`synth/synth_v0/calendar_features.py:91-98` (sha256 `55dab319d0f779e41650c850dc1c28f695d60d1146a87d14caa750b3a787d0e6`)

```python
  91      def transform_rows(self, rows):
  92          x = rows[VALUES].to_numpy(float)
  93          valid = rows[MASKS].to_numpy(bool)
  94          if not np.array_equal(valid, np.isfinite(x)):
  95              raise ValueError("Invalid numerical/mask alignment")
  96          z = np.where(valid, (x - self.mean) / self.scale, 0.)
  97          training = np.concatenate([z[:, :3], valid[:, :3]], axis=1)
  98          wellness = np.concatenate([z[:, 3:], valid[:, 3:]], axis=1)
```

## Quoted file hashes

| File | SHA-256 |
|---|---|
| `synth/run_calendar_baselines.py` | `d54c741a7ba785b57f4ebf372fd3b8cfe75fe728b99f6a0fb2e703c0bd430284` |
| `synth/synth_v0/calendar_baselines.py` | `0d43158df27f66319d701464dcad527a602aa4c63f4f779a3a80f6399dda6845` |
| `synth/synth_v0/calendar_features.py` | `55dab319d0f779e41650c850dc1c28f695d60d1146a87d14caa750b3a787d0e6` |
| `synth/synth_v0/calendar_metrics.py` | `23f20c88e875be6bb34eef9916bf22478d0aa730553766daed1fbfe601dffa4c` |
| `synth/synth_v0/calendar_pipeline.py` | `7f1c5de40fce7ec01922e62da5e47622bd1280949978f07852d352a9c731d411` |
| `synth/synth_v0/soccermon.py` | `334be9cfccc65d87de049d9f553725fb97f5e53af2271c9b6de809413213e699` |
| `synth/synth_v0/supervised_gru.py` | `effff2221bb5f7ae9f7efdcd39e3707c52426d255116e3763bd88d71669e4213` |
| `synth/synth_v1/stage1_metrics.py` | `16506edc320c39df64c9457d66aebd492613bbb34dd7763032e4d44304c5bea0` |
| `synth/synth_v1/stage2/data.py` | `84d7ecb3b0fe3f2def29f43283b6f282cffb136974d51187ed53dfb16e189774` |
| `synth/synth_v1/stage2/evaluation.py` | `5914a87529aadcda25e5fec231dca48770a36dbc69b490426d776fa2b28d0c3e` |
