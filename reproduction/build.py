import hashlib
import json
import pathlib
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from source_io import fetch

BASE = 'https://geospatial.sec.usace.army.mil/dls/rest/services/NID/National_Inventory_of_Dams_Public_Service/FeatureServer/0/query'
PAGE_SIZE = 2000
TARGET = 'poor_or_unsatisfactory'
ID_COL = 'nidid'
TIME_COL = 'assessment_date'
TRAIN_END = pd.Timestamp('2024-01-01 00:00:00')
EVAL_END = pd.Timestamp('2025-01-01 00:00:00')
MIN_DATE = pd.Timestamp('1900-01-01 00:00:00')
MAX_DATE = pd.Timestamp('2100-01-01 00:00:00')

FEATURES = [
    'year_completed',
    'age_at_assessment',
    'dam_height_ft',
    'dam_length_ft',
    'nid_height_ft',
    'nid_storage_acre_ft',
    'max_storage_acre_ft',
    'normal_storage_acre_ft',
    'surface_area_acres',
    'drainage_area_sq_mi',
    'primary_dam_type',
    'spillway_type',
    'spillway_width_ft',
    'max_discharge_cfs',
    'hazard_potential',
    'primary_purpose',
    'primary_owner_type',
    'state',
    'primary_source_agency',
    'latitude',
    'longitude',
]

FIELDS = [
    'OBJECTID',
    'NIDID',
    'CONDITION_ASSESSMENT',
    'CONDITION_ASSESS_DATE',
    'IS_ASSOCIATED_STRUCTURE',
    'YEAR_COMPLETED',
    'DAM_HEIGHT',
    'DAM_LENGTH',
    'NID_HEIGHT',
    'NID_STORAGE',
    'MAX_STORAGE',
    'NORMAL_STORAGE',
    'SURFACE_AREA',
    'DRAINAGE_AREA',
    'PRIMARY_DAM_TYPE',
    'SPILLWAY_TYPE',
    'SPILLWAY_WIDTH',
    'MAX_DISCHARGE',
    'HAZARD_POTENTIAL',
    'PRIMARY_PURPOSE',
    'PRIMARY_OWNER_TYPE',
    'STATE',
    'PRIMARY_SOURCE_AGENCY',
    'LATITUDE',
    'LONGITUDE',
]

NUMERIC = {
    'YEAR_COMPLETED': 'year_completed',
    'DAM_HEIGHT': 'dam_height_ft',
    'DAM_LENGTH': 'dam_length_ft',
    'NID_HEIGHT': 'nid_height_ft',
    'NID_STORAGE': 'nid_storage_acre_ft',
    'MAX_STORAGE': 'max_storage_acre_ft',
    'NORMAL_STORAGE': 'normal_storage_acre_ft',
    'SURFACE_AREA': 'surface_area_acres',
    'DRAINAGE_AREA': 'drainage_area_sq_mi',
    'SPILLWAY_WIDTH': 'spillway_width_ft',
    'MAX_DISCHARGE': 'max_discharge_cfs',
    'LATITUDE': 'latitude',
    'LONGITUDE': 'longitude',
}

STRINGS = {
    'NIDID': 'nidid',
    'CONDITION_ASSESSMENT': 'condition_assessment',
    'IS_ASSOCIATED_STRUCTURE': 'is_associated_structure',
    'PRIMARY_DAM_TYPE': 'primary_dam_type',
    'SPILLWAY_TYPE': 'spillway_type',
    'HAZARD_POTENTIAL': 'hazard_potential',
    'PRIMARY_PURPOSE': 'primary_purpose',
    'PRIMARY_OWNER_TYPE': 'primary_owner_type',
    'STATE': 'state',
    'PRIMARY_SOURCE_AGENCY': 'primary_source_agency',
}

CATEGORICAL = [
    'primary_dam_type',
    'spillway_type',
    'hazard_potential',
    'primary_purpose',
    'primary_owner_type',
    'state',
    'primary_source_agency',
]

RATED = {'Satisfactory', 'Fair', 'Poor', 'Unsatisfactory'}
PLACEHOLDERS = {'Not Rated', 'Not Available', 'Not Applicable', 'N/A', 'Unknown'}
MISSING_TOKENS = {'', 'not rated', 'not available', 'not applicable', 'n/a', 'na', 'unknown'}
HAZARD_VALUES = {'High', 'Significant', 'Low', 'Undetermined'}

UNIT_NOTES = [
    ('dam_height_ft', 'NID DAM_HEIGHT records structure height in feet'),
    ('nid_storage_acre_ft', 'NID NID_STORAGE records reservoir storage in acre-feet'),
    ('max_discharge_cfs', 'NID MAX_DISCHARGE records spillway capacity in cubic feet per second'),
    ('surface_area_acres', 'NID SURFACE_AREA records reservoir surface area in acres'),
]


def _query_url(offset=None, count_only=False):
    params = {'where': '1=1', 'f': 'json'}
    if count_only:
        params['returnCountOnly'] = 'true'
    else:
        params['outFields'] = ','.join(FIELDS)
        params['returnGeometry'] = 'false'
        params['resultOffset'] = str(offset)
        params['resultRecordCount'] = str(PAGE_SIZE)
        params['orderByFields'] = 'OBJECTID ASC'
    return BASE + '?' + urlencode(params, safe=',')


def _load(url, cache, name):
    result = fetch(url, cache, name)
    if isinstance(result, (tuple, list)):
        result = result[0]
    path = pathlib.Path(result)
    payload = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(payload, dict) and payload.get('error'):
        raise AssertionError('service error for ' + name + ': ' + json.dumps(payload['error'])[:1500])
    return payload, path


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _add(checks, check, observed, expected, passed, kind=None):
    obs = str(observed)[:2000]
    exp = str(expected)[:1500]
    item = {'check': check, 'observed': obs, 'expected': exp, 'passed': bool(passed)}
    if kind is not None:
        item['kind'] = kind
    checks.append(item)
    if not passed:
        raise AssertionError((check + ': observed ' + obs + '; expected ' + exp)[:4000])


def _flag(value):
    key = str(value).strip().lower()
    if key in ('yes', 'y', 'true', '1'):
        return 'Yes'
    if key in ('no', 'n', 'false', '0'):
        return 'No'
    return ''


def _clean_text(series):
    text = series.fillna('').astype(str).str.strip()
    return text.mask(text.str.lower().isin(MISSING_TOKENS), '')


def build(output: pathlib.Path, cache: pathlib.Path):
    output = pathlib.Path(output)
    cache = pathlib.Path(cache)
    checks = []

    count_payload, _count_path = _load(_query_url(count_only=True), cache, 'nid_count.json')
    _add(checks, 'publisher count response exposes count',
         'keys ' + ','.join(sorted(count_payload.keys())),
         'JSON object with a count property for the whole layer',
         'count' in count_payload)
    expected_count = int(count_payload['count'])
    _add(checks, 'publisher record count positive', expected_count,
         'positive record count for the whole layer', expected_count > 0)

    rows = []
    page_paths = []
    first_payload = None
    first_page_name = None
    offset = 0
    page = 0
    while True:
        name = 'nid_page_%05d.json' % page
        payload, path = _load(_query_url(offset), cache, name)
        page_paths.append(path)
        if first_payload is None:
            first_payload = payload
            first_page_name = name
        feats = payload.get('features') or []
        for feat in feats:
            rows.append(feat.get('attributes') or {})
        if not feats:
            break
        if not bool(payload.get('exceededTransferLimit', False)) and len(feats) < PAGE_SIZE:
            break
        offset += len(feats)
        page += 1
        if page > 1000:
            raise AssertionError('pagination did not terminate after 1000 pages')

    _add(checks, 'paged row count equals count query', len(rows),
         'count of ' + str(expected_count) + ' records for the whole layer',
         len(rows) == expected_count)

    present = [f.get('name') for f in (first_payload or {}).get('fields', []) if isinstance(f, dict)]
    missing = [field for field in FIELDS if field not in present]
    _add(checks, 'requested source fields returned by service',
         'selected archive member ' + str(first_page_name) + '; observed headers ' + ','.join([str(v) for v in present])[:1200] + '; missing names ' + (','.join(missing) if missing else 'none'),
         'expected headers ' + ','.join(FIELDS),
         not missing)

    shas = [_sha256(p) for p in page_paths]
    _add(checks, 'page checksums recorded', str(len(shas)) + ' pages; first ' + (shas[0][:16] if shas else 'none'),
         'one 64-hex SHA-256 digest for each fetched page',
         bool(shas) and all(len(value) == 64 for value in shas))

    raw = pd.DataFrame(rows)
    _add(checks, 'attributes frame built', 'rows ' + str(len(raw)) + '; columns ' + str(len(raw.columns)),
         'at least one row and one attribute column', not raw.empty)

    for source, target in NUMERIC.items():
        raw[target] = pd.to_numeric(raw[source], errors='coerce')
    for source, target in STRINGS.items():
        raw[target] = raw[source].astype('string').str.strip()
    for column in CATEGORICAL:
        raw[column] = _clean_text(raw[column])
    raw['hazard_potential'] = raw['hazard_potential'].astype(str).str.strip().str.title()

    milliseconds = pd.to_numeric(raw['CONDITION_ASSESS_DATE'], errors='coerce')
    parsed = pd.to_datetime(milliseconds, unit='ms', utc=True, errors='coerce').dt.tz_convert(None)
    in_range = parsed.notna() & (parsed >= MIN_DATE) & (parsed <= MAX_DATE)
    raw[TIME_COL] = parsed.where(in_range)
    parsed_total = int(parsed.notna().sum())
    out_of_range = int((parsed.notna() & ~in_range).sum())
    dated = raw[TIME_COL].dropna()
    _add(checks, 'condition assessment dates parsed',
         'parsed_non_null ' + str(parsed_total) + '; usable_in_range ' + str(len(dated)) + '; out_of_range ' + str(out_of_range) + '; min ' + str(dated.min()) + '; max ' + str(dated.max()),
         'epoch milliseconds convert to UTC datetimes dated 1900 through 2100; values outside that range are treated as unusable and left unset rather than compared',
         bool(parsed_total > 0 and len(dated) > 0 and len(dated) >= 0.99 * parsed_total))

    example = raw.loc[dated.index[0]]
    _add(checks, 'epoch millisecond date conversion example',
         'identifier ' + str(example['NIDID']) + ' raw ' + str(example['CONDITION_ASSESS_DATE']) + ' converted ' + str(example[TIME_COL]),
         'esriFieldTypeDate epoch milliseconds converted to a UTC datetime',
         pd.notna(example[TIME_COL]), kind='unit')

    rating_raw = raw['condition_assessment'].fillna('').astype(str).str.strip()
    rating_title = rating_raw.str.title()
    rating_counts = rating_title.value_counts().to_dict()
    observed_ratings = sorted(rating_counts.keys())
    allowed_ratings = RATED | PLACEHOLDERS | {''}
    _add(checks, 'condition rating vocabulary',
         'observed tokens and counts ' + json.dumps({k: int(v) for k, v in sorted(rating_counts.items())}, sort_keys=True)[:1200],
         'each observed token is one of the four rated values, a non-substantive placeholder the service emits for an unrated dam (Not Rated, Not Available), or blank',
         set(observed_ratings).issubset(allowed_ratings))

    raw['rating_norm'] = rating_title.mask(rating_title.str.lower().isin(MISSING_TOKENS), '')

    assoc_raw = raw['is_associated_structure'].fillna('').astype(str).str.strip()
    raw['assoc_norm'] = assoc_raw.map(_flag)
    assoc_tokens = sorted({value for value in assoc_raw if value})
    assoc_unmapped = [token for token in assoc_tokens if _flag(token) == '' and token.lower() not in MISSING_TOKENS]
    observed_assoc = sorted({value for value in raw['assoc_norm'] if value})
    _add(checks, 'associated structure flag vocabulary',
         'observed tokens ' + ','.join(assoc_tokens)[:600] + '; normalized values ' + ','.join(observed_assoc) + '; unmapped tokens ' + (','.join(assoc_unmapped) if assoc_unmapped else 'none'),
         'raw tokens map to Yes or No, with 1, 0, true and false accepted and recognized placeholder tokens treated as missing',
         not assoc_unmapped and set(observed_assoc).issubset({'Yes', 'No'}))

    hazard_observed = sorted({value for value in raw['hazard_potential'] if value})
    _add(checks, 'hazard potential vocabulary',
         'observed ' + ','.join(hazard_observed),
         'subset of ' + ','.join(sorted(HAZARD_VALUES)),
         set(hazard_observed).issubset(HAZARD_VALUES))

    raw[TARGET] = np.where(
        raw['rating_norm'].isin(['Poor', 'Unsatisfactory']), 1,
        np.where(raw['rating_norm'].isin(['Fair', 'Satisfactory']), 0, -1),
    ).astype(int)

    not_rated = int((rating_title == 'Not Rated').sum())
    placeholders = int((rating_title == 'Not Available').sum())
    blanks = int((rating_title == '').sum())
    unrated_mask = raw['rating_norm'] == ''
    undated_rated = int(((raw[TARGET].isin([0, 1])) & raw[TIME_COL].isna()).sum())
    _add(checks, 'unrated, placeholder and undated records counted and excluded',
         'not_rated ' + str(not_rated) + '; placeholder_not_available ' + str(placeholders) + '; blank ' + str(blanks) + '; total_unrated ' + str(int(unrated_mask.sum())) + '; rated_without_date ' + str(undated_rated),
         'Not Rated, the service placeholder Not Available and blank ratings stay unlabelled, and rated records without an assessment date cannot be placed in a split',
         bool((raw.loc[unrated_mask, TARGET] == -1).all() and (not_rated + placeholders + blanks) > 0))

    raw['assessment_year'] = raw[TIME_COL].dt.year
    raw['age_at_assessment'] = raw['assessment_year'] - raw['year_completed']

    eligible = (
        raw['assoc_norm'].eq('No')
        & raw[TARGET].isin([0, 1])
        & raw[TIME_COL].notna()
        & raw[ID_COL].notna()
        & raw[ID_COL].ne('')
        & (raw['year_completed'] >= 1800)
        & (raw['year_completed'] <= raw['assessment_year'])
        & (raw['dam_height_ft'] > 0)
        & (raw['nid_storage_acre_ft'] > 0)
    )
    df = raw.loc[eligible].copy()
    _add(checks, 'population filter applied',
         'kept ' + str(len(df)) + '; download ' + str(len(raw)) + '; dropped ' + str(len(raw) - len(df)),
         'main dams only, one of the four rated values, a dated assessment, completion year 1800 through the assessment year, height above zero, storage above zero',
         len(df) > 0)

    invariants = bool(
        df['assoc_norm'].eq('No').all()
        and df[TARGET].isin([0, 1]).all()
        and df[TIME_COL].notna().all()
        and (df['year_completed'] >= 1800).all()
        and (df['age_at_assessment'] >= 0).all()
        and (df['dam_height_ft'] > 0).all()
        and (df['nid_storage_acre_ft'] > 0).all()
    )
    _add(checks, 'shipped rows satisfy the population rules',
         'rows ' + str(len(df)) + '; min_completed ' + str(df['year_completed'].min()) + '; max_age ' + str(df['age_at_assessment'].max()) + '; min_height ' + str(df['dam_height_ft'].min()) + '; min_storage ' + str(df['nid_storage_acre_ft'].min()),
         'every retained row is a rated main dam with completion year at or before the assessment year and positive height and storage',
         invariants)

    positives = int((df[TARGET] == 1).sum())
    negatives = int((df[TARGET] == 0).sum())
    _add(checks, 'binary label distribution',
         'positives ' + str(positives) + '; negatives ' + str(negatives),
         'Poor or Unsatisfactory mapped to 1, Fair or Satisfactory mapped to 0, Not Rated, Not Available and blank excluded',
         positives > 0 and negatives > 0 and set(df[TARGET].unique().tolist()) == {0, 1})

    dup_before = int(df[ID_COL].duplicated().sum())
    if dup_before:
        sort_cols = [ID_COL, TIME_COL]
        ascending = [True, False]
        if 'OBJECTID' in df.columns:
            sort_cols.append('OBJECTID')
            ascending.append(False)
        df = df.sort_values(sort_cols, ascending=ascending, kind='mergesort')
        df = df.drop_duplicates(subset=[ID_COL], keep='first')
    dup_after = int(df[ID_COL].duplicated().sum())
    _add(checks, 'one retained row per main dam identifier',
         'duplicates_before ' + str(dup_before) + '; duplicates_after ' + str(dup_after) + '; retained ' + str(len(df)),
         'at most one retained row per NIDID; if the snapshot repeats a dam the latest assessment is retained',
         dup_after == 0 and len(df) > 0)

    df = df.sort_values([TIME_COL, ID_COL], kind='mergesort').reset_index(drop=True)
    train = df[df[TIME_COL] < TRAIN_END].copy()
    eval_df = df[(df[TIME_COL] >= TRAIN_END) & (df[TIME_COL] < EVAL_END)].copy()
    holdout = df[df[TIME_COL] >= EVAL_END].copy()

    for name, part in [('train', train), ('eval', eval_df), ('holdout', holdout)]:
        part_positive = int((part[TARGET] == 1).sum())
        part_negative = int((part[TARGET] == 0).sum())
        _add(checks, name + ' split nonempty', len(part), 'at least one row', len(part) > 0)
        _add(checks, name + ' split has both classes',
             'positives ' + str(part_positive) + '; negatives ' + str(part_negative),
             'both target classes present in the split', part_positive > 0 and part_negative > 0)

    _add(checks, 'chronological split boundaries',
         'train_max ' + str(train[TIME_COL].max()) + '; eval_min ' + str(eval_df[TIME_COL].min()) + '; eval_max ' + str(eval_df[TIME_COL].max()) + '; holdout_min ' + str(holdout[TIME_COL].min()),
         'train before 2024-01-01, eval from 2024-01-01 up to 2025-01-01, holdout from 2025-01-01',
         train[TIME_COL].max() < TRAIN_END and eval_df[TIME_COL].min() >= TRAIN_END and eval_df[TIME_COL].max() < EVAL_END and holdout[TIME_COL].min() >= EVAL_END)

    train_ids = set(train[ID_COL])
    eval_ids = set(eval_df[ID_COL])
    holdout_ids = set(holdout[ID_COL])
    overlap = len(train_ids & eval_ids) + len(train_ids & holdout_ids) + len(eval_ids & holdout_ids)
    _add(checks, 'identifier sets disjoint across splits',
         'train ' + str(len(train_ids)) + '; eval ' + str(len(eval_ids)) + '; holdout ' + str(len(holdout_ids)) + '; overlaps ' + str(overlap),
         'no NIDID appears in more than one split', overlap == 0)

    _add(checks, 'all eligible rows placed in one split',
         len(train) + len(eval_df) + len(holdout),
         'equals the eligible population of ' + str(len(df)),
         len(train) + len(eval_df) + len(holdout) == len(df))

    out_cols = [ID_COL, TIME_COL] + FEATURES + [TARGET]
    forbidden = {'condition_assessment', 'CONDITION_ASSESSMENT', 'CONDITION_ASSESS_DATE', 'assessment_year', 'rating_norm', 'ASSOC_NORM', 'OPERATIONAL_STATUS', 'LAST_INSPECTION_DATE', 'DATA_UPDATED', 'YEARS_MODIFIED'}
    leak = [column for column in out_cols if column in forbidden]
    _add(checks, 'label and post-assessment columns kept out of shipped columns',
         'leaked ' + (','.join(leak) if leak else 'none'),
         'no label column, no raw assessment date and no post-assessment field among shipped columns',
         not leak)

    def _unit_row(column):
        for frame in (train, raw):
            series = frame[column].dropna()
            if not series.empty:
                return frame, series
        return None, None

    for column, note in UNIT_NOTES:
        frame, series = _unit_row(column)
        if series is None:
            _add(checks, column + ' unit and frame',
                 'no non-null value anywhere in the download',
                 note, False, kind='unit')
        else:
            value = float(series.iloc[0])
            identifier = str(frame.loc[series.index[0], ID_COL])
            negatives = int((series < 0).sum())
            _add(checks, column + ' unit and frame',
                 'exemplar dam ' + identifier + ' value ' + str(value) + '; negative values ' + str(negatives) + '; non_null ' + str(len(series)) + '; median ' + str(float(series.median())),
                 note + '; observed magnitudes are finite and non-negative, which is what the documented unit implies',
                 bool(np.isfinite(value) and value >= 0), kind='unit')

    non_null = {column: int(raw[column].notna().sum()) for column in FEATURES}
    empty = [column for column in FEATURES if non_null[column] == 0]
    _add(checks, 'declared feature columns parsed with observed non-null values',
         'non_null_counts ' + json.dumps(non_null, sort_keys=True)[:1500] + '; empty names ' + (','.join(empty) if empty else 'none'),
         'every declared feature name is present in the parsed frame and carries at least one non-null value in the download; missing values stay missing',
         all(column in raw.columns for column in FEATURES) and not empty)

    coverage = {column: float(train[column].notna().mean()) for column in FEATURES}
    weakest = min(coverage, key=coverage.get)
    _add(checks, 'training coverage of declared feature columns',
         'columns ' + str(len(FEATURES)) + '; weakest ' + weakest + ' share ' + ('%.3f' % coverage[weakest]) + '; strongest_share ' + ('%.3f' % max(coverage.values())),
         'all declared feature names present in the built rows; coverage reported and missing values left missing',
         all(column in train.columns for column in FEATURES))

    def _finalize(part):
        out = part[out_cols].copy()
        out[TIME_COL] = out[TIME_COL].dt.strftime('%Y-%m-%dT%H:%M:%S.%f').str[:-3]
        return out

    out_map = {'train': _finalize(train), 'eval': _finalize(eval_df), 'holdout': _finalize(holdout)}

    public = output / 'public'
    private = output / 'private'
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    paths = {
        'train': public / 'train.csv',
        'eval': public / 'eval.csv',
        'holdout': private / 'holdout.csv',
    }
    out_map['train'].to_csv(paths['train'], index=False)
    out_map['eval'].to_csv(paths['eval'], index=False)
    out_map['holdout'].to_csv(paths['holdout'], index=False)

    for name in ['train', 'eval', 'holdout']:
        path = paths[name]
        _add(checks, name + ' csv written', str(path), 'file exists at the declared location', path.exists())
        header = list(pd.read_csv(path, nrows=0).columns)
        _add(checks, name + ' csv header',
             'observed_columns ' + ','.join(header),
             'expected_columns ' + ','.join(out_cols),
             header == out_cols)
        back = pd.read_csv(path, dtype={ID_COL: 'string'})
        _add(checks, name + ' csv row count', len(back),
             'matches the built frame of ' + str(len(out_map[name])) + ' rows',
             len(back) == len(out_map[name]))
        values = sorted(int(v) for v in back[TARGET].unique().tolist())
        _add(checks, name + ' csv target is binary', values,
             'values limited to 0 and 1', values == [0, 1])
        _add(checks, name + ' csv identifiers and times populated',
             'null_ids ' + str(int(back[ID_COL].isna().sum())) + '; duplicate_ids ' + str(int(back[ID_COL].duplicated().sum())) + '; null_times ' + str(int(back[TIME_COL].isna().sum())),
             'every shipped row carries a stable identifier and a parseable time value',
             bool(back[ID_COL].notna().all() and not back[ID_COL].duplicated().any() and back[TIME_COL].notna().all()))

    return checks
