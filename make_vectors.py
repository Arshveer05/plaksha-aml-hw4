"""Build and validate the HW4 shared investor–stock embeddings offline."""

import argparse
import csv
from dataclasses import dataclass
from itertools import combinations
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import pyarrow.parquet as pq


CUTOFF = '2026-03-02'
DIMS = 16
QUARTERS = ('2025-03-31', '2025-06-30', '2025-09-30', '2025-12-31')


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


class Dataset:
    def __init__(self, data, external):
        self.managers = sorted(row['manager_id'] for row in read_csv(data / 'manager_info.csv'))
        self.companies = sorted(read_csv(data / 'companies.csv'), key=lambda row: row['stock_id'])
        self.stocks = [row['stock_id'] for row in self.companies]
        self.listing = np.array([row['listing_date'] for row in self.companies])
        self.facts = {row['stock_id']: row for row in pq.read_table(external).to_pylist()}
        managers = {key: index for index, key in enumerate(self.managers)}
        stocks = {key: index for index, key in enumerate(self.stocks)}
        dates = {key: index for index, key in enumerate(QUARTERS)}
        self.filing = np.full((len(dates), len(managers)), '9999-12-31', dtype='U10')
        self.value = np.zeros((len(dates), len(managers), len(stocks)))
        self.position = np.zeros_like(self.value, dtype=bool)
        for row in read_csv(data / 'filings.csv'):
            self.filing[dates[row['quarter_end']], managers[row['manager_id']]] = row['filing_date']
        for row in read_csv(data / 'holdings.csv'):
            quarter, manager = dates[row['quarter_end']], managers[row['manager_id']]
            if self.filing[quarter, manager] != row['filing_date']:
                raise ValueError(f'Filing date mismatch for {row}')
            stock = stocks[row['stock_id']]
            self.position[quarter, manager, stock] = True
            self.value[quarter, manager, stock] = max(float(row['value_usd']), 0.0)

    def public_sic(self, cutoff, allow_later_sic):
        codes = []
        for index, company in enumerate(self.companies):
            fact = self.facts.get(company['stock_id'])
            if fact and fact['cik'] != company['sec_cik']:
                raise ValueError(f"CIK mismatch for {company['stock_id']}")
            date = company['listing_date'] if allow_later_sic[index] else ''
            available = fact and (fact['filing_date'] < date if date else fact['filing_date'] <= cutoff)
            codes.append(fact['sic'] if available else '')
        return codes


def zscore(vector):
    centered = vector - vector.mean(axis=0)
    return centered / np.maximum(centered.std(axis=0), 1e-9)


def unit_rows(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def sector_similarity(a, b):
    if not a or not b:
        return 0.0
    if a == b:
        return 8.0
    if a[:3] == b[:3]:
        return 4.0
    if a[:2] == b[:2]:
        return 2.0
    # SIC divisions are coarser than two-digit major groups.
    divisions = (1000, 1500, 2000, 4000, 5000, 5200, 6000, 7000, 9000, 10000)
    division_a = np.searchsorted(divisions, int(a), side='right')
    division_b = np.searchsorted(divisions, int(b), side='right')
    return 0.35 if division_a == division_b else 0.0


def peer_profile(profiles, indices, target, codes, reliability, prior=1.5):
    weights = np.array([sector_similarity(codes[target], codes[k]) for k in indices])
    weights[indices == target] = 0.0
    weights *= reliability[indices]
    return profiles[:, indices] @ weights / (prior + weights.sum())


@dataclass(frozen=True)
class Settings:
    warm_industry: float = 0.12
    cold_ipo_peers: float = 0.45
    cold_propensity: float = 0.55
    value_weight: float = 0.10
    incumbent_activity: float = 0.12
    narrow_ipo_prior: bool = True


def embed(data, cutoff, settings, validation_targets=None):
    eligible = (data.listing == '') | (data.listing <= np.array(QUARTERS)[:, None])
    visible = data.filing <= cutoff
    observed = visible[:, :, None] & eligible[:, None, :]
    published_values = np.where(observed, data.value, 0.0)
    held = data.position & observed
    scale = published_values.sum(axis=2, keepdims=True)
    stake = np.log1p(100 * published_values / np.maximum(scale, 1)) / np.log(2)
    signal = (1 - settings.value_weight) * held + settings.value_weight * stake
    time_weight = np.array([0.48, 0.62, 0.8, 1.0])[:, None, None]
    exposure = (time_weight * observed).sum(axis=0)
    weighted_sum = (time_weight * signal).sum(axis=0)
    # Smooth a missing report only towards the stock's observed peer mean.
    stock_mean = weighted_sum.sum(axis=0) / np.maximum(exposure.sum(axis=0), 1e-9)
    rates = (weighted_sum + 0.20 * stock_mean) / (exposure + 0.20)

    established = data.listing == ''
    available = exposure.sum(axis=0) > 0
    incumbent = np.flatnonzero(established & available)
    ipo = np.flatnonzero(~established & available)
    cold = ~available
    # A listed issuer with a known date but no public 13F quarter is also cold.
    allow_later_sic = cold if validation_targets is None else cold & validation_targets
    codes = data.public_sic(cutoff, allow_later_sic)
    owners = held.any(axis=0).sum(axis=0)
    reliability = owners / (owners + 12)
    breadth = zscore((held[:, :, established].sum(axis=2) * visible).sum(axis=0) /
                     np.maximum(visible.sum(axis=0), 1))
    size = zscore((np.log1p(scale[:, :, 0]) * visible).sum(axis=0) /
                   np.maximum(visible.sum(axis=0), 1))
    breadth = np.clip(0.65 * breadth + 0.35 * size, -3, 3)
    active = visible.any(axis=0)
    breadth[~active] = 0
    if ipo.size:
        ipo_exposure = exposure[:, ipo].sum(axis=1)
        ipo_count = (held[:, :, ipo] * time_weight).sum(axis=(0, 2))
        propensity = (ipo_count + 12 * ipo_count.sum() / max(ipo_exposure.sum(), 1)) / (ipo_exposure + 12)
        ipo_activity = np.clip(0.85 * zscore(np.log1p(50 * propensity)) + 0.15 * breadth, -3, 4)
        ipo_activity[~active] = 0
    else:
        ipo_activity = -breadth if settings.narrow_ipo_prior else breadth.copy()

    # Standardisation gives a stock's owner pattern rather than its raw size.
    profiles = zscore(rates) * np.sqrt(reliability)
    profiles -= 0.30 * np.outer(breadth, breadth @ profiles / max(breadth @ breadth, 1e-9))
    profiles[:, ipo] -= 0.70 * np.outer(ipo_activity, ipo_activity @ profiles[:, ipo] /
                                        max(ipo_activity @ ipo_activity, 1e-9))
    stock_profiles = profiles.copy()
    for target in range(len(data.stocks)):
        industry = peer_profile(profiles, incumbent, target, codes, reliability)
        ipo_industry = peer_profile(profiles, ipo, target, codes, reliability)
        if established[target]:
            stock_profiles[:, target] = ((1 - settings.warm_industry) * profiles[:, target]
                                         + settings.warm_industry * industry)
        else:
            industry = (1 - settings.cold_ipo_peers) * industry + settings.cold_ipo_peers * ipo_industry
            weight = owners[target] / (owners[target] + 8)
            stock_profiles[:, target] = weight * profiles[:, target] + (1 - weight) * industry

    basis, singular, _ = np.linalg.svd(profiles[:, available], full_matrices=False)
    basis, singular = basis[:, :DIMS - 2], singular[:DIMS - 2]
    # Set the sign of each singular direction by its largest manager loading.
    anchor = np.argmax(np.abs(basis), axis=0)
    basis *= np.sign(basis[anchor, np.arange(DIMS - 2)])
    split = np.maximum(singular / singular[0], 1e-6) ** 0.25
    scale = np.sqrt(len(data.managers))
    manager_latent = basis * split * scale
    stock_latent = (stock_profiles.T @ basis) / (split * scale)

    manager_vectors = np.column_stack((manager_latent, breadth, ipo_activity))
    stock_vectors = np.column_stack((stock_latent,
                                    np.where(established, settings.incumbent_activity, 0.0),
                                    np.where(established, 0.0, settings.cold_propensity)))
    manager_vectors[~active, -2:] = 1e-6
    return unit_rows(manager_vectors), unit_rows(stock_vectors)


def comparison(upper, lower):
    delta = upper[:, None] - lower[None, :]
    return np.mean((delta > 1e-12) + (np.abs(delta) <= 1e-12) * 0.5)


def cold_scores(score, held, filers, group):
    selected = [j for j in group if 3 <= held[filers, j].sum() < filers.sum()]
    auc = [comparison(score[filers & held[:, j], j], score[filers & ~held[:, j], j])
           for j in selected]
    match = []
    for a, b in combinations(selected, 2):
        left = filers & held[:, a] & ~held[:, b]
        right = filers & held[:, b] & ~held[:, a]
        if left.any() and right.any():
            advantage = score[:, a] - score[:, b]
            match.append(comparison(advantage[left], advantage[right]))
    return auc, match


def new_holding_scores(score, before, outcome, eligible, stocks):
    new = ~before & outcome & eligible[:, None]
    stocks = np.flatnonzero(stocks & (new.sum(axis=0) >= 3))
    popularity = before[:, stocks].sum(axis=0)
    quartiles = np.array_split(stocks[np.argsort(popularity, kind='stable')], 4)
    results = []
    for manager in np.flatnonzero(eligible):
        by_quartile = []
        for group in quartiles:
            candidates = group[~before[manager, group]]
            positives = new[manager, candidates]
            values = score[manager, candidates]
            if len(candidates) >= 3 and positives.any() and not positives.all():
                by_quartile.append(comparison(values[positives], values[~positives]))
        if by_quartile:
            results.append(np.mean(by_quartile))
    return results


def validate(data):
    folds = [('2025-06-30', '2025-07-01', '2025-09-30', 0, 2),
             ('2025-09-30', '2025-10-01', '2025-11-15', 1, 3),
             ('2025-11-15', '2025-11-16', '2025-12-31', 2, 3)]
    settings = {
        'breadth/popularity': None,
        'inverse breadth/popularity': 'inverse',
        'industry-heavy cold start': Settings(cold_ipo_peers=0.0, cold_propensity=0.14),
        'moderate IPO propensity': Settings(cold_ipo_peers=0.35, cold_propensity=0.42),
        'strong IPO propensity': Settings(cold_ipo_peers=0.65, cold_propensity=0.75),
        'positive breadth IPO prior': Settings(narrow_ipo_prior=False),
        'selected blend': Settings(),
        'less smoothing for incumbents': Settings(warm_industry=0.0, incumbent_activity=0.05),
        'more smoothing for incumbents': Settings(warm_industry=0.65, incumbent_activity=0.18),
        'binary holdings only': Settings(value_weight=0.0),
    }
    for name, config in settings.items():
        results = [[], [], []]
        for cutoff, start, end, base, target in folds:
            all_held = data.position
            base_filers = data.filing[base] <= cutoff
            later_filers = data.filing[target] != '9999-12-31'
            before = all_held[base] & base_filers[:, None]
            group = (data.listing >= start) & (data.listing <= end)
            if config is None or config == 'inverse':
                direction = -1 if config == 'inverse' else 1
                cold = np.broadcast_to(direction * before.sum(axis=1)[:, None], before.shape)
                warm = np.broadcast_to(before.sum(axis=0), before.shape)
            else:
                investors, companies = embed(data, cutoff, config, validation_targets=group)
                cold = warm = investors @ companies.T
            auc, match = cold_scores(cold, all_held[target], later_filers, np.flatnonzero(group))
            new = new_holding_scores(warm, before, all_held[target], base_filers & later_filers,
                                     (data.listing == '') | (data.listing <= QUARTERS[base]))
            for pooled, values in zip(results, (auc, match, new)):
                pooled.extend(values)
        print(f'{name:30s} ' + '  '.join(f'{np.mean(x):.4f} ({len(x)})' for x in results))


def write_table(path, label, ids, vectors):
    if vectors.shape != (len(ids), DIMS) or not np.isfinite(vectors).all():
        raise ValueError(f'Invalid {label} vector table')
    if not (np.linalg.norm(vectors, axis=1) > 0).all():
        raise ValueError(f'Zero row in {label} vector table')
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow([label, *(f'd{i}' for i in range(1, DIMS + 1))])
        writer.writerows([key, *(f'{value:.12f}' for value in vector)]
                         for key, vector in zip(ids, vectors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--external', type=Path, default=Path(__file__).with_name('external.parquet'))
    parser.add_argument('--out-dir', type=Path, default=Path('.'))
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    data = Dataset(args.data_dir, args.external)
    if args.validate:
        validate(data)
        return
    managers, stocks = embed(data, CUTOFF, Settings())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_table(args.out_dir / 'managers.csv', 'manager_id', data.managers, managers)
    write_table(args.out_dir / 'stocks.csv', 'stock_id', data.stocks, stocks)


if __name__ == '__main__':
    main()
