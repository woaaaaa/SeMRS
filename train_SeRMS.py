"""
Training script for SeRMS: Semantic-Regularized Multi-Granularity Spatial
Representation Learning for Next POI Recommendation
"""

import argparse
import configparser
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import logging
import os
import sys
import json
import time
import pickle
from datetime import datetime
from tqdm import tqdm
from collections import defaultdict

sys.path.append('/home/liux/MobilityLLM')

from model.SeRMS import SeRMS
import preprocess.load_data as preprocess
from utils import evaluate_location


def set_seed(seed: int = 202408):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'serms_training_{timestamp}.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    logging.info('=' * 80)
    logging.info('SeRMS: Semantic-Regularized Multi-Granularity Spatial Representation Learning')
    logging.info('Modules: MLGE + SDSM + TPM + DIN')
    logging.info('=' * 80)
    return log_file


def load_config(config_file: str) -> dict:
    config = configparser.ConfigParser()
    config.read(config_file)
    cfg = {}
    for sec in ('Data', 'Model', 'Training'):
        if sec not in config:
            continue
        for key in config[sec]:
            val = config[sec][key]
            for caster in (int, float):
                try:
                    val = caster(val)
                    break
                except ValueError:
                    continue
            cfg[key] = val
    return cfg


def build_pseudo_categories_geogrid(feature_lat, feature_lng, loc_size, bins_lat=8, bins_lng=8):
    """Build pseudo categories using geographic grid."""
    lat = np.asarray(feature_lat, dtype=float).reshape(-1)
    lng = np.asarray(feature_lng, dtype=float).reshape(-1)

    lat_min, lat_max = float(np.min(lat)), float(np.max(lat))
    lng_min, lng_max = float(np.min(lng)), float(np.max(lng))
    lat_range = max(1e-6, lat_max - lat_min)
    lng_range = max(1e-6, lng_max - lng_min)

    lat_idx = np.floor((lat - lat_min) / lat_range * bins_lat).astype(int)
    lng_idx = np.floor((lng - lng_min) / lng_range * bins_lng).astype(int)
    lat_idx = np.clip(lat_idx, 0, bins_lat - 1)
    lng_idx = np.clip(lng_idx, 0, bins_lng - 1)

    raw_cat = lat_idx * bins_lng + lng_idx
    uniq, inv = np.unique(raw_cat, return_inverse=True)
    loc2cat = inv.astype(np.int64)
    cat_cnt = int(len(uniq))

    id2pair = {int(new): (int(old // bins_lng), int(old % bins_lng)) for new, old in enumerate(uniq)}
    cat_names = [f"cell_{i}_{j}" for (i, j) in [id2pair[k] for k in range(cat_cnt)]]

    rng = np.random.default_rng(20240901)
    vec = rng.standard_normal(size=(cat_cnt, 512)).astype(np.float32)
    vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-8)

    return loc2cat, cat_cnt, cat_names, vec


def build_category_prompts_from_stats(
    data_train,
    loc2cat_list,
    loc_size: int,
    num_cats: int,
    feature_lat,
    feature_lng,
    feature_category=None,
    transport_category_ids=None,
    station_coords=None,
    radius_m: float = 500.0,
    topk_hours: int = 3,
    commute_hours_wd_morn=(7, 10),
    commute_hours_wd_even=(17, 21),
    percentile_for_tags: float = 0.70,
):
    """
    Build semantic category names and prompts from check-in statistics.
    Analyzes 168-hour temporal patterns, commute intensity, and station proximity.
    """
    from math import radians, sin, cos, asin, sqrt

    loc2cat = np.asarray(loc2cat_list, dtype=np.int64)
    lat = np.asarray(feature_lat, dtype=float).reshape(-1)
    lng = np.asarray(feature_lng, dtype=float).reshape(-1)

    fc = None
    if feature_category is not None:
        fc = np.asarray(feature_category).reshape(-1)
        if len(fc) != loc_size:
            fc = None

    transport_id_set = set(transport_category_ids or [])
    station_xy = np.asarray(station_coords, dtype=float) if station_coords and len(station_coords) > 0 else None

    def haversine_m(lat1, lon1, lat2, lon2):
        r = 6371000.0
        dlat = radians(lat2 - lat1)
        dlon = radians(lon2 - lon1)
        a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
        return 2*r*asin(sqrt(a))

    total = np.zeros(num_cats, dtype=np.int64)
    wd_hour = np.zeros((num_cats, 24), dtype=np.int64)
    we_hour = np.zeros((num_cats, 24), dtype=np.int64)
    station_cnt = np.zeros(num_cats, dtype=np.int64)

    is_station_like = np.zeros(loc_size, dtype=bool)
    if station_xy is not None:
        for i in range(loc_size):
            dmin = np.inf
            for (slt, sln) in station_xy:
                d = haversine_m(lat[i], lng[i], slt, sln)
                if d < dmin:
                    dmin = d
                if dmin <= radius_m:
                    break
            is_station_like[i] = (dmin <= radius_m)
    elif (fc is not None) and (len(transport_id_set) > 0):
        is_station_like = np.array([c in transport_id_set for c in fc], dtype=bool)

    n = len(data_train)
    for i in range(n):
        try:
            smp = data_train[i]
            if isinstance(smp, dict):
                locs = smp.get('locs') or smp.get('locations') or smp.get('X_all_loc') or smp.get(0)
                tims = smp.get('times') or smp.get('X_all_tim') or smp.get(1)
            else:
                locs = smp[0]
                tims = smp[1]

            for loc, t in zip(locs, tims):
                try:
                    loc = int(loc)
                except Exception:
                    continue
                if loc < 0 or loc >= loc_size:
                    continue
                cid = loc2cat[loc]
                total[cid] += 1

                try:
                    t = float(t)
                    if t > 10_000_000:
                        dt = datetime.fromtimestamp(t)
                        wd, hr = dt.weekday(), dt.hour
                    else:
                        hr = int(t) % 24
                        wd = (int(t) // 24) % 7
                except Exception:
                    wd, hr = 0, 0

                if wd < 5:
                    wd_hour[cid, hr] += 1
                else:
                    we_hour[cid, hr] += 1

                if is_station_like.any() and is_station_like[loc]:
                    station_cnt[cid] += 1
        except Exception:
            continue

    def win_sum(arr, lo, hi_excl):
        lo = max(0, int(lo))
        hi = min(24, int(hi_excl))
        return arr[lo:hi].sum()

    wd_comm = np.zeros(num_cats, dtype=float)
    for cid in range(num_cats):
        wd_comm[cid] = (win_sum(wd_hour[cid], *commute_hours_wd_morn) +
                        win_sum(wd_hour[cid], *commute_hours_wd_even)) / max(1, total[cid])

    def quantile_pos(x, q):
        x = x[np.isfinite(x)]
        x = x[x > 0]
        if x.size == 0:
            return 0.0
        return float(np.quantile(x, q))

    inten_q = quantile_pos(total.astype(float), 0.75)
    comm_q = max(0.35, quantile_pos(wd_comm, percentile_for_tags))

    def topk_hour_ranges(hour_count, k=3):
        h_idx = np.argsort(-hour_count)[:max(1, k)]
        h_idx = np.sort(h_idx)
        ranges = []
        cur_lo = cur_hi = None
        for h in h_idx:
            if cur_lo is None:
                cur_lo = cur_hi = int(h)
            elif h == cur_hi + 1:
                cur_hi = int(h)
            else:
                ranges.append((cur_lo, cur_hi+1))
                cur_lo = cur_hi = int(h)
        if cur_lo is not None:
            ranges.append((cur_lo, cur_hi+1))
        return ", ".join([f"{lo:02d}-{hi:02d}" for (lo, hi) in ranges])

    names, prompts = [], []
    for cid in range(num_cats):
        inten = int(total[cid])
        wd_top = topk_hour_ranges(wd_hour[cid], topk_hours)
        we_top = topk_hour_ranges(we_hour[cid], topk_hours)
        comm = float(wd_comm[cid])

        if station_xy is not None or ((fc is not None) and (len(transport_id_set) > 0)):
            s = int(station_cnt[cid])
            if s >= 10:
                station_level = "high"
            elif s >= 3:
                station_level = "medium"
            else:
                station_level = "low"
            station_desc = f"Station proximity: {station_level} (estimated {s} stations within {int(radius_m)}m)"
        else:
            if comm >= 0.45:
                station_desc = "Station proximity (inferred): high (significant commute intensity)"
            elif comm >= 0.30:
                station_desc = "Station proximity (inferred): medium"
            else:
                station_desc = "Station proximity (inferred): low"

        if comm >= comm_q and inten >= inten_q:
            tag = "Transit Commute Zone"
            brief = "High weekday peak activity, concentrated commuting behavior"
        else:
            we_night_ratio = we_hour[cid, 19:24].sum() / max(1, total[cid])
            we_day_ratio = we_hour[cid, 10:18].sum() / max(1, total[cid])
            if we_night_ratio >= 0.28:
                tag = "Dining Entertainment Zone"
                brief = "Active at night and weekends, dining and entertainment"
            elif we_day_ratio >= 0.30:
                tag = "Weekend Leisure Zone"
                brief = "High weekend daytime activity, leisure and recreation"
            elif inten < max(10, 0.2 * inten_q):
                tag = "Residential Office Zone"
                brief = "Low overall intensity, daily activities"
            else:
                tag = "Mixed Function Zone"
                brief = "Balanced temporal distribution, diverse functions"

        name = f"{tag}"
        desc = (
            f"{tag}. Statistics: total samples {inten}; weekday top-{topk_hours} hours {wd_top}; "
            f"weekend top-{topk_hours} hours {we_top}; commute intensity {comm:.2f}. {station_desc}. "
            f"Generate compact semantic vector for trajectory alignment."
        )
        if brief:
            desc = brief + ". " + desc

        names.append(name)
        prompts.append(desc)

    return names, prompts


def prepare_historical_data(dataset, time_slots=168, top_k=10, save_path=None):
    """Prepare user historical POI visit data for TPM."""
    logging.info('Preparing user historical data for TPM...')

    if save_path and os.path.exists(save_path):
        logging.info(f'Loading cached historical data: {save_path}')
        with open(save_path, 'rb') as f:
            return pickle.load(f)

    user_slot_pois = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    user_overall_pois = defaultdict(lambda: defaultdict(int))

    n = len(dataset)
    for i in range(n):
        try:
            sample = dataset[i]
            uid = None
            if isinstance(sample, dict):
                for k in ('uid', 'user', 'user_id'):
                    if k in sample:
                        uid = int(sample[k])
                        break
            if uid is None and hasattr(dataset, 'user_ids'):
                uid = int(dataset.user_ids[i])
            if uid is None:
                continue

            if isinstance(sample, dict):
                locations = sample.get('locs') or sample.get('locations') or sample.get('X_all_loc') or sample.get(0)
                times = sample.get('times') or sample.get('X_all_tim') or sample.get(1)
            else:
                locations = sample[0]
                times = sample[1]

            for loc, tim in zip(locations, times):
                poi_id = int(loc)
                t = float(tim)
                if t > 10_000_000:
                    dt = datetime.fromtimestamp(t)
                    weekday, hour = dt.weekday(), dt.hour
                else:
                    hour = int(t) % 24
                    weekday = (int(t) // 24) % 7
                slot = (weekday * 24 + hour) % time_slots
                user_slot_pois[uid][slot][poi_id] += 1
                user_overall_pois[uid][poi_id] += 1
        except Exception:
            continue

    user_hist = {}
    for uid, slot_data in user_slot_pois.items():
        hist_tensor = torch.zeros(time_slots, top_k, dtype=torch.long)
        global_top = sorted(user_overall_pois[uid].items(), key=lambda x: x[1], reverse=True)[:top_k]

        for s in range(time_slots):
            if s in slot_data and len(slot_data[s]) > 0:
                arr = sorted(slot_data[s].items(), key=lambda x: x[1], reverse=True)[:top_k]
                for k_idx, (pid, _) in enumerate(arr):
                    hist_tensor[s, k_idx] = pid
            else:
                for off in (-2, -1, 1, 2):
                    ns = (s + off) % time_slots
                    if ns in slot_data and len(slot_data[ns]) > 0:
                        arr = sorted(slot_data[ns].items(), key=lambda x: x[1], reverse=True)[:top_k]
                        for k_idx, (pid, _) in enumerate(arr):
                            hist_tensor[s, k_idx] = pid
                        break
                else:
                    for k_idx, (pid, _) in enumerate(global_top):
                        hist_tensor[s, k_idx] = pid
        user_hist[uid] = hist_tensor

    logging.info(f'Historical data prepared: {len(user_hist)} users')

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'wb') as f:
            pickle.dump(user_hist, f)

    return user_hist


def load_data(config: dict):
    """Load and preprocess dataset."""
    logging.info('Loading dataset...')

    dataset_name = config['dataset_name']
    max_his_period_days = config.get('max_his_period_days', 120)
    max_merge_seconds_limit = config.get('max_merge_seconds_limit', 10800)
    max_delta_mins = config.get('max_delta_mins', 1440)
    min_session_mins = config.get('min_session_mins', 1440)
    least_disuser_count = config.get('least_disuser_count', 10)
    least_checkins_count = config.get('least_checkins_count', 10)

    full_dataset_name = (
        f"{dataset_name}_{max_his_period_days}H"
        f"{max_merge_seconds_limit}M"
        f"{max_delta_mins}d"
        f"{min_session_mins}s"
        f"{least_disuser_count}P"
        f"{least_checkins_count}U"
    )

    device = config.get('device', 'cuda:0')
    (data_train, data_val, data_test,
     feature_category, feature_lat, feature_lng,
     latN, lngN, category_cnt_raw, category_vector) = preprocess.load_dataset_for_MobilityLLM(
        full_dataset_name, save_split=True, data_root='data/', device=device
    )

    derived_cnt = None
    if category_vector is not None:
        try:
            derived_cnt = int(category_vector.shape[0])
        except:
            pass

    final_category_cnt = int(derived_cnt) if (derived_cnt and derived_cnt > 1) else int(category_cnt_raw)
    use_pseudo = (final_category_cnt < 2) or (category_vector is None)

    if use_pseudo:
        bins_lat = int(config.get('pseudo_bins_lat', 8))
        bins_lng = int(config.get('pseudo_bins_lng', 8))
        loc_size = int(getattr(data_train, 'venue_cnt'))

        loc2cat, cat_cnt, cat_names, cat_vec = build_pseudo_categories_geogrid(
            feature_lat, feature_lng, loc_size, bins_lat=bins_lat, bins_lng=bins_lng
        )
        logging.info(f'Using pseudo categories: GeoGrid bins=({bins_lat},{bins_lng}) -> {cat_cnt} categories')

        final_category_cnt = int(cat_cnt)
        category_vector = torch.tensor(cat_vec, dtype=torch.float32, device=device)
        config['pseudo_category_map'] = loc2cat.tolist()
        config['pseudo_category_names'] = cat_names

        try:
            names, prompts = build_category_prompts_from_stats(
                data_train=data_train,
                loc2cat_list=config['pseudo_category_map'],
                loc_size=loc_size,
                num_cats=int(final_category_cnt),
                feature_lat=feature_lat,
                feature_lng=feature_lng,
                feature_category=feature_category,
                transport_category_ids=config.get('transport_category_ids', None),
                station_coords=config.get('station_coords', None),
                radius_m=float(config.get('station_radius_m', 500.0)),
                topk_hours=int(config.get('station_topk_hours', 3)),
            )
            config['pseudo_category_names'] = names
            config['pseudo_category_prompts'] = prompts
            logging.info(f"Generated semantic category names/prompts: C={len(names)} (example: {names[0]})")
        except Exception as e:
            logging.warning(f"Failed to build category prompts, using cell names: {e}")

    batch_size = config.get('batch_size', 32)
    collate = preprocess.collate_session_based

    train_loader = DataLoader(data_train, batch_size=batch_size, shuffle=True, collate_fn=collate, drop_last=True)
    val_loader = DataLoader(data_val, batch_size=batch_size, shuffle=False, collate_fn=collate, drop_last=False)
    test_loader = DataLoader(data_test, batch_size=batch_size, shuffle=False, collate_fn=collate, drop_last=False)

    config['loc_size'] = data_train.venue_cnt
    config['user_size'] = data_train.user_cnt
    config['feature_lat'] = feature_lat
    config['feature_lng'] = feature_lng
    config['feature_category'] = feature_category
    config['category_cnt'] = int(final_category_cnt)
    config['category_vector'] = category_vector

    return train_loader, val_loader, test_loader, config


def train_epoch(model, train_loader, optimizer, device, user_historical_pois=None):
    model.train()
    total_loss, n_batches = 0.0, 0
    ce_losses, din_losses, sdsm_losses = [], [], []

    pbar = tqdm(train_loader, desc='Training', leave=False)
    for batch in pbar:
        outputs = model(batch, mode='train', user_historical_pois=user_historical_pois)
        loss = outputs['loss']

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        if 'loss_details' in outputs:
            ld = outputs['loss_details']
            ce_losses.append(ld.get('ce', 0.0))
            din_losses.append(ld.get('din', 0.0))
            sdsm_losses.append(ld.get('sdsm', 0.0))
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'ce': f"{ld.get('ce', 0.0):.4f}",
                'din': f"{ld.get('din', 0.0):.4f}",
                'sdsm': f"{ld.get('sdsm', 0.0):.4f}",
            })

    avg = lambda arr: float(np.mean(arr)) if arr else 0.0
    return total_loss / max(1, n_batches), {
        'ce': avg(ce_losses),
        'din': avg(din_losses),
        'sdsm': avg(sdsm_losses),
    }


def evaluate(model, data_loader, device, user_historical_pois=None):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in data_loader:
            outputs = model(batch, mode='eval', user_historical_pois=user_historical_pois)
            logits = outputs['logits']
            _, preds = torch.topk(logits, k=20, dim=-1)
            all_preds.append(preds.cpu())
            all_labels.append(batch.Y_location.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    hit_ratio, mrr = evaluate_location(all_labels.numpy(), all_preds.numpy())
    metrics = {**{f'acc@{k}': float(hit_ratio[k-1]) for k in range(1, 21)}, 'mrr': float(mrr)}
    return metrics


def main():
    parser = argparse.ArgumentParser(description='SeRMS Training')
    parser.add_argument('--dataset', type=str, required=True, choices=['www_TKY', 'www_GOW', 'www_WEE', 'www_BKC'])
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--output_dir', type=str, default='experiments/serms')
    parser.add_argument('--lambda_din', type=float, default=0.1)
    parser.add_argument('--lambda_sdsm', type=float, default=0.05)
    parser.add_argument('--num_intents', type=int, default=4)
    parser.add_argument('--time_slots', type=int, default=168)
    parser.add_argument('--historical_top_k', type=int, default=10)

    args = parser.parse_args()
    set_seed(202408)

    config_map = {
        'www_TKY': 'config/MobilityLLM_tky_POI.conf',
        'www_GOW': 'config/MobilityLLM_gow_POI.conf',
        'www_WEE': 'config/MobilityLLM_wee_POI.conf',
        'www_BKC': 'config/MobilityLLM_bkc_POI.conf',
    }
    config_file = config_map[args.dataset]
    config = load_config(config_file)

    config.update({
        'dataset_name': args.dataset,
        'device': args.device,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.lr,
        'patience': args.patience,
        'lambda_intent': args.lambda_din,
        'lambda_agent_semantic': args.lambda_sdsm,
        'num_intents': args.num_intents,
        'time_slots': args.time_slots,
        'historical_top_k': args.historical_top_k,
    })

    output_dir = os.path.join(args.output_dir, args.dataset)
    os.makedirs(output_dir, exist_ok=True)
    config['output_dir'] = output_dir

    log_file = setup_logging(output_dir)
    logging.info(f'Config: {config_file}')
    logging.info(f'Device: {args.device}')
    logging.info(f'Batch size: {args.batch_size} | Epochs: {args.epochs} | LR: {args.lr}')

    train_loader, val_loader, test_loader, config = load_data(config)

    hist_data_path = os.path.join('data', f'historical_data_{config["dataset_name"]}_{config.get("time_slots",168)}H_{config.get("historical_top_k",10)}K.pkl')
    train_dataset = train_loader.dataset
    user_historical_pois = prepare_historical_data(
        train_dataset,
        time_slots=config.get('time_slots', 168),
        top_k=config.get('historical_top_k', 10),
        save_path=hist_data_path,
    )

    model = SeRMS(config).to(config.get('device', 'cuda:0'))
    optimizer = AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config.get('regularization', 1e-4))
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, min_lr=1e-6, verbose=True)

    logging.info('\n' + '=' * 80)
    logging.info('Start Training')
    logging.info('=' * 80)

    best_acc, best_epoch = 0.0, 0
    patience_counter = 0
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(int(config['epochs'])):
        t0 = time.time()
        train_loss, loss_bd = train_epoch(model, train_loader, optimizer, config['device'], user_historical_pois)
        val_metrics = evaluate(model, val_loader, config['device'], user_historical_pois)
        val_acc = val_metrics['acc@20']

        scheduler.step(val_acc)
        cur_lr = optimizer.param_groups[0]['lr']

        logging.info(
            f"Epoch {epoch}: Loss={train_loss:.4f} (CE={loss_bd['ce']:.4f}, DIN={loss_bd['din']:.4f}, "
            f"SDSM={loss_bd['sdsm']:.4f}) | "
            f"Val Acc@1={val_metrics['acc@1']:.4f} Acc@5={val_metrics['acc@5']:.4f} "
            f"Acc@20={val_acc:.4f} MRR={val_metrics['mrr']:.4f} | LR={cur_lr:.6f} | Time={time.time()-t0:.1f}s"
        )

        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            state = {
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'metrics': val_metrics,
                'config': config,
            }
            torch.save(state, os.path.join(checkpoint_dir, 'best_model.pth'))
            logging.info('  Best model saved')
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= int(config['patience']):
            logging.info(f'\nEarly stopping: {config["patience"]} epochs without improvement')
            break
        if cur_lr < 1e-6:
            logging.info('\nLearning rate too small, stopping')
            break

    logging.info('\n' + '=' * 80)
    logging.info(f'Training Complete | Best Epoch={best_epoch} | Best Acc@20={best_acc:.4f}')
    logging.info('=' * 80)

    logging.info('\nLoading best model for testing...')
    ckpt = torch.load(os.path.join(checkpoint_dir, 'best_model.pth'), map_location=config['device'])
    model.load_state_dict(ckpt['state_dict'])

    logging.info('\nTest set evaluation...')
    test_metrics = evaluate(model, test_loader, config['device'], user_historical_pois)
    logging.info(
        f"Test Acc@1={test_metrics['acc@1']:.4f}, Acc@5={test_metrics['acc@5']:.4f}, "
        f"Acc@20={test_metrics['acc@20']:.4f}, MRR={test_metrics['mrr']:.4f}"
    )


if __name__ == '__main__':
    main()
