//! Venable cross-correlation for MS2 precursor mass inference.
//!
//! Reference: Venable et al., Anal. Chem. 2006, 78, 1921-1929

use anyhow::{Context, Result};
use chrono::Local;
use clap::Parser;
use csv::Writer;
use hdf5::File as H5File;
use log::{debug, info, warn};
use ordered_float::OrderedFloat;
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::io::Write as IoWrite;
use std::path::PathBuf;

const PROTON_MASS: f64 = 1.007276;
const C13_MASS_DIFF: f64 = 1.003355;

#[derive(Debug, Clone)]
pub struct VenableConfig {
    pub bin_width: f64,
    pub centroid_window: usize,
    pub noise_threshold_factor: f64,
    pub isolation_window: f64,
    pub ppm_tolerance: f64,
    pub max_fragment_charge: i32,
    pub isotope_tolerance: f64,
    pub min_isotope_ratio: f64,
    pub max_isotope_ratio: f64,
    pub min_peaks_for_deconv: f64,
    pub deisotope: bool,
}

impl Default for VenableConfig {
    fn default() -> Self {
        Self {
            bin_width: 0.02,
            centroid_window: 3,
            noise_threshold_factor: 2.0,
            isolation_window: 2.0,
            ppm_tolerance: 20.0,
            max_fragment_charge: 3,
            isotope_tolerance: 0.02,
            min_isotope_ratio: 0.1,
            max_isotope_ratio: 2.0,
            min_peaks_for_deconv: 10.0,
            deisotope: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PrecursorCandidate {
    pub neutral_mass: f64,
    pub correlation_score: f64,
    pub confidence: f64,
    pub shift_bins: i64,
}

#[derive(Debug, Clone)]
pub struct VenableResult {
    pub precursor_idx: i64,
    pub precursor_mz: f64,
    pub precursor_charge: i32,
    pub n_peaks_raw: usize,
    pub n_peaks_after_deconv: usize,
    pub n_peaks_z1_original: usize,
    pub n_peaks_deconvolved: usize,
    pub expected_neutral_mass: f64,
    pub candidates: Vec<PrecursorCandidate>,
    pub matches_ms1: bool,
    pub ms1_rank: usize,
    pub ppm_error: Option<f64>,
    pub is_chimeric: bool,
    pub n_candidates: usize,
    pub cc_snr: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FileStats {
    pub file_path: String,
    pub n_precursors: usize,
    pub n_precursors_analyzed: usize,
    pub n_precursors_matching_ms1: usize,
    pub n_precursors_chimeric: usize,
    pub top1_accuracy: f64,
    pub top3_accuracy: f64,
    pub top5_accuracy: f64,
    pub top10_accuracy: f64,
    pub median_ppm_error: Option<f64>,
    pub mean_ppm_error: Option<f64>,
    pub median_cc_snr: Option<f64>,
    #[serde(skip)]
    pub ppm_errors: Vec<f64>,
    #[serde(skip)]
    pub cc_snr_values: Vec<f64>,
    #[serde(skip)]
    pub charge_distribution: HashMap<i32, usize>,
    #[serde(skip)]
    pub rank_distribution: HashMap<usize, usize>,
}

#[inline]
fn compute_expected_neutral_mass(precursor_mz: f64, charge: i32) -> f64 {
    precursor_mz * charge as f64 - charge as f64 * PROTON_MASS
}

#[inline]
fn compute_ppm_error(observed: f64, expected: f64) -> f64 {
    if expected == 0.0 {
        return f64::INFINITY;
    }
    (observed - expected).abs() / expected * 1e6
}

#[inline]
fn convert_to_z1(mz_obs: f64, charge: i32) -> f64 {
    if charge == 1 {
        return mz_obs;
    }
    mz_obs * charge as f64 - (charge - 1) as f64 * PROTON_MASS
}

#[inline]
fn sum_bins_to_neutral_mass(sum_bins: f64, bin_width: f64) -> f64 {
    let sum_mz = (sum_bins + 0.5) * bin_width;
    sum_mz - 2.0 * PROTON_MASS
}

/// Detect fragment charge states from isotope spacing.
fn detect_isotope_charges(mz: &[f64], intensity: &[f64], config: &VenableConfig) -> Vec<i32> {
    let n = mz.len();
    if n == 0 {
        return vec![];
    }

    let intensity_threshold = percentile(intensity, config.min_peaks_for_deconv);

    let mut detected_charges = vec![1i32; n];
    let mut best_evidence = vec![0.0f64; n];

    let mut sort_idx: Vec<usize> = (0..n).collect();
    sort_idx.sort_by_key(|&i| OrderedFloat(mz[i]));

    let mz_sorted: Vec<f64> = sort_idx.iter().map(|&i| mz[i]).collect();
    let intensity_sorted: Vec<f64> = sort_idx.iter().map(|&i| intensity[i]).collect();

    let tol = config.isotope_tolerance;

    for z in 1..=config.max_fragment_charge {
        let isotope_spacing = C13_MASS_DIFF / z as f64;

        for i in 0..n {
            let orig_idx = sort_idx[i];
            if intensity[orig_idx] < intensity_threshold {
                continue;
            }

            let expected_m1 = mz_sorted[i] + isotope_spacing;
            let expected_m2 = mz_sorted[i] + 2.0 * isotope_spacing;

            let m1_left = mz_sorted.partition_point(|&x| x < expected_m1 - tol);
            let m1_right = mz_sorted.partition_point(|&x| x <= expected_m1 + tol);

            if m1_left >= m1_right {
                continue;
            }

            let mut best_match = m1_left;
            let mut best_dist = (mz_sorted[m1_left] - expected_m1).abs();
            for j in m1_left..m1_right {
                let dist = (mz_sorted[j] - expected_m1).abs();
                if dist < best_dist {
                    best_dist = dist;
                    best_match = j;
                }
            }

            let ratio = intensity_sorted[best_match] / intensity_sorted[i];
            if ratio <= config.min_isotope_ratio || ratio >= config.max_isotope_ratio {
                continue;
            }

            let mut evidence = 1.0;

            let m2_left = mz_sorted.partition_point(|&x| x < expected_m2 - tol);
            let m2_right = mz_sorted.partition_point(|&x| x <= expected_m2 + tol);
            if m2_left < m2_right {
                evidence += 0.5;
            }

            if evidence > best_evidence[orig_idx] {
                best_evidence[orig_idx] = evidence;
                detected_charges[orig_idx] = z;
            }
        }
    }

    detected_charges
}

fn deconvolve_fragments(
    mz: &[f64],
    intensity: &[f64],
    config: &VenableConfig,
) -> (Vec<f64>, Vec<f64>, Vec<i32>) {
    if mz.is_empty() {
        return (vec![], vec![], vec![]);
    }

    let detected_charges = detect_isotope_charges(mz, intensity, config);

    let mz_z1: Vec<f64> = mz
        .iter()
        .zip(detected_charges.iter())
        .map(|(&m, &z)| convert_to_z1(m, z))
        .collect();

    (mz_z1, intensity.to_vec(), detected_charges)
}

fn deisotope_spectrum(
    mz: &[f64],
    intensity: &[f64],
    config: &VenableConfig,
) -> (Vec<f64>, Vec<f64>, usize) {
    if mz.is_empty() {
        return (vec![], vec![], 0);
    }

    let mut indices: Vec<usize> = (0..mz.len()).collect();
    indices.sort_by_key(|&i| OrderedFloat(mz[i]));

    let mz_sorted: Vec<f64> = indices.iter().map(|&i| mz[i]).collect();
    let intensity_sorted: Vec<f64> = indices.iter().map(|&i| intensity[i]).collect();

    let n = mz_sorted.len();
    let mut is_isotope = vec![false; n];
    let tol = config.isotope_tolerance;

    for isotope_n in 1..=3 {
        let expected_diff = isotope_n as f64 * C13_MASS_DIFF;

        for i in 0..n {
            if is_isotope[i] {
                continue;
            }

            for j in (i + 1)..n {
                let diff = mz_sorted[j] - mz_sorted[i];
                if diff > expected_diff + tol {
                    break;
                }
                if (diff - expected_diff).abs() < tol {
                    let ratio = intensity_sorted[j] / intensity_sorted[i];
                    if ratio > config.min_isotope_ratio && ratio < config.max_isotope_ratio {
                        is_isotope[j] = true;
                    }
                }
            }
        }
    }

    let n_removed = is_isotope.iter().filter(|&&x| x).count();

    let mz_mono: Vec<f64> = mz_sorted
        .iter()
        .zip(is_isotope.iter())
        .filter(|(_, &iso)| !iso)
        .map(|(&m, _)| m)
        .collect();

    let intensity_mono: Vec<f64> = intensity_sorted
        .iter()
        .zip(is_isotope.iter())
        .filter(|(_, &iso)| !iso)
        .map(|(&i, _)| i)
        .collect();

    (mz_mono, intensity_mono, n_removed)
}

fn bin_spectrum(
    mz: &[f64],
    intensity: &[f64],
    bin_width: f64,
    use_log_intensity: bool,
) -> (Vec<i64>, Vec<f64>) {
    if mz.is_empty() {
        return (vec![], vec![]);
    }

    let mut bin_map: HashMap<i64, f64> = HashMap::new();

    for (&m, &int) in mz.iter().zip(intensity.iter()) {
        let bin_idx = (m as f32 / bin_width as f32) as i64;
        let weight = if use_log_intensity {
            (1.0 + int).ln()
        } else {
            int
        };
        *bin_map.entry(bin_idx).or_insert(0.0) += weight;
    }

    let mut bins: Vec<(i64, f64)> = bin_map.into_iter().collect();
    bins.sort_by_key(|(idx, _)| *idx);

    let indices: Vec<i64> = bins.iter().map(|(idx, _)| *idx).collect();
    let weights: Vec<f64> = bins.iter().map(|(_, w)| *w).collect();

    (indices, weights)
}

fn compute_pair_sum_histogram(
    bin_indices: &[i64],
    bin_weights: &[f64],
    sum_min: i64,
    sum_max: i64,
) -> Vec<f64> {
    let n_sums = (sum_max - sum_min + 1) as usize;
    if n_sums == 0 {
        return vec![];
    }

    let n_bins = bin_indices.len();
    if n_bins == 0 {
        return vec![0.0; n_sums];
    }

    let mut histogram = vec![0.0; n_sums];

    for (idx, &i) in bin_indices.iter().enumerate() {
        let w_i = bin_weights[idx];

        let j_min = sum_min - i;
        let j_max = sum_max - i;

        let left = bin_indices.partition_point(|&x| x < j_min);
        let right = bin_indices.partition_point(|&x| x <= j_max);

        for jdx in left..right {
            let j = bin_indices[jdx];
            let hist_idx = (i + j - sum_min) as usize;
            if hist_idx < n_sums {
                histogram[hist_idx] += w_i * bin_weights[jdx];
            }
        }
    }

    histogram
}

fn find_correlation_maxima(cc: &[f64], threshold_factor: f64, min_separation: usize) -> Vec<usize> {
    if cc.is_empty() {
        return vec![];
    }

    let noise_floor = median(cc);
    let threshold = if noise_floor > 0.0 {
        threshold_factor * noise_floor
    } else {
        1e-10
    };

    let prominence_threshold = 0.01 * threshold;

    let mut peaks = vec![];

    for i in 1..(cc.len() - 1) {
        if cc[i] > cc[i - 1] && cc[i] > cc[i + 1] && cc[i] >= threshold {
            let left_min = cc[..i]
                .iter()
                .rev()
                .take(min_separation)
                .fold(cc[i], |a, &b| a.min(b));
            let right_min = cc[i + 1..]
                .iter()
                .take(min_separation)
                .fold(cc[i], |a, &b| a.min(b));
            let prominence = cc[i] - left_min.max(right_min);

            if prominence >= prominence_threshold {
                peaks.push((i, cc[i]));
            }
        }
    }

    peaks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut filtered = vec![];
    for (idx, _) in peaks {
        let too_close = filtered.iter().any(|&other: &usize| {
            ((idx as i64 - other as i64).unsigned_abs() as usize) < min_separation
        });
        if !too_close {
            filtered.push(idx);
        }
    }

    filtered
}

fn refine_with_centroid(cc: &[f64], max_idx: usize, window: usize) -> f64 {
    let n = cc.len();
    let start = max_idx.saturating_sub(window);
    let end = (max_idx + window + 1).min(n);

    let mut sum_weight = 0.0;
    let mut sum_idx_weight = 0.0;

    for i in start..end {
        sum_weight += cc[i];
        sum_idx_weight += i as f64 * cc[i];
    }

    if sum_weight <= 0.0 {
        return max_idx as f64;
    }

    sum_idx_weight / sum_weight
}

fn median(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    }
}

fn mean(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    data.iter().sum::<f64>() / data.len() as f64
}

fn percentile(data: &[f64], p: f64) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn empty_result(precursor_mz: f64, precursor_charge: i32, n_peaks_raw: usize, expected_neutral: f64) -> VenableResult {
    VenableResult {
        precursor_idx: -1,
        precursor_mz,
        precursor_charge,
        n_peaks_raw,
        n_peaks_after_deconv: 0,
        n_peaks_z1_original: 0,
        n_peaks_deconvolved: 0,
        expected_neutral_mass: expected_neutral,
        candidates: vec![],
        matches_ms1: false,
        ms1_rank: 0,
        ppm_error: None,
        is_chimeric: false,
        n_candidates: 0,
        cc_snr: None,
    }
}

fn analyze_spectrum_venable(
    mz: &[f64],
    intensity: &[f64],
    precursor_mz: f64,
    precursor_charge: i32,
    config: &VenableConfig,
) -> VenableResult {
    let n_peaks_raw = mz.len();
    let expected_neutral = compute_expected_neutral_mass(precursor_mz, precursor_charge);

    if n_peaks_raw < 2 {
        return empty_result(precursor_mz, precursor_charge, n_peaks_raw, expected_neutral);
    }

    let (mut mz_z1, mut intensity_deconv, detected_charges) =
        deconvolve_fragments(mz, intensity, config);

    let n_peaks_z1_original = detected_charges.iter().filter(|&&z| z == 1).count();
    let n_peaks_deconvolved = detected_charges.iter().filter(|&&z| z > 1).count();
    let mut n_peaks_after_deconv = mz_z1.len();

    if config.deisotope {
        let (mz_mono, int_mono, _n_removed) =
            deisotope_spectrum(&mz_z1, &intensity_deconv, config);
        mz_z1 = mz_mono;
        intensity_deconv = int_mono;
        n_peaks_after_deconv = mz_z1.len();
    }

    let (bin_indices, bin_weights) =
        bin_spectrum(&mz_z1, &intensity_deconv, config.bin_width, true);

    if bin_indices.is_empty() {
        return VenableResult {
            n_peaks_after_deconv,
            n_peaks_z1_original,
            n_peaks_deconvolved,
            ..empty_result(precursor_mz, precursor_charge, n_peaks_raw, expected_neutral)
        };
    }

    let isolation = config.isolation_window;
    let neutral_min =
        (precursor_mz - isolation) * precursor_charge as f64 - precursor_charge as f64 * PROTON_MASS;
    let neutral_max =
        (precursor_mz + isolation) * precursor_charge as f64 - precursor_charge as f64 * PROTON_MASS;

    let sum_min = ((neutral_min + 2.0 * PROTON_MASS) / config.bin_width) as i64;
    let sum_max = ((neutral_max + 2.0 * PROTON_MASS) / config.bin_width) as i64;

    if sum_max <= sum_min {
        return VenableResult {
            n_peaks_after_deconv,
            n_peaks_z1_original,
            n_peaks_deconvolved,
            ..empty_result(precursor_mz, precursor_charge, n_peaks_raw, expected_neutral)
        };
    }

    let cc = compute_pair_sum_histogram(&bin_indices, &bin_weights, sum_min, sum_max);

    if cc.is_empty() {
        return VenableResult {
            n_peaks_after_deconv,
            n_peaks_z1_original,
            n_peaks_deconvolved,
            ..empty_result(precursor_mz, precursor_charge, n_peaks_raw, expected_neutral)
        };
    }

    let maxima_indices = find_correlation_maxima(&cc, config.noise_threshold_factor, 3);
    let noise_floor = median(&cc).max(1e-10);

    let mut candidates: Vec<PrecursorCandidate> = maxima_indices
        .iter()
        .map(|&max_idx| {
            let refined_idx = refine_with_centroid(&cc, max_idx, config.centroid_window);
            let absolute_sum = refined_idx + sum_min as f64;
            let neutral_mass = sum_bins_to_neutral_mass(absolute_sum, config.bin_width);
            let score = cc[max_idx];

            PrecursorCandidate {
                neutral_mass,
                correlation_score: score,
                confidence: score / noise_floor,
                shift_bins: absolute_sum as i64,
            }
        })
        .collect();

    candidates.sort_by(|a, b| {
        b.correlation_score
            .partial_cmp(&a.correlation_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut ms1_rank = 0;
    let mut best_ppm_error = None;
    let mut cc_snr = None;

    for (rank, candidate) in candidates.iter().enumerate() {
        let ppm_error = compute_ppm_error(candidate.neutral_mass, expected_neutral);
        if ppm_error < config.ppm_tolerance {
            ms1_rank = rank + 1;
            best_ppm_error = Some(ppm_error);
            cc_snr = Some(candidate.confidence);
            break;
        }
    }

    let n_candidates = candidates.len();

    VenableResult {
        precursor_idx: -1,
        precursor_mz,
        precursor_charge,
        n_peaks_raw,
        n_peaks_after_deconv,
        n_peaks_z1_original,
        n_peaks_deconvolved,
        expected_neutral_mass: expected_neutral,
        candidates,
        matches_ms1: ms1_rank > 0,
        ms1_rank,
        ppm_error: best_ppm_error,
        is_chimeric: n_candidates >= 2,
        n_candidates,
        cc_snr,
    }
}

fn analyze_hdf_file(
    hdf_path: &PathBuf,
    config: &VenableConfig,
    frag_charge_filter: Option<i32>,
) -> Result<(FileStats, Vec<VenableResult>)> {
    let file = H5File::open(hdf_path).context("Failed to open HDF5 file")?;

    let library = file
        .group("library")
        .context("No 'library' group in HDF5 file")?;
    let precursor_df = library
        .group("precursor_df")
        .context("No 'precursor_df' group")?;
    let fragment_df = library
        .group("fragment_df")
        .context("No 'fragment_df' group")?;

    let starts: Vec<i64> = precursor_df
        .dataset("flat_frag_start_idx")?
        .read_1d()?
        .to_vec();
    let stops: Vec<i64> = precursor_df
        .dataset("flat_frag_stop_idx")?
        .read_1d()?
        .to_vec();
    let precursor_mzs: Vec<f64> = precursor_df.dataset("precursor_mz")?.read_1d()?.to_vec();
    let charges: Vec<i32> = precursor_df.dataset("charge")?.read_1d()?.to_vec();

    let mz_all: Vec<f64> = fragment_df.dataset("mz")?.read_1d()?.to_vec();
    let intensity_all: Vec<f64> = fragment_df.dataset("intensity")?.read_1d()?.to_vec();

    let frag_charges_all: Option<Vec<i32>> = fragment_df
        .dataset("charge")
        .ok()
        .map(|ds| ds.read_1d().map(|a| a.to_vec()).unwrap_or_default());

    let n_precursors = starts.len();
    let mut results: Vec<VenableResult> = Vec::with_capacity(n_precursors);

    for i in 0..n_precursors {
        if i % 500 == 0 {
            debug!("Processing precursor {}/{}", i, n_precursors);
        }

        let start = starts[i] as usize;
        let stop = stops[i] as usize;

        if stop <= start {
            continue;
        }

        let mut mz_slice: Vec<f64> = mz_all[start..stop].to_vec();
        let mut intensity_slice: Vec<f64> = intensity_all[start..stop].to_vec();

        if let (Some(filter_charge), Some(ref frag_charges)) =
            (frag_charge_filter, &frag_charges_all)
        {
            let frag_charges_slice = &frag_charges[start..stop];
            let mask: Vec<bool> = frag_charges_slice
                .iter()
                .map(|&c| c == filter_charge)
                .collect();

            mz_slice = mz_slice
                .iter()
                .zip(mask.iter())
                .filter(|(_, &m)| m)
                .map(|(&v, _)| v)
                .collect();
            intensity_slice = intensity_slice
                .iter()
                .zip(mask.iter())
                .filter(|(_, &m)| m)
                .map(|(&v, _)| v)
                .collect();
        }

        if mz_slice.len() < 2 {
            continue;
        }

        let mut result = analyze_spectrum_venable(
            &mz_slice,
            &intensity_slice,
            precursor_mzs[i],
            charges[i],
            config,
        );
        result.precursor_idx = i as i64;
        results.push(result);
    }

    let n_total = results.len();
    let n_analyzed = results.iter().filter(|r| r.n_peaks_raw >= 2).count();
    let n_matching = results.iter().filter(|r| r.matches_ms1).count();
    let n_chimeric = results.iter().filter(|r| r.is_chimeric).count();

    let top1 = results.iter().filter(|r| r.ms1_rank == 1).count();
    let top3 = results
        .iter()
        .filter(|r| (1..=3).contains(&r.ms1_rank))
        .count();
    let top5 = results
        .iter()
        .filter(|r| (1..=5).contains(&r.ms1_rank))
        .count();
    let top10 = results.iter().filter(|r| r.ms1_rank > 0).count();

    let ppm_errors: Vec<f64> = results.iter().filter_map(|r| r.ppm_error).collect();
    let cc_snr_values: Vec<f64> = results.iter().filter_map(|r| r.cc_snr).collect();

    let mut charge_distribution: HashMap<i32, usize> = HashMap::new();
    for r in &results {
        *charge_distribution.entry(r.precursor_charge).or_insert(0) += 1;
    }

    let mut rank_distribution: HashMap<usize, usize> = HashMap::new();
    for r in &results {
        if r.ms1_rank > 0 {
            *rank_distribution.entry(r.ms1_rank).or_insert(0) += 1;
        }
    }

    let accuracy = |count: usize| -> f64 {
        if n_analyzed > 0 { count as f64 / n_analyzed as f64 } else { 0.0 }
    };

    let stats = FileStats {
        file_path: hdf_path.display().to_string(),
        n_precursors: n_total,
        n_precursors_analyzed: n_analyzed,
        n_precursors_matching_ms1: n_matching,
        n_precursors_chimeric: n_chimeric,
        top1_accuracy: accuracy(top1),
        top3_accuracy: accuracy(top3),
        top5_accuracy: accuracy(top5),
        top10_accuracy: accuracy(top10),
        median_ppm_error: if ppm_errors.is_empty() { None } else { Some(median(&ppm_errors)) },
        mean_ppm_error: if ppm_errors.is_empty() { None } else { Some(mean(&ppm_errors)) },
        median_cc_snr: if cc_snr_values.is_empty() { None } else { Some(median(&cc_snr_values)) },
        ppm_errors,
        cc_snr_values,
        charge_distribution,
        rank_distribution,
    };

    Ok((stats, results))
}

fn write_summary_csv(stats: &FileStats, output_path: &PathBuf) -> Result<()> {
    let mut wtr = Writer::from_path(output_path)?;

    wtr.write_record([
        "file",
        "n_precursors",
        "n_analyzed",
        "n_matching_ms1",
        "n_chimeric",
        "top1_accuracy",
        "top3_accuracy",
        "top5_accuracy",
        "top10_accuracy",
        "median_ppm_error",
        "mean_ppm_error",
        "median_cc_snr",
        "chimeric_rate",
    ])?;

    let chimeric_rate = if stats.n_precursors_analyzed > 0 {
        format!(
            "{:.2}%",
            stats.n_precursors_chimeric as f64 / stats.n_precursors_analyzed as f64 * 100.0
        )
    } else {
        "N/A".to_string()
    };

    wtr.write_record([
        &stats.file_path,
        &stats.n_precursors.to_string(),
        &stats.n_precursors_analyzed.to_string(),
        &stats.n_precursors_matching_ms1.to_string(),
        &stats.n_precursors_chimeric.to_string(),
        &format!("{:.2}%", stats.top1_accuracy * 100.0),
        &format!("{:.2}%", stats.top3_accuracy * 100.0),
        &format!("{:.2}%", stats.top5_accuracy * 100.0),
        &format!("{:.2}%", stats.top10_accuracy * 100.0),
        &stats
            .median_ppm_error
            .map_or("".to_string(), |v| format!("{:.2}", v)),
        &stats
            .mean_ppm_error
            .map_or("".to_string(), |v| format!("{:.2}", v)),
        &stats
            .median_cc_snr
            .map_or("".to_string(), |v| format!("{:.2}", v)),
        &chimeric_rate,
    ])?;

    wtr.flush()?;
    Ok(())
}

fn write_per_precursor_csv(results: &[VenableResult], output_path: &PathBuf) -> Result<()> {
    let mut wtr = Writer::from_path(output_path)?;

    wtr.write_record([
        "precursor_idx",
        "precursor_mz",
        "precursor_charge",
        "n_peaks_raw",
        "n_peaks_after_deconv",
        "n_peaks_z1_original",
        "n_peaks_deconvolved",
        "expected_neutral_mass",
        "matches_ms1",
        "ms1_rank",
        "ppm_error",
        "is_chimeric",
        "n_candidates",
        "cc_snr",
        "candidate_1_mass",
        "candidate_1_score",
        "candidate_1_confidence",
        "candidate_2_mass",
        "candidate_2_score",
        "candidate_2_confidence",
        "candidate_3_mass",
        "candidate_3_score",
        "candidate_3_confidence",
    ])?;

    for r in results {
        let mut row = vec![
            r.precursor_idx.to_string(),
            format!("{:.6}", r.precursor_mz),
            r.precursor_charge.to_string(),
            r.n_peaks_raw.to_string(),
            r.n_peaks_after_deconv.to_string(),
            r.n_peaks_z1_original.to_string(),
            r.n_peaks_deconvolved.to_string(),
            format!("{:.6}", r.expected_neutral_mass),
            r.matches_ms1.to_string(),
            r.ms1_rank.to_string(),
            r.ppm_error.map_or("".to_string(), |v| format!("{:.4}", v)),
            r.is_chimeric.to_string(),
            r.n_candidates.to_string(),
            r.cc_snr.map_or("".to_string(), |v| format!("{:.4}", v)),
        ];

        for i in 0..3 {
            if let Some(c) = r.candidates.get(i) {
                row.push(format!("{:.6}", c.neutral_mass));
                row.push(format!("{:.6}", c.correlation_score));
                row.push(format!("{:.4}", c.confidence));
            } else {
                row.push(String::new());
                row.push(String::new());
                row.push(String::new());
            }
        }

        wtr.write_record(&row)?;
    }

    wtr.flush()?;
    Ok(())
}

fn write_markdown_report(
    stats: &FileStats,
    results: &[VenableResult],
    output_path: &PathBuf,
    config: &VenableConfig,
) -> Result<()> {
    let mut file = fs::File::create(output_path)?;

    let n_analyzed = stats.n_precursors_analyzed;
    let chimeric_pct = if n_analyzed > 0 {
        stats.n_precursors_chimeric as f64 / n_analyzed as f64 * 100.0
    } else {
        0.0
    };

    writeln!(file, "# Venable Cross-Correlation Report")?;
    writeln!(file)?;
    writeln!(file, "- Input: `{}`", stats.file_path)?;
    writeln!(file, "- Generated: {}", Local::now().format("%Y-%m-%dT%H:%M:%S"))?;
    writeln!(file)?;
    writeln!(file, "## Parameters")?;
    writeln!(file, "- Bin width: {} Da", config.bin_width)?;
    writeln!(file, "- Centroid window: {} bins", config.centroid_window)?;
    writeln!(file, "- Noise threshold factor: {}x median", config.noise_threshold_factor)?;
    writeln!(file, "- Isolation window: +/- {} Da", config.isolation_window)?;
    writeln!(file, "- PPM tolerance: {}", config.ppm_tolerance)?;
    writeln!(file, "- Max fragment charge: {}", config.max_fragment_charge)?;
    writeln!(file)?;
    writeln!(file, "## Summary")?;
    writeln!(file)?;
    writeln!(file, "| Metric | Value |")?;
    writeln!(file, "| --- | --- |")?;
    writeln!(file, "| Total precursors | {} |", stats.n_precursors)?;
    writeln!(file, "| Analyzed (>=2 peaks) | {} |", n_analyzed)?;
    writeln!(file, "| **Top-1 Accuracy** | **{:.1}%** |", stats.top1_accuracy * 100.0)?;
    writeln!(file, "| Top-3 Accuracy | {:.1}% |", stats.top3_accuracy * 100.0)?;
    writeln!(file, "| Top-5 Accuracy | {:.1}% |", stats.top5_accuracy * 100.0)?;
    writeln!(file, "| Top-10 Accuracy | {:.1}% |", stats.top10_accuracy * 100.0)?;
    writeln!(file, "| Chimeric (>=2 candidates) | {} ({:.1}%) |", stats.n_precursors_chimeric, chimeric_pct)?;

    if let Some(ppm) = stats.median_ppm_error {
        writeln!(file, "| Median PPM Error | {:.2} |", ppm)?;
    }
    if let Some(ppm) = stats.mean_ppm_error {
        writeln!(file, "| Mean PPM Error | {:.2} |", ppm)?;
    }
    if let Some(snr) = stats.median_cc_snr {
        writeln!(file, "| Median CC SNR | {:.2} |", snr)?;
    }

    writeln!(file)?;
    writeln!(file, "## Accuracy by Precursor Charge")?;
    writeln!(file)?;
    writeln!(file, "| Charge | Count | Top-1 Accuracy |")?;
    writeln!(file, "| --- | --- | --- |")?;

    let mut charges: Vec<i32> = stats.charge_distribution.keys().copied().collect();
    charges.sort();

    for charge in charges {
        let count = stats.charge_distribution.get(&charge).unwrap_or(&0);
        let charge_results: Vec<&VenableResult> = results
            .iter()
            .filter(|r| r.precursor_charge == charge)
            .collect();
        let charge_top1 = charge_results.iter().filter(|r| r.ms1_rank == 1).count();
        let charge_analyzed = charge_results.iter().filter(|r| r.n_peaks_raw >= 2).count();
        let acc = if charge_analyzed > 0 {
            charge_top1 as f64 / charge_analyzed as f64 * 100.0
        } else {
            0.0
        };
        writeln!(file, "| z={} | {} | {:.1}% |", charge, count, acc)?;
    }

    Ok(())
}

#[derive(Parser, Debug)]
#[command(name = "venable_cross_correlation")]
#[command(about = "Venable cross-correlation for MS2 precursor mass inference")]
struct Args {
    #[arg(long, default_value = "/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.7")]
    input_dir: PathBuf,

    #[arg(long)]
    input_file: Option<PathBuf>,

    #[arg(long, default_value = "outputs")]
    output_dir: PathBuf,

    #[arg(long, default_value = "0.02")]
    bin_width: f64,

    #[arg(long, default_value = "3")]
    centroid_window: usize,

    #[arg(long, default_value = "2.0")]
    noise_threshold: f64,

    #[arg(long, default_value = "2.0")]
    isolation_window: f64,

    #[arg(long, default_value = "20.0")]
    ppm_tolerance: f64,

    #[arg(long, default_value = "3")]
    max_frag_charge: i32,

    #[arg(long, default_value = "1")]
    frag_charge: i32,

    #[arg(long)]
    deisotope: bool,
}

fn list_hdf_files(input_dir: &PathBuf, input_file: &Option<PathBuf>) -> Result<Vec<PathBuf>> {
    if let Some(file) = input_file {
        if !file.is_file() {
            anyhow::bail!("Input file not found: {:?}", file);
        }
        return Ok(vec![file.clone()]);
    }

    if !input_dir.is_dir() {
        anyhow::bail!("Input directory not found: {:?}", input_dir);
    }

    let mut files: Vec<PathBuf> = fs::read_dir(input_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .map_or(false, |ext| ext == "hdf" || ext == "h5")
        })
        .collect();

    files.sort();
    Ok(files)
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let args = Args::parse();

    let config = VenableConfig {
        bin_width: args.bin_width,
        centroid_window: args.centroid_window,
        noise_threshold_factor: args.noise_threshold,
        isolation_window: args.isolation_window,
        ppm_tolerance: args.ppm_tolerance,
        max_fragment_charge: args.max_frag_charge,
        deisotope: args.deisotope,
        ..Default::default()
    };

    let frag_charge_filter = if args.frag_charge > 0 {
        Some(args.frag_charge)
    } else {
        None
    };

    info!("Configuration: {:?}", config);
    info!("Fragment charge filter: {:?}", frag_charge_filter);

    fs::create_dir_all(&args.output_dir)?;

    let hdf_files = list_hdf_files(&args.input_dir, &args.input_file)?;
    if hdf_files.is_empty() {
        warn!("No HDF files found in {:?}", args.input_dir);
        return Ok(());
    }

    for hdf_path in &hdf_files {
        info!("Processing {:?}", hdf_path);

        match analyze_hdf_file(hdf_path, &config, frag_charge_filter) {
            Ok((stats, results)) => {
                info!(
                    "File summary: precursors={}, top1={:.1}%, top3={:.1}%, chimeric={:.1}%",
                    stats.n_precursors,
                    stats.top1_accuracy * 100.0,
                    stats.top3_accuracy * 100.0,
                    if stats.n_precursors_analyzed > 0 {
                        stats.n_precursors_chimeric as f64 / stats.n_precursors_analyzed as f64
                            * 100.0
                    } else {
                        0.0
                    }
                );

                let stem = hdf_path.file_stem().unwrap_or_default().to_string_lossy();

                write_summary_csv(
                    &stats,
                    &args.output_dir.join(format!("venable_summary_{}.csv", stem)),
                )?;
                write_per_precursor_csv(
                    &results,
                    &args
                        .output_dir
                        .join(format!("venable_per_precursor_{}.csv", stem)),
                )?;
                write_markdown_report(
                    &stats,
                    &results,
                    &args
                        .output_dir
                        .join(format!("venable_report_{}.md", stem)),
                    &config,
                )?;
            }
            Err(e) => {
                warn!("Failed to analyze {:?}: {:?}", hdf_path, e);
            }
        }
    }

    info!("Wrote outputs to {:?}", args.output_dir);
    Ok(())
}
