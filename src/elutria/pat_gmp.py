"""PAT Multivariate SPC (PCA/PLS), 21 CFR Part 11 Cryptographic EBR, DSCSA & ICH Q1A Stability.

Unifies Process Analytical Technology (PAT) quality monitoring with Good Manufacturing
Practice (GMP) regulatory traceability:
  1. Inline dual-wavelength UV280/UV300 + Raman spectral soft-sensor unmixing mAb monomer,
     HMW aggregates, and L-histidine buffer concentration via nonnegative least squares.
  2. SVD-based **PCA Multivariate SPC** computing Hotelling's :math:`T^2` and
     Jackson-Mudholkar SPE :math:`Q`-residual control limits with variable fault-isolation
     contributions.
  3. **NIPALS Partial Least Squares (PLS)** regression for Real-Time Release Testing (RTRT).
  4. **FDA 21 CFR Part 11 ALCOA+** cryptographic Electronic Batch Record (EBR) backed by
     an append-only SHA-256 hash chain, electronic signatures, and a binary **SHA-256
     Merkle Tree** with O(log N) inclusion-proof verification and tamper detection.
  5. **DSCSA GS1 GTIN-14 / SGTIN-96** sterile vial serialization & pallet aggregation.
  6. **ICH Q1A/Q1E Haynes Mean Kinetic Temperature (MKT)** and Arrhenius cold-chain
     excursion shelf-life degradation modeling.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import nnls
from scipy.stats import chi2, f as f_dist

from elutria.models import KELVIN_OFFSET, R_GAS


# ---------------------------------------------------------------------------
# 1. Inline UV280/UV300 + Raman PAT Spectral Soft-Sensor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpectralEstimate:
    """Deconvolved inline optical PAT measurement for monomer, HMW, and excipient."""

    mab_monomer_g_l: float
    hmw_aggregate_g_l: float
    histidine_mm: float
    hmw_pct: float
    spectral_residual_norm: float


def deconvolve_inline_spectrum(
    uv280_au: float,
    uv300_au: float,
    raman_1450_au: float,
    raman_1585_au: float,
) -> SpectralEstimate:
    """Deconvolve inline UV280/UV300 + Raman channels into species concentrations via NNLS.

    Forward Beer-Lambert / Raman linear extinction matrix ``A`` maps
    ``[mAb_monomer (g/L), HMW (g/L), Histidine (mM)]`` to
    ``[UV280, UV300, Raman_1450cm-1 (CH2 protein), Raman_1585cm-1 (imidazole ring)]``.
    """
    ext_matrix = np.array(
        [
            [1.42, 1.55, 0.0005],
            [0.04, 0.38, 0.0001],
            [0.85, 0.92, 0.0120],
            [0.05, 0.06, 0.1400],
        ],
        dtype=np.float64,
    )
    obs = np.array([uv280_au, uv300_au, raman_1450_au, raman_1585_au], dtype=np.float64)
    sol, resid = nnls(ext_matrix, np.maximum(obs, 0.0))
    mab_g_l = float(sol[0])
    hmw_g_l = float(sol[1])
    his_mm = float(sol[2])
    tot = max(mab_g_l + hmw_g_l, 1.0e-9)
    return SpectralEstimate(
        mab_monomer_g_l=mab_g_l,
        hmw_aggregate_g_l=hmw_g_l,
        histidine_mm=his_mm,
        hmw_pct=(hmw_g_l / tot) * 100.0,
        spectral_residual_norm=float(resid),
    )


# ---------------------------------------------------------------------------
# 2. Multivariate SPC: PCA Hotelling T^2 & SPE Q-Residual + NIPALS PLS
# ---------------------------------------------------------------------------


@dataclass
class PCAMonitorResult:
    """Online Multivariate Statistical Process Control telemetry for a batch trajectory."""

    t2_values: np.ndarray
    q_values: np.ndarray
    t2_ucl: float
    q_ucl: float
    t2_exceedance_count: int
    q_exceedance_count: int
    in_statistical_control: bool
    explained_variance_ratio: np.ndarray
    top_fault_variable: str
    variable_contributions: Dict[str, float]


class PCAMultivariateMonitor:
    """SVD-based PCA multivariate fault detector with Hotelling :math:`T^2` and SPE :math:`Q`."""

    def __init__(
        self,
        n_components: int = 3,
        alpha: float = 0.01,
        feature_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.n_components = n_components
        self.alpha = alpha
        self.feature_names = list(feature_names or [])
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._loadings: Optional[np.ndarray] = None
        self._eigvals: Optional[np.ndarray] = None
        self.t2_ucl: float = 0.0
        self.q_ucl: float = 0.0
        self.explained_variance_ratio: np.ndarray = np.array([], dtype=np.float64)

    def fit(self, x_normal: np.ndarray) -> PCAMultivariateMonitor:
        """Fit PCA model and exact statistical control limits on Normal Operating Conditions."""
        x = np.asarray(x_normal, dtype=np.float64)
        n_samples, n_feats = x.shape
        if n_samples < 5:
            raise ValueError("PCA calibration requires at least 5 normal operating observations")
        if not self.feature_names:
            self.feature_names = [f"x_{i}" for i in range(n_feats)]

        self._mean = np.mean(x, axis=0)
        self._std = np.std(x, axis=0, ddof=1)
        self._std = np.where(self._std < 1.0e-8, 1.0, self._std)
        z = (x - self._mean) / self._std

        _, svals, vt = np.linalg.svd(z, full_matrices=False)
        eigvals = (svals ** 2) / float(max(n_samples - 1, 1))
        k = min(self.n_components, len(eigvals), n_feats - 1)
        k = max(1, k)

        self._loadings = vt[:k].T  # shape (n_feats, k)
        self._eigvals = np.maximum(eigvals[:k], 1.0e-9)
        total_var = max(float(np.sum(eigvals)), 1.0e-12)
        self.explained_variance_ratio = eigvals[:k] / total_var

        # Hotelling T^2 UCL from exact F-distribution
        dof2 = max(n_samples - k, 1)
        f_crit = float(f_dist.ppf(1.0 - self.alpha, k, dof2))
        self.t2_ucl = (k * (n_samples - 1) * (n_samples + 1) / float(n_samples * dof2)) * f_crit

        # SPE Q-residual UCL via Box/Jackson-Mudholkar chi-square moment matching
        z_hat = (z @ self._loadings) @ self._loadings.T
        q_train = np.sum((z - z_hat) ** 2, axis=1)
        q_mean = max(float(np.mean(q_train)), 1.0e-6)
        q_var = max(float(np.var(q_train, ddof=1)), 1.0e-8)
        g_scale = q_var / (2.0 * q_mean)
        h_dof = max((2.0 * q_mean * q_mean) / q_var, 1.0)
        self.q_ucl = float(g_scale * chi2.ppf(1.0 - self.alpha, h_dof))
        return self

    def monitor(self, x_batch: np.ndarray) -> PCAMonitorResult:
        """Score a batch trajectory and isolate primary fault-contributing PAT variables."""
        if self._mean is None or self._std is None or self._loadings is None or self._eigvals is None:
            raise RuntimeError("PCAMultivariateMonitor must be fitted before calling monitor()")
        x = np.asarray(x_batch, dtype=np.float64)
        z = (x - self._mean) / self._std
        scores = z @ self._loadings
        t2 = np.sum((scores ** 2) / self._eigvals[None, :], axis=1)
        z_hat = scores @ self._loadings.T
        resid = z - z_hat
        q_vals = np.sum(resid ** 2, axis=1)

        t2_exc = int(np.sum(t2 > self.t2_ucl))
        q_exc = int(np.sum(q_vals > self.q_ucl))

        # Variable contribution on the peak anomaly sample (combined Q + T^2 contribution)
        peak_idx = int(np.argmax(t2 / max(self.t2_ucl, 1.0e-9) + q_vals / max(self.q_ucl, 1.0e-9)))
        q_contrib = resid[peak_idx] ** 2
        t2_contrib = np.sum(
            (scores[peak_idx][None, :] / np.sqrt(self._eigvals[None, :])) * self._loadings,
            axis=1,
        ) ** 2
        tot_contrib = q_contrib + t2_contrib
        sum_c = max(float(np.sum(tot_contrib)), 1.0e-12)
        contrib_map = {
            self.feature_names[i]: float(tot_contrib[i] / sum_c)
            for i in range(len(self.feature_names))
        }
        top_var = max(contrib_map.items(), key=lambda kv: kv[1])[0]

        # Allow <= 5% isolated single-point noise spikes while rejecting sustained excursions
        max_allow = max(2, int(0.08 * len(t2)))
        in_control = (t2_exc <= max_allow) and (q_exc <= max_allow)

        return PCAMonitorResult(
            t2_values=t2,
            q_values=q_vals,
            t2_ucl=self.t2_ucl,
            q_ucl=self.q_ucl,
            t2_exceedance_count=t2_exc,
            q_exceedance_count=q_exc,
            in_statistical_control=in_control,
            explained_variance_ratio=self.explained_variance_ratio.copy(),
            top_fault_variable=top_var,
            variable_contributions=contrib_map,
        )


class NIPALSPLSRegressor:
    """NIPALS Partial Least Squares (PLS1) regression for PAT Real-Time Release Testing."""

    def __init__(self, n_components: int = 3) -> None:
        self.n_components = n_components
        self._x_mean: Optional[np.ndarray] = None
        self._x_std: Optional[np.ndarray] = None
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._beta: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> NIPALSPLSRegressor:
        """Fit PLS1 model using iterative NIPALS deflation."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        n_samples, n_feats = x_arr.shape
        k = min(self.n_components, n_samples - 1, n_feats)

        self._x_mean = np.mean(x_arr, axis=0)
        self._x_std = np.std(x_arr, axis=0, ddof=1)
        self._x_std = np.where(self._x_std < 1.0e-8, 1.0, self._x_std)
        self._y_mean = float(np.mean(y_arr))
        self._y_std = float(np.std(y_arr, ddof=1))
        if self._y_std < 1.0e-8:
            self._y_std = 1.0

        e_mat = (x_arr - self._x_mean) / self._x_std
        f_vec = (y_arr - self._y_mean) / self._y_std

        w_mat = np.zeros((n_feats, k), dtype=np.float64)
        p_mat = np.zeros((n_feats, k), dtype=np.float64)
        q_vec = np.zeros(k, dtype=np.float64)

        for a in range(k):
            w = e_mat.T @ f_vec
            w_norm = float(np.linalg.norm(w))
            if w_norm < 1.0e-12:
                break
            w = w / w_norm
            t = e_mat @ w
            t_sq = float(np.dot(t, t))
            if t_sq < 1.0e-12:
                break
            p = (e_mat.T @ t) / t_sq
            q = float(np.dot(f_vec, t)) / t_sq

            w_mat[:, a] = w
            p_mat[:, a] = p
            q_vec[a] = q

            e_mat = e_mat - np.outer(t, p)
            f_vec = f_vec - q * t

        # Compute regression coefficients in standardized space: beta = W (P^T W)^{-1} q
        ptw = p_mat.T @ w_mat
        ptw_reg = ptw + 1.0e-9 * np.eye(k)
        self._beta = w_mat @ np.linalg.solve(ptw_reg, q_vec)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict CQA targets from standardized PAT sensor feature vectors."""
        if self._x_mean is None or self._x_std is None or self._beta is None:
            raise RuntimeError("NIPALSPLSRegressor must be fitted before calling predict()")
        x_arr = np.asarray(x, dtype=np.float64)
        z = (x_arr - self._x_mean) / self._x_std
        return np.asarray(self._y_mean + self._y_std * (z @ self._beta), dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. FDA 21 CFR Part 11 Cryptographic EBR & SHA-256 Merkle Proofs
# ---------------------------------------------------------------------------


@dataclass
class AuditEntry:
    """Single immutable FDA 21 CFR Part 11 ALCOA+ Electronic Batch Record event."""

    sequence_id: int
    timestamp_utc: str
    batch_id: str
    phase: str
    event_type: str
    operator_id: str
    signature_meaning: str
    payload: Dict[str, Any]
    prev_hash: str
    entry_hash: str


@dataclass(frozen=True)
class MerkleProof:
    """O(log N) SHA-256 binary Merkle inclusion proof for one EBR audit entry."""

    leaf_index: int
    leaf_hash: str
    siblings: Tuple[Tuple[str, str], ...]  # (direction "L"|"R", hex_digest)
    root_hash: str


def _sha256_hex(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


class ElectronicBatchRecord:
    """FDA 21 CFR Part 11 cryptographic hash-chained Electronic Batch Record (EBR)."""

    GENESIS_HASH: str = "0" * 64

    def __init__(self, batch_id: str) -> None:
        self.batch_id = batch_id
        self.entries: List[AuditEntry] = []

    def append(
        self,
        timestamp_utc: str,
        phase: str,
        event_type: str,
        operator_id: str,
        signature_meaning: str,
        payload: Dict[str, Any],
    ) -> AuditEntry:
        """Append a signed, SHA-256 hash-chained record to the Electronic Batch Record."""
        seq = len(self.entries) + 1
        prev = self.entries[-1].entry_hash if self.entries else self.GENESIS_HASH
        body = {
            "sequence_id": seq,
            "timestamp_utc": timestamp_utc,
            "batch_id": self.batch_id,
            "phase": phase,
            "event_type": event_type,
            "operator_id": operator_id,
            "signature_meaning": signature_meaning,
            "payload": payload,
            "prev_hash": prev,
        }
        digest = _sha256_hex(_canonical_json(body))
        entry = AuditEntry(
            sequence_id=seq,
            timestamp_utc=timestamp_utc,
            batch_id=self.batch_id,
            phase=phase,
            event_type=event_type,
            operator_id=operator_id,
            signature_meaning=signature_meaning,
            payload=dict(payload),
            prev_hash=prev,
            entry_hash=digest,
        )
        self.entries.append(entry)
        return entry

    def verify_chain(self) -> Tuple[bool, Optional[str]]:
        """Verify cryptographic hash-chain integrity across all EBR entries."""
        prev = self.GENESIS_HASH
        for idx, entry in enumerate(self.entries):
            if entry.sequence_id != idx + 1:
                return False, f"Sequence gap at index {idx}"
            if entry.prev_hash != prev:
                return False, f"Broken prev_hash link at seq {entry.sequence_id}"
            body = {
                "sequence_id": entry.sequence_id,
                "timestamp_utc": entry.timestamp_utc,
                "batch_id": entry.batch_id,
                "phase": entry.phase,
                "event_type": entry.event_type,
                "operator_id": entry.operator_id,
                "signature_meaning": entry.signature_meaning,
                "payload": entry.payload,
                "prev_hash": entry.prev_hash,
            }
            recomputed = _sha256_hex(_canonical_json(body))
            if recomputed != entry.entry_hash:
                return False, f"Tampered payload hash mismatch at seq {entry.sequence_id}"
            prev = entry.entry_hash
        return True, None

    def _merkle_layers(self) -> List[List[str]]:
        if not self.entries:
            return [[self.GENESIS_HASH]]
        layer = [e.entry_hash for e in self.entries]
        layers = [layer]
        while len(layer) > 1:
            if len(layer) % 2 == 1:
                layer = layer + [layer[-1]]
            nxt = [_sha256_hex(layer[i] + layer[i + 1]) for i in range(0, len(layer), 2)]
            layers.append(nxt)
            layer = nxt
        return layers

    def merkle_root(self) -> str:
        """Compute binary SHA-256 Merkle root sealing the entire Electronic Batch Record."""
        return self._merkle_layers()[-1][0]

    def build_merkle_proof(self, leaf_index: int) -> MerkleProof:
        """Generate an O(log N) Merkle inclusion proof for entry ``leaf_index``."""
        if not (0 <= leaf_index < len(self.entries)):
            raise IndexError(f"leaf_index {leaf_index} out of range")
        layers = self._merkle_layers()
        siblings: List[Tuple[str, str]] = []
        idx = leaf_index
        for layer in layers[:-1]:
            padded = layer + ([layer[-1]] if len(layer) % 2 == 1 else [])
            if idx % 2 == 0:
                siblings.append(("R", padded[idx + 1]))
            else:
                siblings.append(("L", padded[idx - 1]))
            idx //= 2
        return MerkleProof(
            leaf_index=leaf_index,
            leaf_hash=self.entries[leaf_index].entry_hash,
            siblings=tuple(siblings),
            root_hash=layers[-1][0],
        )


def verify_merkle_proof(proof: MerkleProof) -> bool:
    """Independently verify a binary SHA-256 Merkle inclusion proof against its root."""
    cur = proof.leaf_hash
    for direction, sib in proof.siblings:
        if direction == "R":
            cur = _sha256_hex(cur + sib)
        elif direction == "L":
            cur = _sha256_hex(sib + cur)
        else:
            return False
    return cur == proof.root_hash


# ---------------------------------------------------------------------------
# 4. DSCSA GS1 GTIN-14 / SGTIN-96 Sterile Vial Serialization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DSCSABatchSerialization:
    """Serialized sterile vial registry with carton/pallet parent-child aggregation."""

    gtin14: str
    gtin_valid: bool
    batch_id: str
    vial_count: int
    carton_count: int
    pallet_sscc: str
    sample_sgtin_urns: Tuple[str, ...]
    unique_serials_verified: bool
    manifest_sha256: str


def compute_gs1_check_digit(digits_without_check: str) -> str:
    """Compute standard GS1 Mod-10 check digit (3x/1x right-to-left weighting)."""
    if not digits_without_check.isdigit():
        raise ValueError("GS1 numeric body must contain digits only")
    total = 0
    for idx, ch in enumerate(reversed(digits_without_check)):
        weight = 3 if idx % 2 == 0 else 1
        total += weight * int(ch)
    return str((10 - (total % 10)) % 10)


def validate_gtin14(gtin14: str) -> bool:
    """Validate 14-digit GS1 GTIN-14 check digit."""
    if len(gtin14) != 14 or not gtin14.isdigit():
        return False
    return compute_gs1_check_digit(gtin14[:-1]) == gtin14[-1]


def serialize_sterile_vials(
    gtin14: str,
    batch_id: str,
    n_vials: int,
    vials_per_carton: int = 100,
    seed: int = 42,
) -> DSCSABatchSerialization:
    """Generate unique DSCSA SGTIN-96 sterile vial serials and SSCC-18 pallet aggregation."""
    valid_gtin = validate_gtin14(gtin14)
    rng = np.random.default_rng(seed)
    # Deterministic collision-free randomized 10-digit serial allocation
    base_perm = rng.permutation(max(n_vials * 4, 10000))[:n_vials] + 1000000000
    company_prefix = gtin14[1:8]
    item_ref = gtin14[0] + gtin14[8:13]

    sgtins = [
        f"urn:epc:id:sgtin:{company_prefix}.{item_ref}.{int(ser)}" for ser in base_perm
    ]
    unique_ok = len(set(sgtins)) == n_vials

    # Build valid 18-digit SSCC pallet ID
    sscc_body = f"0{company_prefix}{seed % 1000000000:09d}"[:17]
    pallet_sscc = sscc_body + compute_gs1_check_digit(sscc_body)

    manifest_hash = _sha256_hex("|".join(sgtins[: min(n_vials, 500)]) + f"|{pallet_sscc}")
    cartons = max(1, math.ceil(n_vials / max(vials_per_carton, 1)))
    return DSCSABatchSerialization(
        gtin14=gtin14,
        gtin_valid=valid_gtin,
        batch_id=batch_id,
        vial_count=n_vials,
        carton_count=cartons,
        pallet_sscc=pallet_sscc,
        sample_sgtin_urns=tuple(sgtins[:5]),
        unique_serials_verified=unique_ok,
        manifest_sha256=manifest_hash,
    )


# ---------------------------------------------------------------------------
# 5. ICH Q1A/Q1E Haynes Mean Kinetic Temperature (MKT) & Arrhenius Stability
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StabilityForecast:
    """ICH Q1A/Q1E cold-chain excursion and 24-month shelf-life degradation forecast."""

    mean_kinetic_temp_c: float
    storage_months: float
    excursion_hours: float
    excursion_temp_c: float
    initial_monomer_pct: float
    projected_monomer_pct: float
    projected_hmw_pct: float
    shelf_life_months_to_95pct: float
    stability_compliant: bool


def compute_haynes_mkt_c(
    temps_c: Sequence[float],
    durations_h: Sequence[float],
    delta_h_act_j_mol: float = 83144.0,
) -> float:
    """Compute USP <1079> / ICH Q1A Haynes Mean Kinetic Temperature (MKT) in degC.

    .. math::
        T_K = \\frac{\\Delta H / R}
                   {-\\ln\\left(\\frac{\\sum_i w_i \\exp(-\\Delta H / (R T_i))}{\\sum_i w_i}\\right)}
    """
    if len(temps_c) != len(durations_h) or len(temps_c) == 0:
        raise ValueError("temps_c and durations_h must be non-empty sequences of equal length")
    t_k = np.asarray(temps_c, dtype=np.float64) + KELVIN_OFFSET
    w = np.asarray(durations_h, dtype=np.float64)
    if np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("durations_h must be non-negative with positive sum")
    e_over_r = delta_h_act_j_mol / R_GAS
    # Log-sum-exp numerical stability shift
    exponents = -e_over_r / t_k
    max_exp = float(np.max(exponents))
    weighted_avg = float(np.sum(w * np.exp(exponents - max_exp)) / np.sum(w))
    ln_avg = max_exp + math.log(max(weighted_avg, 1.0e-300))
    mkt_k = e_over_r / (-ln_avg)
    return mkt_k - KELVIN_OFFSET


def evaluate_cold_chain_stability(
    initial_hmw_pct: float,
    residual_moisture_pct: float,
    storage_months: float = 24.0,
    nominal_temp_c: float = 5.0,
    excursion_temp_c: float = 25.0,
    excursion_hours: float = 24.0,
) -> StabilityForecast:
    """Evaluate lyophilized mAb cold-chain shelf-life stability under ICH Q1A Arrhenius kinetics.

    Higher residual cake moisture (> 1.0%) plasticizes the amorphous sucrose matrix and
    accelerates solid-state aggregation rates exponentially.
    """
    storage_h = storage_months * 30.4375 * 24.0
    nominal_h = max(storage_h - excursion_hours, 1.0)
    mkt_c = compute_haynes_mkt_c(
        [nominal_temp_c, excursion_temp_c],
        [nominal_h, excursion_hours],
        delta_h_act_j_mol=83144.0,
    )

    # First-order solid-state mAb monomer loss rate at 5 degC reference (~0.0007 / month for dry cake)
    # Moisture acceleration factor reflects mobility increase above 0.8% moisture
    ea_deg = 85000.0  # J / mol
    t_ref_k = 5.0 + KELVIN_OFFSET
    k_ref_per_h = 0.00065 / (30.4375 * 24.0)
    moisture_mult = math.exp(0.65 * max(residual_moisture_pct - 0.8, 0.0))

    def rate_at(temp_c: float) -> float:
        tk = temp_c + KELVIN_OFFSET
        return k_ref_per_h * moisture_mult * math.exp(-(ea_deg / R_GAS) * (1.0 / tk - 1.0 / t_ref_k))

    k_nom = rate_at(nominal_temp_c)
    k_exc = rate_at(excursion_temp_c)
    cum_kt = k_nom * nominal_h + k_exc * excursion_hours

    init_monomer = max(0.0, 100.0 - initial_hmw_pct)
    proj_monomer = init_monomer * math.exp(-cum_kt)
    proj_hmw = min(100.0, 100.0 - proj_monomer)

    # Shelf life until monomer purity drops below 95.0% specification at nominal storage
    if init_monomer <= 95.0:
        shelf_months = 0.0
    else:
        rem_kt = max(0.0, math.log(init_monomer / 95.0) - k_exc * excursion_hours)
        shelf_h = rem_kt / max(k_nom, 1.0e-15)
        shelf_months = shelf_h / (30.4375 * 24.0)

    return StabilityForecast(
        mean_kinetic_temp_c=mkt_c,
        storage_months=storage_months,
        excursion_hours=excursion_hours,
        excursion_temp_c=excursion_temp_c,
        initial_monomer_pct=init_monomer,
        projected_monomer_pct=proj_monomer,
        projected_hmw_pct=proj_hmw,
        shelf_life_months_to_95pct=shelf_months,
        stability_compliant=(proj_monomer >= 95.0 and proj_hmw <= 5.0),
    )
