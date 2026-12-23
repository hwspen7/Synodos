"""Unified probabilistic speaker inference pipeline (Calibrated LLR + Dirichlet VBx-HMM).

4-stage probabilistic pipeline:
  1. EvidenceCollector         — Non-destructive extraction from Synodos segments
  2. CalibratedScorer          — Per-backend LLR + Adaptive S-Norm + duration scaling
  3. TemporalSpeakerInference  — Gap-aware HMM Forward (online) & Dirichlet VBx-EM
                                 Forward-Backward with automatic redundant-cluster pruning
  4. AbstentionGate            — Explicit posterior/margin gate preserving unknown state

Strict Synodos invariants preserved:
- Original ASR text, timestamps, and embeddings are NEVER mutated.
- Manual overrides (`speaker_override`) and verified enrolled profiles keep precedence.
- Overlap segments and short/noisy segments never corrupt speaker prototypes.
- Low-confidence observations explicitly abstain (`speaker_id=-1`) instead of
  fabricating identities.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

from speech.diarization.calibration import (
    AdaptiveSessionNormalizer,
    CalibrationProfile,
    l2_normalize,
)


def _logsumexp(values: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    arr = np.asarray(values, dtype=np.float64)
    m = np.max(arr, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True))
    if axis is None:
        return float(res.reshape(()))
    return np.squeeze(res, axis=axis)


@dataclass(frozen=True)
class SegmentEvidence:
    """Immutable acoustic/context evidence extracted from one Synodos segment."""

    index: int
    segment_id: int
    start_s: float
    end_s: float
    embedding: np.ndarray | None
    has_overlap: bool = False
    manual_speaker_id: int | None = None
    registered_speaker_id: int | None = None
    channel_activity: dict[int, float] = field(default_factory=dict)
    quality_factor: float = 1.0

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    @property
    def is_clean_prototype_eligible(self) -> bool:
        return (
            self.embedding is not None
            and not self.has_overlap
            and self.duration_s >= 1.0
            and self.quality_factor >= 0.5
        )


@dataclass(frozen=True)
class SpeakerDecision:
    """Probabilistic attribution output for one segment."""

    index: int
    segment_id: int
    speaker_id: int | None
    posterior: float
    margin: float
    entropy: float
    reason: str
    abstained: bool
    speaker_posteriors: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class InferenceConfig:
    """Backend-agnostic probabilistic inference hyperparameters."""

    max_speakers: int = 8
    stay_prob_zero_gap: float = 0.90
    stay_prob_floor: float = 0.35
    gap_decay_tau_s: float = 4.0
    # Sparse Dirichlet prior (alpha < 1) prunes redundant clusters automatically during EM.
    dirichlet_alpha: float = 0.25
    min_cluster_effective_duration_s: float = 1.5
    merge_prototype_llr_floor: float = 1.5
    # Unknown/new background state log-odds
    new_speaker_llr_prior: float = -1.25
    # VBx-EM controls
    vbx_max_iters: int = 16
    vbx_tol: float = 1e-4
    prototype_min_posterior: float = 0.75
    # Explicit abstention gate on calibrated posterior probability
    min_publish_posterior: float = 0.82
    min_publish_margin: float = 0.25
    channel_activity_weight: float = 0.35


def extract_segment_evidence(
    segments: Sequence[Mapping[str, Any]],
    *,
    sample_rate: int = 16000,
    effective_embeddings: Mapping[int, Any] | None = None,
) -> list[SegmentEvidence]:
    """Stage 1: Parse Synodos segment dicts without mutating them."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    out: list[SegmentEvidence] = []
    for idx, seg in enumerate(segments):
        seg_id = int(seg.get("id", idx))
        start_s = int(seg.get("start_sample") or 0) / sample_rate
        end_s = max(start_s, int(seg.get("end_sample") or 0) / sample_rate)
        raw_emb = effective_embeddings.get(seg_id) if effective_embeddings and seg_id in effective_embeddings else seg.get("emb")
        emb = l2_normalize(raw_emb)
        has_overlap = bool(seg.get("overlap_intervals_ms")) or bool(seg.get("is_overlap"))
        manual_id = None
        if seg.get("speaker_override") and isinstance(seg.get("speaker_id"), int) and seg["speaker_id"] > 0:
            manual_id = int(seg["speaker_id"])
        registered_id = None
        if (
            manual_id is None
            and seg.get("matched_profile_id")
            and isinstance(seg.get("speaker_id"), int)
            and seg["speaker_id"] > 0
        ):
            registered_id = int(seg["speaker_id"])
        raw_act = seg.get("nemotron_channel_activity")
        act: dict[int, float] = {}
        if isinstance(raw_act, Mapping):
            for k, v in raw_act.items():
                try:
                    cid, prob = int(k), float(v)
                    if 1 <= cid <= 16 and 0.0 <= prob <= 1.0:
                        act[cid] = prob
                except (TypeError, ValueError):
                    continue
        elif isinstance(seg.get("speaker_acoustic_channel"), int) and isinstance(seg.get("speaker_activity_score"), (int, float)):
            cid = int(seg["speaker_acoustic_channel"])
            prob = float(seg["speaker_activity_score"])
            if 1 <= cid <= 16 and 0.0 <= prob <= 1.0:
                act[cid] = prob

        quality = float(seg.get("acoustic_quality", 1.0))
        if not math.isfinite(quality):
            quality = 1.0
        out.append(
            SegmentEvidence(
                index=idx,
                segment_id=seg_id,
                start_s=start_s,
                end_s=end_s,
                embedding=emb,
                has_overlap=has_overlap,
                manual_speaker_id=manual_id,
                registered_speaker_id=registered_id,
                channel_activity=act,
                quality_factor=max(0.1, min(1.0, quality)),
            )
        )
    return out


class CalibratedScorer:
    """Stage 2: Compute calibrated LLR between an observation and speaker prototypes."""

    def __init__(
        self,
        profile: CalibrationProfile,
        normalizer: AdaptiveSessionNormalizer | None = None,
    ) -> None:
        self.profile = profile
        self.normalizer = normalizer

    def pair_llr(
        self,
        probe: np.ndarray,
        prototype: np.ndarray,
        *,
        duration_s: float,
        quality_factor: float = 1.0,
    ) -> float:
        if self.profile.plda is not None:
            raw_llr = self.profile.plda.llr(probe, prototype)
            rel = self.profile.duration_reliability(duration_s) * max(0.1, min(1.0, quality_factor))
            return float(np.clip(raw_llr * rel, -25.0, 25.0))
        if self.profile.snorm_enabled and self.normalizer is not None:
            score = self.normalizer.normalize_cosine(probe, prototype, blend=self.profile.snorm_blend)
        else:
            score = float(np.clip(np.dot(probe, prototype), -1.0, 1.0))
        return self.profile.score_to_llr(score, duration_s=duration_s, quality_factor=quality_factor)


class TemporalSpeakerInference:
    """Stage 3: Gap-aware HMM Forward (online) and Dirichlet VBx-EM Forward-Backward."""

    def __init__(
        self,
        scorer: CalibratedScorer,
        config: InferenceConfig | None = None,
    ) -> None:
        self.scorer = scorer
        self.config = config or InferenceConfig()

    def _log_transition(
        self,
        state_weights: np.ndarray,
        gap_s: float,
    ) -> np.ndarray:
        """Build [K, K] log transition matrix weighted by Dirichlet stationary prior pi."""
        k = len(state_weights)
        if k == 1:
            return np.zeros((1, 1), dtype=np.float64)
        pi = np.maximum(state_weights, 1e-8)
        pi = pi / np.sum(pi)
        dt = max(0.0, float(gap_s))
        p_stay = self.config.stay_prob_floor + (
            self.config.stay_prob_zero_gap - self.config.stay_prob_floor
        ) * math.exp(-dt / max(1e-3, self.config.gap_decay_tau_s))
        # P(z_t = j | z_{t-1} = i) = p_stay * I(i=j) + (1 - p_stay) * pi_j
        trans = (1.0 - p_stay) * pi[None, :] + p_stay * np.eye(k, dtype=np.float64)
        return np.log(np.maximum(trans, 1e-12))

    def _emission_log_likelihoods(
        self,
        evidences: Sequence[SegmentEvidence],
        speaker_ids: Sequence[int],
        prototypes: Mapping[int, np.ndarray],
        channel_bindings: Mapping[int, int] | None = None,
        *,
        include_unknown_state: bool = True,
    ) -> np.ndarray:
        t_len = len(evidences)
        n_known = len(speaker_ids)
        k_total = n_known + (1 if include_unknown_state else 0)
        emit = np.zeros((t_len, k_total), dtype=np.float64)
        id_to_col = {sid: col for col, sid in enumerate(speaker_ids)}

        for t, ev in enumerate(evidences):
            anchored = ev.manual_speaker_id or ev.registered_speaker_id
            if anchored is not None and anchored in id_to_col:
                emit[t, :] = -20.0
                emit[t, id_to_col[anchored]] = 20.0
                continue

            if ev.embedding is not None and n_known > 0:
                for col, sid in enumerate(speaker_ids):
                    emit[t, col] = self.scorer.pair_llr(
                        ev.embedding,
                        prototypes[sid],
                        duration_s=ev.duration_s,
                        quality_factor=ev.quality_factor * (0.6 if ev.has_overlap else 1.0),
                    )
            if include_unknown_state:
                emit[t, -1] = self.config.new_speaker_llr_prior

            if ev.channel_activity and channel_bindings and self.config.channel_activity_weight > 0.0:
                w = self.config.channel_activity_weight
                for ch_id, prob in ev.channel_activity.items():
                    bound_sid = channel_bindings.get(ch_id)
                    if bound_sid in id_to_col:
                        emit[t, id_to_col[bound_sid]] += w * math.log(max(prob, 1e-4))
        return emit

    def forward_backward(
        self,
        emit: np.ndarray,
        gaps_s: Sequence[float],
        state_weights: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        t_len, k = emit.shape
        if t_len == 0:
            return np.empty((0, k), dtype=np.float64), 0.0

        pi = np.maximum(state_weights, 1e-8)
        pi = pi / np.sum(pi)
        log_alpha = np.empty((t_len, k), dtype=np.float64)
        log_beta = np.zeros((t_len, k), dtype=np.float64)
        log_alpha[0] = np.log(pi) + emit[0]

        for t in range(1, t_len):
            log_trans = self._log_transition(pi, gaps_s[t - 1])
            log_alpha[t] = emit[t] + _logsumexp(log_alpha[t - 1][:, None] + log_trans, axis=0)

        log_z = float(_logsumexp(log_alpha[-1]))

        for t in range(t_len - 2, -1, -1):
            log_trans = self._log_transition(pi, gaps_s[t])
            log_beta[t] = _logsumexp(log_trans + (emit[t + 1] + log_beta[t + 1])[None, :], axis=1)

        log_gamma = log_alpha + log_beta
        log_gamma -= _logsumexp(log_gamma, axis=1)[:, None]
        return np.exp(log_gamma), log_z

    def forward_online(
        self,
        emit: np.ndarray,
        gaps_s: Sequence[float],
        state_weights: np.ndarray,
    ) -> np.ndarray:
        t_len, k = emit.shape
        if t_len == 0:
            return np.empty((0, k), dtype=np.float64)
        pi = np.maximum(state_weights, 1e-8)
        pi = pi / np.sum(pi)
        post = np.empty((t_len, k), dtype=np.float64)
        log_alpha = np.log(pi) + emit[0]
        log_alpha -= float(_logsumexp(log_alpha))
        post[0] = np.exp(log_alpha)
        for t in range(1, t_len):
            log_trans = self._log_transition(pi, gaps_s[t - 1])
            log_alpha = emit[t] + _logsumexp(log_alpha[:, None] + log_trans, axis=0)
            log_alpha -= float(_logsumexp(log_alpha))
            post[t] = np.exp(log_alpha)
        return post

    def _initialize_overcomplete_candidates(
        self,
        evidences: Sequence[SegmentEvidence],
        initial_prototypes: Mapping[int, np.ndarray] | None = None,
    ) -> tuple[dict[int, np.ndarray], set[int]]:
        """Initialize anchored prototypes + over-complete farthest-first candidates.

        Redundant candidates are automatically pruned by the sparse Dirichlet
        prior during VBx-EM rather than relying on greedy birth thresholds.
        """
        prototypes: dict[int, np.ndarray] = {}
        anchored_ids: set[int] = set()

        if initial_prototypes:
            for sid, vec in initial_prototypes.items():
                unit = l2_normalize(vec)
                if unit is not None and sid > 0:
                    prototypes[int(sid)] = unit
                    anchored_ids.add(int(sid))

        anchor_buckets: dict[int, list[np.ndarray]] = {}
        for ev in evidences:
            anchored = ev.manual_speaker_id or ev.registered_speaker_id
            if anchored is not None and ev.embedding is not None and not ev.has_overlap:
                anchor_buckets.setdefault(anchored, []).append(ev.embedding)
        for sid, vecs in anchor_buckets.items():
            anchored_ids.add(sid)
            if sid not in prototypes:
                mean_vec = l2_normalize(np.mean(np.vstack(vecs), axis=0))
                if mean_vec is not None:
                    prototypes[sid] = mean_vec

        clean = [ev for ev in evidences if ev.is_clean_prototype_eligible and ev.embedding is not None]
        if not clean:
            return prototypes, anchored_ids

        # Farthest-first deterministic over-complete seeding up to max_speakers.
        target_k = min(self.config.max_speakers, max(len(prototypes), min(len(clean), self.config.max_speakers)))
        next_sid = (max(prototypes) + 1) if prototypes else 1
        clean_vecs = np.vstack([ev.embedding for ev in clean if ev.embedding is not None])

        if not prototypes:
            # First seed = longest clean utterance for stability.
            first_idx = int(np.argmax([ev.duration_s for ev in clean]))
            prototypes[next_sid] = clean_vecs[first_idx]
            next_sid += 1

        while len(prototypes) < target_k:
            proto_mat = np.vstack(list(prototypes.values()))
            max_sim = np.max(clean_vecs @ proto_mat.T, axis=1)
            farthest_idx = int(np.argmin(max_sim))
            # Stop seeding if every clean sample is already strongly explained by an existing seed.
            farthest_ev = clean[farthest_idx]
            best_llr = max(
                self.scorer.pair_llr(clean_vecs[farthest_idx], p, duration_s=farthest_ev.duration_s)
                for p in prototypes.values()
            )
            if best_llr > self.config.merge_prototype_llr_floor:
                break
            prototypes[next_sid] = clean_vecs[farthest_idx]
            next_sid += 1

        return prototypes, anchored_ids

    def _prune_and_merge_clusters(
        self,
        speaker_ids: list[int],
        prototypes: dict[int, np.ndarray],
        anchored_ids: set[int],
        evidences: Sequence[SegmentEvidence],
        gamma: np.ndarray,
        dirichlet_weights: np.ndarray,
    ) -> tuple[list[int], dict[int, np.ndarray], np.ndarray, bool]:
        """Prune zero-mass Dirichlet components and merge collapsed duplicate prototypes."""
        changed = False
        keep_cols: list[int] = []

        # 1. Prune unanchored clusters whose effective clean duration or Dirichlet mass collapsed.
        for col, sid in enumerate(speaker_ids):
            if sid in anchored_ids:
                keep_cols.append(col)
                continue
            eff_dur = sum(
                ev.duration_s * float(gamma[t, col])
                for t, ev in enumerate(evidences)
                if ev.is_clean_prototype_eligible
            )
            if dirichlet_weights[col] > 1e-4 and eff_dur >= self.config.min_cluster_effective_duration_s:
                keep_cols.append(col)
            else:
                changed = True

        if not keep_cols:
            # Only retain the strongest cluster if it has real corroborated duration;
            # otherwise abstain rather than fabricating a speaker from noise.
            eff_durs = [
                sum(
                    ev.duration_s * float(gamma[t, col])
                    for t, ev in enumerate(evidences)
                    if ev.is_clean_prototype_eligible
                )
                for col in range(len(speaker_ids))
            ]
            best_col = int(np.argmax(eff_durs)) if eff_durs else -1
            if best_col >= 0 and eff_durs[best_col] >= self.config.min_cluster_effective_duration_s:
                keep_cols = [best_col]
                changed = len(speaker_ids) > 1
            else:
                return [], {}, np.empty(0, dtype=np.float64), True

        kept_ids = [speaker_ids[c] for c in keep_cols]
        kept_weights = np.array([dirichlet_weights[c] for c in keep_cols], dtype=np.float64)
        kept_protos = {sid: prototypes[sid] for sid in kept_ids}

        # 2. Merge unanchored pairs whose prototypes converged above merge_prototype_llr_floor.
        merged_away: set[int] = set()
        for i, sid_a in enumerate(kept_ids):
            if sid_a in merged_away:
                continue
            for sid_b in kept_ids[i + 1 :]:
                if sid_b in merged_away:
                    continue
                if sid_a in anchored_ids and sid_b in anchored_ids:
                    continue
                pair_llr = self.scorer.pair_llr(kept_protos[sid_a], kept_protos[sid_b], duration_s=3.0)
                if pair_llr >= self.config.merge_prototype_llr_floor:
                    # Keep anchored or earlier speaker ID.
                    drop = sid_b if sid_b not in anchored_ids else sid_a
                    keep = sid_a if drop == sid_b else sid_b
                    blended = l2_normalize(kept_protos[keep] + kept_protos[drop])
                    if blended is not None:
                        kept_protos[keep] = blended
                    merged_away.add(drop)
                    changed = True

        if merged_away:
            final_ids = [sid for sid in kept_ids if sid not in merged_away]
            final_weights = np.array(
                [w for sid, w in zip(kept_ids, kept_weights) if sid not in merged_away],
                dtype=np.float64,
            )
            final_protos = {sid: kept_protos[sid] for sid in final_ids}
            return final_ids, final_protos, final_weights, True

        return kept_ids, kept_protos, kept_weights, changed

    def infer(
        self,
        evidences: Sequence[SegmentEvidence],
        *,
        initial_prototypes: Mapping[int, np.ndarray] | None = None,
        channel_bindings: Mapping[int, int] | None = None,
        mode: str = "vbx_hmm",
    ) -> tuple[list[int], np.ndarray, dict[int, np.ndarray]]:
        """Run causal online Forward filtering or Dirichlet-pruned VBx-HMM EM."""
        if not evidences:
            return [], np.empty((0, 0), dtype=np.float64), {}
        prototypes, anchored_ids = self._initialize_overcomplete_candidates(evidences, initial_prototypes)
        speaker_ids = sorted(prototypes)
        if not speaker_ids:
            return [], np.ones((len(evidences), 1), dtype=np.float64), {}

        gaps_s = [
            max(0.0, evidences[t].start_s - evidences[t - 1].end_s)
            for t in range(1, len(evidences))
        ]

        # Stationary weights: known clusters + 1 unknown state.
        known_weights = np.ones(len(speaker_ids), dtype=np.float64)
        unknown_weight = 0.20

        if mode == "online":
            state_weights = np.append(known_weights, unknown_weight)
            emit = self._emission_log_likelihoods(
                evidences, speaker_ids, prototypes, channel_bindings, include_unknown_state=True
            )
            gamma = self.forward_online(emit, gaps_s, state_weights)
            return speaker_ids, gamma, prototypes

        prev_log_z = -math.inf
        gamma = np.empty((len(evidences), len(speaker_ids) + 1), dtype=np.float64)

        for _ in range(self.config.vbx_max_iters):
            state_weights = np.append(known_weights, unknown_weight)
            emit = self._emission_log_likelihoods(
                evidences, speaker_ids, prototypes, channel_bindings, include_unknown_state=True
            )
            gamma, log_z = self.forward_backward(emit, gaps_s, state_weights)

            # Dirichlet MAP M-step on mixture weights: pi_k ~ max(0, N_k + alpha - 1)
            eff_counts = np.zeros(len(speaker_ids), dtype=np.float64)
            for col, sid in enumerate(speaker_ids):
                weighted_sum = np.zeros_like(prototypes[sid])
                weight_total = 0.0
                for t, ev in enumerate(evidences):
                    if not ev.is_clean_prototype_eligible or ev.embedding is None:
                        continue
                    post = float(gamma[t, col])
                    eff_counts[col] += post
                    if post >= self.config.prototype_min_posterior:
                        w = post * min(ev.duration_s, 6.0) * ev.quality_factor
                        weighted_sum += w * ev.embedding
                        weight_total += w
                if weight_total > 0.0:
                    blended = l2_normalize(weighted_sum + 0.5 * prototypes[sid])
                    if blended is not None:
                        prototypes[sid] = blended

            updated_weights = np.maximum(0.0, eff_counts + self.config.dirichlet_alpha - 1.0)
            # Keep anchored speakers alive even with few observations.
            for col, sid in enumerate(speaker_ids):
                if sid in anchored_ids and updated_weights[col] < 0.25:
                    updated_weights[col] = 0.25

            speaker_ids, prototypes, known_weights, pruned = self._prune_and_merge_clusters(
                speaker_ids, prototypes, anchored_ids, evidences, gamma, updated_weights
            )
            if not speaker_ids:
                return [], np.ones((len(evidences), 1), dtype=np.float64), {}
            if pruned:
                prev_log_z = -math.inf
                continue
            if abs(log_z - prev_log_z) < self.config.vbx_tol:
                break
            prev_log_z = log_z

        # Final E-step with converged, pruned speaker set.
        state_weights = np.append(known_weights, unknown_weight)
        emit = self._emission_log_likelihoods(
            evidences, speaker_ids, prototypes, channel_bindings, include_unknown_state=True
        )
        gamma, _ = self.forward_backward(emit, gaps_s, state_weights)

        # Compact anonymous speaker IDs to stable 1..K ordering (keeping anchored IDs untouched).
        if not anchored_ids:
            remapped_ids = list(range(1, len(speaker_ids) + 1))
            remapped_protos = {new_id: prototypes[old_id] for new_id, old_id in zip(remapped_ids, speaker_ids)}
            return remapped_ids, gamma, remapped_protos
        return speaker_ids, gamma, prototypes


class AbstentionGate:
    """Stage 4: Map calibrated posteriors to final speaker IDs or explicit abstention."""

    def __init__(self, config: InferenceConfig | None = None) -> None:
        self.config = config or InferenceConfig()

    def decide(
        self,
        evidences: Sequence[SegmentEvidence],
        speaker_ids: Sequence[int],
        gamma: np.ndarray,
    ) -> list[SpeakerDecision]:
        decisions: list[SpeakerDecision] = []
        n_known = len(speaker_ids)

        for t, ev in enumerate(evidences):
            if ev.manual_speaker_id is not None:
                decisions.append(
                    SpeakerDecision(
                        index=ev.index,
                        segment_id=ev.segment_id,
                        speaker_id=ev.manual_speaker_id,
                        posterior=1.0,
                        margin=1.0,
                        entropy=0.0,
                        reason="manual_override",
                        abstained=False,
                        speaker_posteriors={ev.manual_speaker_id: 1.0},
                    )
                )
                continue
            if ev.registered_speaker_id is not None:
                decisions.append(
                    SpeakerDecision(
                        index=ev.index,
                        segment_id=ev.segment_id,
                        speaker_id=ev.registered_speaker_id,
                        posterior=1.0,
                        margin=1.0,
                        entropy=0.0,
                        reason="registered_voiceprint",
                        abstained=False,
                        speaker_posteriors={ev.registered_speaker_id: 1.0},
                    )
                )
                continue

            if n_known == 0:
                decisions.append(
                    SpeakerDecision(
                        index=ev.index,
                        segment_id=ev.segment_id,
                        speaker_id=None,
                        posterior=0.0,
                        margin=0.0,
                        entropy=0.0,
                        reason="no_corroborated_speakers",
                        abstained=True,
                    )
                )
                continue

            probs = gamma[t]
            entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
            known_probs = probs[:n_known]
            unknown_prob = float(probs[-1]) if probs.size > n_known else 0.0
            post_map = {sid: round(float(known_probs[c]), 6) for c, sid in enumerate(speaker_ids)}

            order = np.argsort(known_probs)[::-1]
            best_col = int(order[0])
            best_sid = speaker_ids[best_col]
            best_prob = float(known_probs[best_col])
            second_prob = max(
                float(known_probs[int(order[1])]) if n_known > 1 else 0.0,
                unknown_prob,
            )
            margin = best_prob - second_prob

            if best_prob < self.config.min_publish_posterior:
                decisions.append(
                    SpeakerDecision(
                        index=ev.index,
                        segment_id=ev.segment_id,
                        speaker_id=None,
                        posterior=round(best_prob, 6),
                        margin=round(margin, 6),
                        entropy=round(entropy, 6),
                        reason="abstained_low_posterior",
                        abstained=True,
                        speaker_posteriors=post_map,
                    )
                )
            elif margin < self.config.min_publish_margin:
                decisions.append(
                    SpeakerDecision(
                        index=ev.index,
                        segment_id=ev.segment_id,
                        speaker_id=None,
                        posterior=round(best_prob, 6),
                        margin=round(margin, 6),
                        entropy=round(entropy, 6),
                        reason="abstained_low_margin",
                        abstained=True,
                        speaker_posteriors=post_map,
                    )
                )
            else:
                reason = "probabilistic_short_turn_recovered" if ev.duration_s < 1.0 else "probabilistic_vbx_hmm"
                decisions.append(
                    SpeakerDecision(
                        index=ev.index,
                        segment_id=ev.segment_id,
                        speaker_id=best_sid,
                        posterior=round(best_prob, 6),
                        margin=round(margin, 6),
                        entropy=round(entropy, 6),
                        reason=reason,
                        abstained=False,
                        speaker_posteriors=post_map,
                    )
                )
        return decisions


class ProbabilisticSpeakerPipeline:
    """High-level facade wired into Synodos `SessionProcessor`."""

    def __init__(
        self,
        profile: CalibrationProfile | None = None,
        config: InferenceConfig | None = None,
        background_cohort: Sequence[np.ndarray] | None = None,
        enrolled_prototypes: Mapping[int, np.ndarray] | None = None,
    ) -> None:
        self.profile = profile or CalibrationProfile()
        self.config = config or InferenceConfig()
        self.normalizer = AdaptiveSessionNormalizer(
            top_k=self.profile.snorm_top_k,
            min_cohort_size=self.profile.min_cohort_size,
            background_cohort=background_cohort,
        )
        self.scorer = CalibratedScorer(self.profile, self.normalizer)
        self.inference = TemporalSpeakerInference(self.scorer, self.config)
        self.gate = AbstentionGate(self.config)
        self.prototypes: dict[int, np.ndarray] = {}
        if enrolled_prototypes:
            for sid, vec in enrolled_prototypes.items():
                unit = l2_normalize(vec)
                if unit is not None and sid > 0:
                    self.prototypes[int(sid)] = unit

    def run(
        self,
        segments: Sequence[Mapping[str, Any]],
        *,
        sample_rate: int = 16000,
        effective_embeddings: Mapping[int, Any] | None = None,
        channel_bindings: Mapping[int, int] | None = None,
        mode: str = "vbx_hmm",
    ) -> list[SpeakerDecision]:
        evidences = extract_segment_evidence(
            segments,
            sample_rate=sample_rate,
            effective_embeddings=effective_embeddings,
        )
        speaker_ids, gamma, updated_prototypes = self.inference.infer(
            evidences,
            initial_prototypes=self.prototypes,
            channel_bindings=channel_bindings,
            mode=mode,
        )
        self.prototypes = updated_prototypes
        return self.gate.decide(evidences, speaker_ids, gamma)


def apply_probabilistic_speakers_to_items(
    items: list[dict[str, Any]],
    ordered: Sequence[Mapping[str, Any]],
    *,
    pipeline: ProbabilisticSpeakerPipeline,
    sample_rate: int = 16000,
    effective_embeddings: Mapping[int, Any] | None = None,
    channel_bindings: Mapping[int, int] | None = None,
    mode: str = "vbx_hmm",
) -> tuple[dict[int, dict[str, Any]], dict[int, int]]:
    """Apply probabilistic attribution to Synodos projected `items` without mutating `ordered`."""
    decisions = pipeline.run(
        ordered,
        sample_rate=sample_rate,
        effective_embeddings=effective_embeddings,
        channel_bindings=channel_bindings,
        mode=mode,
    )
    fused_status: dict[int, dict[str, Any]] = {}
    published_map: dict[int, int] = {}

    for item, source, dec in zip(items, ordered, decisions):
        seg_id = int(item.get("id", dec.segment_id))
        existing_id = item.get("speaker_id")
        existing_source = str(item.get("speaker_diarization_source") or "")
        existing_status = str(item.get("speaker_status") or "")
        has_independent = existing_source.startswith("nemotron3") or existing_source == "camplus_independent_unresolved"

        if source.get("speaker_override"):
            final_reason = "manual_override"
            uncertain = False
            origin_kind = existing_source or "manual_override"
        elif source.get("matched_profile_id"):
            final_reason = "registered_identity"
            uncertain = False
            origin_kind = existing_source or "registered_voiceprint"
        elif existing_source in ("nemotron3", "nemotron3_channel_provisional") and type(existing_id) is int and existing_id > 0:
            # Independent Nemotron acoustic/reconciled channel assignment stays authoritative.
            is_primary = existing_source == "nemotron3"
            final_reason = "independent_acoustic_assigned" if is_primary else "independent_channel_provisional"
            uncertain = not is_primary
            origin_kind = existing_source
            if is_primary:
                item["speaker_status"] = "acoustic_primary"
            published_map[seg_id] = int(existing_id)
        elif existing_source == "camplus_independent_unresolved" and type(existing_id) is int and existing_id > 0:
            # Preserve source-supported CAM++ identity when Nemotron had no channel.
            final_reason = "camplus_provisional"
            uncertain = True
            origin_kind = "camplus_independent_unresolved"
        elif existing_source == "nemotron3_uncertain" and (
            source.get("saved_nemotron_id") == -1
            or (type(existing_id) is int and existing_id <= 0 and dec.abstained)
            or (dec.speaker_id is not None and not dec.reason.startswith("probabilistic_short_turn"))
        ):
            # Do not fabricate a speaker over an explicitly uncertain Nemotron decision
            # unless a corroborated short turn was recovered with high posterior.
            item["speaker_id"] = -1
            item["speaker_name"] = "Unidentified Speaker"
            item["speaker_status"] = "uncertain"
            final_reason = "speaker_attribution_deferred"
            uncertain = True
            origin_kind = "nemotron3_uncertain"
            published_map[seg_id] = -1
        elif dec.abstained or dec.speaker_id is None:
            if type(existing_id) is int and existing_id > 0 and existing_status == "supported" and not has_independent:
                final_reason = "camplus_supported"
                uncertain = False
                origin_kind = existing_source or "camplus"
            else:
                item["speaker_id"] = -1
                item["speaker_name"] = "Unidentified Speaker"
                item["speaker_status"] = "uncertain"
                if not existing_source:
                    item["speaker_diarization_source"] = "probabilistic_vbx_hmm"
                final_reason = "speaker_attribution_deferred"
                uncertain = True
                origin_kind = existing_source or "probabilistic_vbx_hmm"
                if has_independent:
                    published_map[seg_id] = -1
        else:
            if type(existing_id) is int and existing_id > 0 and existing_status == "supported" and not has_independent:
                # Preserve existing supported CAM++ label and status metadata.
                final_reason = "camplus_supported"
                uncertain = False
                origin_kind = existing_source or "camplus"
            else:
                item["speaker_id"] = int(dec.speaker_id)
                if not item.get("speaker_name") or item.get("speaker_name") == "Unidentified Speaker":
                    item["speaker_name"] = f"Speaker {dec.speaker_id}"
                if not existing_status or existing_status in ("uncertain", "unknown"):
                    item["speaker_status"] = "probabilistic_assigned"
                item["speaker_diarization_source"] = (
                    existing_source if existing_source in ("nemotron3", "camplus_provisional") else "probabilistic_vbx_hmm"
                )
                final_reason = dec.reason
                uncertain = False
                origin_kind = item["speaker_diarization_source"]
                if has_independent:
                    published_map[seg_id] = int(dec.speaker_id)

        item["speaker_uncertain"] = uncertain
        item["speaker_final_resolution_status"] = final_reason
        item["speaker_posterior"] = dec.posterior
        item["speaker_posterior_margin"] = dec.margin
        item["speaker_posterior_entropy"] = dec.entropy
        fused_status[seg_id] = {
            "speaker_status": item.get("speaker_status", "unknown"),
            "speaker_name": item.get("speaker_name", "Unidentified Speaker"),
            "speaker_uncertain": uncertain,
            "speaker_diarization_source": origin_kind,
            "speaker_final_resolution_status": final_reason,
            "speaker_posterior": dec.posterior,
        }

    return fused_status, published_map


def project_probabilistic_speakers(
    segments: Sequence[Mapping[str, Any]],
    *,
    sample_rate: int = 16000,
    profile: CalibrationProfile | None = None,
    config: InferenceConfig | None = None,
    background_cohort: Sequence[np.ndarray] | None = None,
    enrolled_prototypes: Mapping[int, np.ndarray] | None = None,
    mode: str = "vbx_hmm",
) -> list[dict[str, Any]]:
    """Standalone non-destructive projection helper for tests and offline replay."""
    pipeline = ProbabilisticSpeakerPipeline(
        profile=profile,
        config=config,
        background_cohort=background_cohort,
        enrolled_prototypes=enrolled_prototypes,
    )
    items = [dict(seg) for seg in segments]
    apply_probabilistic_speakers_to_items(
        items,
        segments,
        pipeline=pipeline,
        sample_rate=sample_rate,
        mode=mode,
    )
    return items
