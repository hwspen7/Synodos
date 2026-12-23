"""Unit and integration tests for Calibrated LLR, PLDA, Adaptive S-Norm,
Dirichlet VBx-HMM automatic cluster pruning, and Synodos processor wiring.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sessions.identity.probabilistic_speaker_engine import (
    InferenceConfig,
    ProbabilisticSpeakerPipeline,
    apply_probabilistic_speakers_to_items,
    project_probabilistic_speakers,
)
from speech.captions.quality_profile import (
    probabilistic_speaker_engine_enabled,
    speaker_calibration_path,
    speaker_cohort_path,
)
from speech.diarization.calibration import (
    AdaptiveSessionNormalizer,
    CalibrationProfile,
    fit_logistic_calibration_from_trials,
    fit_plda_from_embeddings,
    l2_normalize,
    load_background_cohort,
    load_calibration_profile,
)
from tools.validation.calibrate_speaker_profile import main as calibrate_cli_main


def _make_voice(rng: np.random.Generator, base: np.ndarray, noise_std: float = 0.08) -> np.ndarray:
    vec = l2_normalize(base + rng.normal(0.0, noise_std, size=base.shape))
    assert vec is not None
    return vec


class TestCalibrationAndSNorm(unittest.TestCase):
    def test_logistic_calibration_prior_balanced_and_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        trials = []
        for s in rng.normal(0.78, 0.07, size=40):
            trials.append({"embedding_model": "camplus", "same_person": True, "cosine": float(np.clip(s, -1, 1))})
        for s in rng.normal(0.22, 0.10, size=200):
            trials.append({"embedding_model": "camplus", "same_person": False, "cosine": float(np.clip(s, -1, 1))})

        profile = fit_logistic_calibration_from_trials(trials, embedding_model="camplus")
        self.assertGreater(profile.slope, 5.0)
        self.assertLess(profile.metadata["dev_cllr"], 0.15)
        self.assertLess(profile.metadata["dev_eer"], 0.05)

        mid_llr = profile.score_to_llr(0.50, duration_s=5.0)
        self.assertLess(abs(mid_llr), 2.0)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "camplus_cal.json"
            profile.save(p)
            loaded = load_calibration_profile("camplus", p)
            self.assertEqual(loaded.slope, profile.slope)
            self.assertEqual(loaded.intercept, profile.intercept)

    def test_cli_fits_and_validates_disjoint_holdout(self) -> None:
        rng = np.random.default_rng(123)

        def _gen(n_pos: int, n_neg: int) -> dict:
            rows = []
            for s in rng.normal(0.80, 0.06, size=n_pos):
                rows.append({"embedding_model": "camplus", "same_person": True, "cosine": float(np.clip(s, -1, 1))})
            for s in rng.normal(0.20, 0.08, size=n_neg):
                rows.append({"embedding_model": "camplus", "same_person": False, "cosine": float(np.clip(s, -1, 1))})
            return {"schema": "synodos.identity_trials.v1", "trials": rows}

        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / "dev.json"
            holdout = Path(tmp) / "holdout.json"
            out = Path(tmp) / "profile.json"
            dev.write_text(json.dumps(_gen(30, 120)), encoding="utf-8")
            holdout.write_text(json.dumps(_gen(25, 100)), encoding="utf-8")
            rc = calibrate_cli_main([
                "--dev-trials", str(dev),
                "--holdout-trials", str(holdout),
                "--embedding-model", "camplus",
                "--output", str(out),
            ])
            self.assertEqual(rc, 0)
            loaded = CalibrationProfile.load(out)
            self.assertLess(loaded.metadata["holdout_cllr"], 0.15)

    def test_plda_separates_same_vs_different_speakers(self) -> None:
        rng = np.random.default_rng(7)
        dim = 32
        embs, sids = [], []
        bases = [l2_normalize(rng.normal(size=dim)) for _ in range(6)]
        for idx, base in enumerate(bases):
            assert base is not None
            for _ in range(12):
                embs.append(_make_voice(rng, base, noise_std=0.12))
                sids.append(f"spk_{idx}")
        plda = fit_plda_from_embeddings(np.vstack(embs), sids, rank=16)

        same_llr = plda.llr(_make_voice(rng, bases[0], 0.1), _make_voice(rng, bases[0], 0.1))
        diff_llr = plda.llr(_make_voice(rng, bases[0], 0.1), _make_voice(rng, bases[1], 0.1))
        self.assertGreater(same_llr, 0.0)
        self.assertLess(diff_llr, 0.0)
        self.assertGreater(same_llr - diff_llr, 5.0)

    def test_adaptive_snorm_and_cohort_loader(self) -> None:
        rng = np.random.default_rng(99)
        dim = 64
        room_bias = l2_normalize(rng.normal(size=dim))
        assert room_bias is not None
        cohort = []
        for _ in range(30):
            spk = l2_normalize(rng.normal(size=dim))
            assert spk is not None
            shifted = l2_normalize(0.55 * spk + 0.45 * room_bias)
            assert shifted is not None
            cohort.append(shifted)

        with tempfile.TemporaryDirectory() as tmp:
            cohort_path = Path(tmp) / "cohort.json"
            cohort_path.write_text(json.dumps({"vectors": [v.tolist() for v in cohort]}), encoding="utf-8")
            loaded_cohort = load_background_cohort(cohort_path)
            self.assertEqual(len(loaded_cohort), 30)

        normalizer = AdaptiveSessionNormalizer(top_k=16, min_cohort_size=8, background_cohort=loaded_cohort)
        spk_a = l2_normalize(0.55 * l2_normalize(rng.normal(size=dim)) + 0.45 * room_bias)
        spk_b = l2_normalize(0.55 * l2_normalize(rng.normal(size=dim)) + 0.45 * room_bias)
        assert spk_a is not None and spk_b is not None

        raw_diff = float(np.dot(spk_a, spk_b))
        snorm_diff = normalizer.normalize_cosine(spk_a, spk_b, blend=0.8)
        snorm_same = normalizer.normalize_cosine(spk_a, _make_voice(rng, spk_a, 0.06), blend=0.8)
        self.assertLess(snorm_diff, raw_diff)
        self.assertGreater(snorm_same - snorm_diff, 0.65)


class TestProbabilisticSpeakerEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(2026)
        self.dim = 48
        self.spk1 = l2_normalize(self.rng.normal(size=self.dim))
        self.spk2 = l2_normalize(self.rng.normal(size=self.dim))
        assert self.spk1 is not None and self.spk2 is not None
        self.profile = CalibrationProfile(
            embedding_model="camplus",
            slope=14.0,
            intercept=-7.0,
            snorm_enabled=False,
        )

    def _seg(
        self,
        seg_id: int,
        start_s: float,
        end_s: float,
        emb: np.ndarray | None,
        text: str = "hello",
        **extra,
    ) -> dict:
        sr = 16000
        row = {
            "id": seg_id,
            "start_sample": int(start_s * sr),
            "end_sample": int(end_s * sr),
            "text": text,
            "emb": None if emb is None else emb.tolist(),
        }
        row.update(extra)
        return row

    def test_dirichlet_vbx_prunes_spurious_clusters_and_recovers_short_turn(self) -> None:
        noisy_short = l2_normalize(0.75 * self.spk1 + 0.25 * self.rng.normal(size=self.dim))
        # One slightly noisy outlier utterance from spk1 should NOT spawn a fake 3rd speaker.
        mild_outlier = l2_normalize(0.80 * self.spk1 + 0.20 * self.rng.normal(size=self.dim))
        segments = [
            self._seg(1, 0.0, 2.5, _make_voice(self.rng, self.spk1, 0.05), "first sentence"),
            self._seg(2, 2.6, 2.95, noisy_short, "yeah"),
            self._seg(3, 3.0, 4.2, mild_outlier, "slight noise"),
            self._seg(4, 4.3, 6.8, _make_voice(self.rng, self.spk1, 0.05), "continuing"),
            self._seg(5, 8.8, 11.5, _make_voice(self.rng, self.spk2, 0.05), "second speaker"),
            self._seg(6, 11.6, 14.1, _make_voice(self.rng, self.spk2, 0.05), "more from two"),
        ]
        projected = project_probabilistic_speakers(
            segments,
            sample_rate=16000,
            profile=self.profile,
            mode="vbx_hmm",
        )
        self.assertEqual([r["text"] for r in projected], [s["text"] for s in segments])
        assigned_ids = {r["speaker_id"] for r in projected if r["speaker_id"] > 0}
        self.assertEqual(len(assigned_ids), 2)
        self.assertEqual(projected[0]["speaker_id"], projected[1]["speaker_id"])
        self.assertEqual(projected[0]["speaker_id"], projected[2]["speaker_id"])
        self.assertEqual(projected[0]["speaker_id"], projected[3]["speaker_id"])
        self.assertEqual(projected[4]["speaker_id"], projected[5]["speaker_id"])
        self.assertNotEqual(projected[0]["speaker_id"], projected[4]["speaker_id"])
        self.assertEqual(projected[1]["speaker_final_resolution_status"], "probabilistic_short_turn_recovered")

    def test_explicit_abstention_and_manual_override_contract(self) -> None:
        mixed = l2_normalize(0.5 * self.spk1 + 0.5 * self.spk2)
        spk3 = l2_normalize(self.rng.normal(size=self.dim))
        segments = [
            self._seg(1, 0.0, 2.5, _make_voice(self.rng, self.spk1, 0.05), "s1"),
            self._seg(2, 8.0, 9.0, mixed, "overlap clip", overlap_intervals_ms=[{"start_ms": 8000, "end_ms": 9000}]),
            self._seg(3, 14.0, 16.5, _make_voice(self.rng, self.spk2, 0.05), "s2"),
            self._seg(4, 22.0, 23.2, spk3, "manual fix", speaker_id=9, speaker_override=True),
        ]
        projected = project_probabilistic_speakers(
            segments,
            sample_rate=16000,
            profile=self.profile,
            mode="vbx_hmm",
        )
        # Synodos convention: abstained -> speaker_id == -1 and speaker_uncertain == True.
        self.assertEqual(projected[1]["speaker_id"], -1)
        self.assertEqual(projected[1]["speaker_name"], "Unidentified Speaker")
        self.assertTrue(projected[1]["speaker_uncertain"])
        self.assertEqual(projected[3]["speaker_id"], 9)

    def test_online_forward_mode_and_quality_profile_flags(self) -> None:
        segments = [
            self._seg(1, 0.0, 2.5, _make_voice(self.rng, self.spk1, 0.05), "s1"),
            self._seg(2, 2.7, 5.2, _make_voice(self.rng, self.spk1, 0.05), "s1 again"),
        ]
        pipeline = ProbabilisticSpeakerPipeline(profile=self.profile)
        items = [dict(s) for s in segments]
        fused, published = apply_probabilistic_speakers_to_items(
            items, segments, pipeline=pipeline, sample_rate=16000, mode="online"
        )
        self.assertEqual(items[0]["speaker_id"], items[1]["speaker_id"])
        self.assertIn(1, fused)
        self.assertEqual(fused[1]["speaker_final_resolution_status"], "probabilistic_vbx_hmm")

        with patch.dict(
            os.environ,
            {
                "MEETING_SPEAKER_ENGINE": "probabilistic",
                "MEETING_SPEAKER_CALIBRATION_PATH": "/tmp/cal.json",
                "MEETING_SPEAKER_COHORT_PATH": "/tmp/cohort.json",
            },
            clear=False,
        ):
            self.assertTrue(probabilistic_speaker_engine_enabled())
            self.assertEqual(speaker_calibration_path(), "/tmp/cal.json")
            self.assertEqual(speaker_cohort_path(), "/tmp/cohort.json")


    def test_long_two_speaker_session_no_snorm_self_poisoning(self) -> None:
        rng = np.random.default_rng(123)
        spk_a = l2_normalize(rng.normal(size=192))
        spk_b = l2_normalize(rng.normal(size=192))
        # Realistic CAM++ intra-speaker cosine (~0.68) over 48 segments with no external cohort.
        segments = []
        t = 0.0
        for idx in range(48):
            base = spk_a if (idx // 8) % 2 == 0 else spk_b
            emb = _make_voice(rng, base, 0.055)
            segments.append({
                "id": idx + 1,
                "start_sample": int(t * 16000),
                "end_sample": int((t + 2.4) * 16000),
                "emb": emb,
                "text": f"seg_{idx}",
            })
            t += 2.6

        out = project_probabilistic_speakers(segments, sample_rate=16000, mode="vbx_hmm")
        assigned_ids = [item["speaker_id"] for item in out]
        unique_speakers = {sid for sid in assigned_ids if sid > 0}
        unk_count = sum(1 for sid in assigned_ids if sid <= 0)
        self.assertEqual(len(unique_speakers), 2)
        self.assertLessEqual(unk_count, 2)


if __name__ == "__main__":
    unittest.main()
