"""Input batches must never turn jobs into samples or change atom topology."""

import copy

import pytest
import torch

from opendde.config.inference import build_inference_config
from opendde.model.batching import (
    pairformer_batch,
    sample_diffusion_batch,
)
from opendde.model.generator import InferenceNoiseScheduler, sample_diffusion
from opendde.model.modules.pairformer import PairformerStack


@pytest.mark.parametrize("lengths", [(2, 5), (3, 3), (1, 7)])
def test_pairformer_batch_matches_independent_jobs(lengths):
    torch.manual_seed(7)
    model = PairformerStack(
        n_blocks=2, c_s=8, c_z=8, n_heads=2, hidden_scale_up=False
    ).eval()
    with torch.no_grad():
        # Activate normally zero-initialized residual outputs: zero updates
        # would make a padding test pass without exercising attention.
        for param in model.parameters():
            if param.ndim > 1 and not param.count_nonzero():
                param.normal_(std=0.05)
        singles = [torch.randn(n, 8) for n in lengths]
        pairs = [torch.randn(n, n, 8) for n in lengths]
        biases = [torch.randn(n, n) for n in lengths]
        expected = [
            model(
                s=s.clone(),
                z=z.clone(),
                pair_mask=None,
                extra_attn_bias=bias,
                triangle_multiplicative="torch",
                triangle_attention="torch",
            )
            for s, z, bias in zip(singles, pairs, biases, strict=True)
        ]
        s_batch, z_batch = pairformer_batch(
            model,
            singles,
            pairs,
            biases=biases,
            triangle_multiplicative="torch",
            triangle_attention="torch",
            chunk_size=1,
        )
    for s, z, (want_s, want_z) in zip(s_batch, z_batch, expected, strict=True):
        torch.testing.assert_close(s, want_s, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(z, want_z, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("chunk", [None, 1, 2, 5])
def test_ragged_sampler_preserves_each_jobs_random_stream(chunk):
    states = [
        ({"atom_to_token_idx": torch.zeros(n, dtype=torch.long)}, torch.zeros(2, 4))
        for n in (3, 7, 3)
    ]
    seeds = [101, 102, 103]
    schedules = [InferenceNoiseScheduler()(N_step=3) for _ in states]
    options = dict(
        gamma0=0.8, gamma_min=1.0, noise_scale_lambda=1.003, step_scale_eta=1.5
    )
    expected = []
    for state, seed, schedule in zip(states, seeds, schedules, strict=True):
        expected.append(
            sample_diffusion(
                denoise_net=lambda *, x_noisy, **kw: x_noisy * 0.9,
                input_feature_dict=state[0],
                s_inputs=state[1],
                s_trunk=state[1],
                z_trunk=torch.zeros(2, 2, 4),
                pair_z=None,
                p_lm=None,
                c_l=None,
                noise_schedule=schedule,
                N_sample=3,
                diffusion_chunk_size=chunk,
                rollout_seed=seed,
                **options,
            )
        )
    actual = sample_diffusion_batch(
        states,
        lambda xs, ts: [x * 0.9 for x in xs],
        schedules=schedules,
        seeds=seeds,
        n_sample=3,
        chunk_size=chunk,
        **options,
    )
    for observed, wanted in zip(actual, expected, strict=True):
        assert torch.equal(observed, wanted)
    reordered = sample_diffusion_batch(
        states[::-1],
        lambda xs, ts: [x * 0.9 for x in xs],
        schedules=schedules[::-1],
        seeds=seeds[::-1],
        n_sample=3,
        chunk_size=chunk,
        **options,
    )
    for observed, wanted in zip(reordered, expected[::-1], strict=True):
        assert torch.equal(observed, wanted)


def _toy_features(n_token, seed):
    """Two chains, BB/SC structural tokens, four atoms/residue; no CCD assets."""
    from opendde.data.utils import make_dummy_feature

    g = torch.Generator().manual_seed(seed)
    residue = torch.arange(n_token)
    atom_parent = residue.repeat_interleave(4)
    parent = residue.repeat_interleave(2)
    atom_slot = torch.arange(4).repeat(n_token)
    asym = (residue >= n_token // 2).long()
    rep = atom_slot == 1
    frame = residue[:, None] * 4 + torch.arange(3)[None, :]
    feat = {
        "token_index": residue,
        "residue_index": residue,
        "asym_id": asym,
        "entity_id": asym,
        "sym_id": torch.zeros_like(residue),
        "restype": torch.nn.functional.one_hot(residue % 20, 32).float(),
        "token_bonds": torch.zeros(n_token, n_token),
        "ref_pos": torch.randn(n_token * 4, 3, generator=g),
        "ref_charge": torch.zeros(n_token * 4),
        "ref_mask": torch.ones(n_token * 4),
        "ref_space_uid": atom_parent,
        "ref_element": torch.nn.functional.one_hot(torch.full((n_token * 4,), 6), 128),
        "ref_atom_name_chars": torch.nn.functional.one_hot(
            torch.zeros(n_token * 4, 4, dtype=torch.long), 64
        ),
        "atom_to_token_idx": atom_parent,
        "atom_to_tokatom_idx": atom_slot,
        "has_frame": torch.ones(n_token, dtype=torch.long),
        "frame_atom_index": frame,
        "distogram_rep_atom_mask": rep,
        "pae_rep_atom_mask": rep,
        "is_protein": torch.ones(n_token * 4, dtype=torch.long),
        "is_ligand": torch.zeros(n_token * 4, dtype=torch.long),
        "is_dna": torch.zeros(n_token * 4, dtype=torch.long),
        "is_rna": torch.zeros(n_token * 4, dtype=torch.long),
        "parent_residue_idx": parent,
        "structural_token_index": torch.arange(n_token * 2),
        "subtoken_role_id": torch.tensor([1, 2]).repeat(n_token),
        "atom_to_structural_token_idx": atom_parent * 2 + (atom_slot == 3).long(),
        "atom_to_structural_tokatom_idx": atom_slot % 3,
        "structural_distogram_rep_atom_mask": rep | (atom_slot == 3),
        "structural_pae_rep_atom_mask": rep | (atom_slot == 3),
        "structural_has_frame": torch.ones(n_token * 2, dtype=torch.long),
        "structural_frame_atom_index": frame.repeat_interleave(2, dim=0),
        "structural_polymer_type": torch.ones(n_token * 2, dtype=torch.long),
        "prev_parent_residue_idx": torch.where(
            (parent > 0) & (parent != n_token // 2), parent - 1, -1
        ),
        "next_parent_residue_idx": torch.where(
            (parent < n_token - 1) & (parent != n_token // 2 - 1), parent + 1, -1
        ),
        "inference_seed": torch.tensor(seed),
    }
    return make_dummy_feature(feat, dummy_feats=("msa", "template"))


def _toy_config():
    return build_inference_config(
        arg_str=" ".join(
            [
                "--use_msa false --use_template false --use_rna_msa false --dtype fp32",
                "--triangle_multiplicative torch --triangle_attention torch",
                "--c_s 16 --c_z 16 --c_token 16 --c_atom 16 --c_atompair 8 --c_s_inputs 81",
                "--n_blocks 1 --hidden_scale_up false --model.N_cycle 2",
                "--model.msa_module.c_m 16 --model.msa_module.n_blocks 1",
                "--model.template_embedder.n_blocks 1 --model.template_embedder.c 16",
                "--model.structural_token_expansion.structural_refiner.n_blocks 1",
                "--model.structural_token_expansion.structural_refiner.hidden_scale_up false",
                "--model.diffusion_module.c_token 32 --model.diffusion_module.c_z_pair_diffusion 16",
                "--model.diffusion_module.atom_encoder.n_blocks 1",
                "--model.diffusion_module.transformer.n_blocks 1",
                "--model.diffusion_module.transformer.n_heads 4",
                "--model.diffusion_module.atom_decoder.n_blocks 1 --model.confidence_head.n_blocks 1",
                "--sample_diffusion.N_sample 3 --sample_diffusion.N_step 4",
                "--infer_setting.confidence_sample_chunk_size 1",
            ]
        )
    )


@pytest.mark.parametrize(
    "fusion,cache,pair_space",
    [(False, False, "residue"), (True, True, "residue"), (True, True, "structural")],
)
def test_full_model_batch_keeps_predictions_and_confidence_per_job(
    fusion, cache, pair_space
):
    from opendde.model.opendde import OpenDDE
    from runner.batched_prediction import validate_prediction

    torch.manual_seed(42)
    cfg = _toy_config()
    cfg.enable_efficient_fusion = fusion
    cfg.enable_diffusion_shared_vars_cache = cache
    cfg.model.structural_token_expansion.pair_output_space = pair_space
    cfg.infer_setting.sample_diffusion_chunk_size = 2
    model = OpenDDE(cfg).eval()
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim > 1 and not param.count_nonzero():
                param.normal_(std=0.02)
        feats = [_toy_features(3, 101), _toy_features(5, 102), _toy_features(5, 103)]
        expected = [model(input_feature_dict=copy.deepcopy(f))[0] for f in feats]
        # Prove this is a batched neural forward, not a loop over whole jobs.
        trunk_batch_sizes, diffusion_batch_sizes = [], []
        trunk_hook = model.pairformer_stack.register_forward_pre_hook(
            lambda m, a, kw: trunk_batch_sizes.append(kw["s"].shape[0]),
            with_kwargs=True,
        )
        diffusion_hook = (
            model.diffusion_module.diffusion_transformer.register_forward_pre_hook(
                lambda m, a, kw: diffusion_batch_sizes.append(kw["a"].shape[0]),
                with_kwargs=True,
            )
        )
        actual = model.forward_batch(copy.deepcopy(feats))
        trunk_hook.remove()
        diffusion_hook.remove()
    assert trunk_batch_sizes == [3, 3]
    assert diffusion_batch_sizes and set(diffusion_batch_sizes) == {3}
    for observed, wanted, feat in zip(actual, expected, feats, strict=True):
        validate_prediction(
            observed,
            n_atom=feat["atom_to_token_idx"].numel(),
            n_token=feat["token_index"].numel(),
            n_sample=3,
        )
        for key in ("coordinate", "plddt", "pae", "pde", "resolved", "contact_probs"):
            torch.testing.assert_close(observed[key], wanted[key], atol=2e-4, rtol=2e-4)
        for obs, want in zip(
            observed["summary_confidence"], wanted["summary_confidence"], strict=True
        ):
            for key in ("plddt", "ptm", "iptm", "ranking_score"):
                torch.testing.assert_close(obs[key], want[key], atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("sample_chunk", [2, 3, 5])
def test_new_diffusion_reuse_preserves_five_samples_across_requests(sample_chunk):
    from opendde.model.opendde import OpenDDE

    torch.manual_seed(111)
    cfg = _toy_config()
    cfg.enable_efficient_fusion = True
    cfg.enable_diffusion_shared_vars_cache = True
    cfg.sample_diffusion.N_sample = 5
    cfg.infer_setting.sample_diffusion_chunk_size = sample_chunk
    model = OpenDDE(cfg).eval()
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim > 1 and not param.count_nonzero():
                param.normal_(std=0.02)
        for lengths in ((3, 5, 7), (7, 3, 5)):
            feats = [_toy_features(n, 101 + i) for i, n in enumerate(lengths)]
            cfg.infer_setting.reuse_diffusion_window_masks = False
            cfg.infer_setting.diffusion_cache_max_mb = 0
            cfg.infer_setting.share_diffusion_sample_conditioning = False
            expected = model.forward_batch(copy.deepcopy(feats))
            cfg.infer_setting.reuse_diffusion_window_masks = True
            cfg.infer_setting.diffusion_cache_max_mb = 2048
            cfg.infer_setting.share_diffusion_sample_conditioning = True
            actual = model.forward_batch(copy.deepcopy(feats))
            for want, got in zip(expected, actual, strict=True):
                for key in ("coordinate", "plddt", "pae", "pde", "resolved"):
                    assert got[key].shape[0] == 5
                    torch.testing.assert_close(
                        got[key], want[key], atol=2e-5, rtol=2e-5
                    )
                for reference, observed in zip(
                    want["summary_confidence"], got["summary_confidence"], strict=True
                ):
                    for key in ("ptm", "iptm", "ranking_score"):
                        torch.testing.assert_close(
                            observed[key], reference[key], atol=2e-5, rtol=2e-5
                        )


from types import SimpleNamespace

import numpy as np

from opendde.model.early_stopping import FirstSampleGate
from opendde.model.opendde import OpenDDE
from opendde.model.refill import forward_refill
from runner.batched_prediction import validate_prediction


def compare(left, right):
    """Compare all tensor/array/scalar outputs, including confidence and mapping."""
    differences = []

    def visit(a, b, path):
        if isinstance(a, (torch.Tensor, np.ndarray)):
            a, b = torch.as_tensor(a), torch.as_tensor(b)
            if a.shape != b.shape:
                raise ValueError(f"Shape mismatch at {path}: {a.shape}, {b.shape}")
            if not torch.equal(a, b):
                delta = a.double() - b.double()
                differences.append(
                    {
                        "path": path,
                        "max_abs": delta.abs().max().item(),
                        "rms": delta.square().mean().sqrt().item(),
                    }
                )
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                raise ValueError(f"Key mismatch at {path}")
            for key in a:
                visit(a[key], b[key], f"{path}.{key}")
        elif isinstance(a, (list, tuple)):
            if len(a) != len(b):
                raise ValueError(f"Length mismatch at {path}")
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                visit(x, y, f"{path}[{i}]")
        elif a != b:
            differences.append({"path": path, "before": a, "after": b})

    visit(left, right, "prediction")
    return differences


@pytest.mark.parametrize(
    "scores,threshold,stopped",
    [
        ([0.0], 0.0, True),
        ([0.05], 0.05, False),
        ([0.04, 0.02], 0.05, True),
        ([0.01, 0.1], 0.05, False),
        ([None, 0.0], 0.05, False),
        ([float("nan")], 0.05, False),
        ([float("inf")], 0.05, False),
    ],
)
def test_cutoff_and_undefined_scores(monkeypatch, scores, threshold, stopped):
    cfg = _toy_config()
    gate = FirstSampleGate(
        SimpleNamespace(configs=cfg),
        [{}] * len(scores),
        [(None, torch.zeros(1))] * len(scores),
        None,
        {},
        threshold,
    )
    monkeypatch.setattr(
        gate,
        "heads",
        lambda i, x: {
            "pae": x,
            "pde": x,
            "summary_confidence": [{"ipsae_min_10": scores[i]}],
        },
    )
    monkeypatch.setattr(
        "opendde.model.batching.summarize_prediction", lambda m, p, f, b: p
    )
    assert gate([torch.zeros(1)] * len(scores)) is stopped


def strip_metadata(pred):
    pred = copy.deepcopy(pred)
    pred.pop("sampling_early_stop", None)
    for item in pred["summary_confidence"]:
        item.pop("sampling_early_stop", None)
        item.pop("sample_generation_index", None)
    return pred


@pytest.mark.parametrize(
    "cache,pair_space,full",
    [(False, "residue", True), (True, "residue", False), (True, "structural", True)],
)
def test_continue_preserves_all_native_outputs(cache, pair_space, full):
    torch.manual_seed(42)
    cfg = _toy_config()
    cfg.enable_diffusion_shared_vars_cache = cache
    cfg.need_atom_confidence = full
    cfg.model.structural_token_expansion.pair_output_space = pair_space
    cfg.infer_setting.sample_diffusion_chunk_size = 1
    cfg.infer_setting.confidence_sample_chunk_size = 1
    model = OpenDDE(cfg).eval()
    features = [_toy_features(4, 101), _toy_features(6, 102)]
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim > 1 and not p.count_nonzero():
                p.normal_(std=0.02)
        baseline = model.forward_batch(copy.deepcopy(features))
        # Toy atom names do not identify CAs, so native ipSAE is undefined.
        cfg.infer_setting.early_stop_ipsae_threshold = 1.0
        screened = model.forward_batch(copy.deepcopy(features))
    for a, b in zip(baseline, screened, strict=True):
        assert b["sampling_early_stop"]["reason"] == "ipsae_unavailable"
        assert not compare(a, strip_metadata(b))
        validate_prediction(
            b,
            n_atom=a["coordinate"].shape[1],
            n_token=a["pae"].shape[1],
            n_sample=3,
            early_stop_threshold=1.0,
        )


def test_validator_rejects_unapproved_shortfall():

    pred = _prediction(4, 2, 101)
    for key in (
        "coordinate",
        "plddt",
        "resolved",
        "pae",
        "pde",
        "summary_confidence",
        "full_data",
    ):
        pred[key] = pred[key][:1]
    info = dict(
        stopped=True,
        metric="ipsae_min_10",
        reason="first_sample_below_threshold",
        threshold=0.05,
        requested_samples=3,
        completed_samples=1,
        skipped_samples=2,
        first_sample_score=0.01,
    )
    pred["sampling_early_stop"] = info
    validate_prediction(
        pred, n_atom=4, n_token=2, n_sample=3, early_stop_threshold=0.05
    )
    for changes in (
        {"threshold": 0.1},
        {"stopped": False},
        {"first_sample_score": None},
        {"first_sample_score": float("nan")},
        {"requested_samples": 5},
    ):
        with pytest.raises(ValueError, match="shortfall"):
            validate_prediction(
                pred | {"sampling_early_stop": info | changes},
                n_atom=4,
                n_token=2,
                n_sample=3,
                early_stop_threshold=0.05,
            )
    with pytest.raises(ValueError):
        validate_prediction(pred, n_atom=4, n_token=2, n_sample=3)


@pytest.mark.parametrize(
    "cache,pair_space", [(False, "residue"), (True, "residue"), (True, "structural")]
)
def test_mixed_refill_matches_fixed_batch_baseline(monkeypatch, cache, pair_space):
    torch.manual_seed(42)
    cfg = _toy_config()
    cfg.batch_size = 2
    cfg.infer_setting.sample_diffusion_chunk_size = 1
    cfg.infer_setting.confidence_sample_chunk_size = 1
    cfg.enable_diffusion_shared_vars_cache = cache
    cfg.model.structural_token_expansion.pair_output_space = pair_space
    cfg.need_atom_confidence = True
    model = OpenDDE(cfg).eval()
    features = [_toy_features(4, seed) for seed in range(101, 106)]
    baseline = []
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim > 1 and not p.count_nonzero():
                p.normal_(std=0.02)
        for i in range(0, 5, 2):
            group = features[i : i + 2]
            padded = group + [group[-1]] * (2 - len(group))
            baseline.extend(model.forward_batch(copy.deepcopy(padded))[: len(group)])
        cfg.infer_setting.early_stop_ipsae_threshold = 0.05
        cfg.infer_setting.batch_refill = True
        original = FirstSampleGate.__call__

        def controlled_gate(self, coordinates):
            original(self, coordinates)
            seed = int(self.features[0]["inference_seed"])
            self.stopped = seed in (101, 104, 105)
            self.scores = [0.01 if self.stopped else 0.1]
            return self.stopped

        monkeypatch.setattr(FirstSampleGate, "__call__", controlled_gate)
        result = {}
        batches = [
            [
                (i, copy.deepcopy(features[i]), 101 + i)
                for i in range(start, min(start + 2, 5))
            ]
            for start in range(0, 5, 2)
        ]
        stats = forward_refill(
            model, batches, lambda key, pred: result.__setitem__(key, pred)
        )
    assert stats["completed"] == 5 and stats["stopped"] == 3
    assert stats["sample_rounds"] == 5 and stats["trunk_batches"] == 3
    assert stats["max_ready"] <= 1
    assert set(result) == set(range(5))
    for i, pred in result.items():
        expected = baseline[i]
        if i in (0, 3, 4):
            expected = {
                k: (v[:1] if k != "contact_probs" else v) for k, v in expected.items()
            }
        assert not compare(expected, strip_metadata(pred))
        assert pred["sampling_early_stop"]["batch_size"] == 2
        assert pred["sampling_early_stop"]["batch_policy"] == "preserve_shape_refill"


@pytest.mark.parametrize(
    "change,match",
    [
        ("residue", "equal"),
        ("structural", "equal"),
        ("budget", "batch_max_pair_tokens"),
        ("key", "non-None"),
    ],
)
def test_refill_rejects_shape_and_budget_changes(change, match):
    cfg = _toy_config()
    cfg.batch_size = 2
    cfg.infer_setting.sample_diffusion_chunk_size = 1
    cfg.infer_setting.early_stop_ipsae_threshold = 0.05
    cfg.infer_setting.batch_refill = True
    model = OpenDDE(cfg).eval()
    a, b = _toy_features(4, 101), _toy_features(4, 102)
    key = 1
    if change == "residue":
        b = _toy_features(6, 102)
    if change == "structural":
        b["parent_residue_idx"] = torch.arange(9)
    if change == "budget":
        cfg.infer_setting.batch_max_pair_tokens = 127
    if change == "key":
        key = None
    with torch.no_grad(), pytest.raises(ValueError, match=match):
        forward_refill(model, [[(0, a, 101), (key, b, 102)]], lambda *a: None)


def _prediction(n_atom, n_token, seed):
    return {
        "coordinate": torch.full((3, n_atom, 3), float(seed)),
        "plddt": torch.zeros(3, n_atom, 4),
        "resolved": torch.zeros(3, n_atom, 2),
        "pae": torch.zeros(3, n_token, n_token, 4),
        "pde": torch.zeros(3, n_token, n_token, 4),
        "contact_probs": torch.zeros(n_token, n_token),
        "summary_confidence": [{"ranking_score": i} for i in range(3)],
        "full_data": [{"atom_plddt": torch.zeros(n_atom)} for _ in range(3)],
    }


@pytest.mark.parametrize("use_msa", [False, True])
def test_batched_trunk_preserves_v2_constraints_and_per_job_msa(use_msa):
    from opendde.model.batching import _trunk_batch
    from opendde.model.opendde import update_input_feature_dict

    torch.manual_seed(71)
    cfg = _toy_config()
    cfg.use_msa = use_msa
    cfg.enable_diffusion_shared_vars_cache = True
    model = OpenDDE(cfg).eval()
    features = [_toy_features(4, 101), _toy_features(6, 102)]
    for i, feat in enumerate(features):
        n = feat["token_index"].numel()
        distance = torch.zeros(n, n, 5)
        distance[0, 1] = torch.tensor([1.0, 0.1, 0.2, 1.0, 0.3])
        distance[1, 0, :3] = distance[0, 1, :3]
        feat["constraint_feature"] = {"distance": distance}
        if use_msa:
            for key in ("msa", "has_deletion", "deletion_value"):
                feat[key] = feat[key].expand(3 + i, -1).clone()
            feat["msa"][1:] = torch.randint(0, 20, feat["msa"][1:].shape)
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim > 1 and not param.count_nonzero():
                param.normal_(std=0.02)
        features = [
            update_input_feature_dict(model.relative_position_encoding.generate_relp(f))
            for f in features
        ]
        kernels = dict(triangle_multiplicative="torch", triangle_attention="torch")
        actual = _trunk_batch(model, features, 2, kernels)
        reverse = _trunk_batch(model, features[::-1], 2, kernels)
        for a, b in zip(actual, reverse[::-1]):
            for x, y in zip(a, b):
                torch.testing.assert_close(x, y, atol=0, rtol=0)
        if not use_msa:
            for feat, observed in zip(features, actual):
                expected = model.get_pairformer_output(
                    feat, N_cycle=cfg.model.N_cycle, chunk_size=2
                )
                for x, y in zip(observed, expected):
                    torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-5)
        without = [dict(f, constraint_feature=None) for f in features]
        plain = _trunk_batch(model, without, 2, kernels)
        assert not torch.equal(actual[0][2], plain[0][2])


def test_unconditioned_diffusion_rejects_single_condition_cache():
    from opendde.model.modules.diffusion import DiffusionConditioning

    m = DiffusionConditioning(
        c_z=2, c_z_pair_diffusion=2, c_s=4, c_s_inputs=3, c_noise_embedding=4
    )
    with pytest.raises(ValueError, match="single cache"):
        m(
            torch.ones(1),
            None,
            torch.zeros(2, 3),
            torch.zeros(2, 4),
            torch.zeros(2, 2, 2),
            None,
            use_conditioning=False,
            single_s=torch.zeros(2, 4),
        )


@pytest.mark.parametrize("failure", [None, "oom", "capture"])
def test_scheduler_fills_eight_and_owns_retry_and_capture_failures(tmp_path, failure):
    from opendde.model.denoiser_graph import DenoiserGraphCaptureError
    from runner.batched_prediction import infer_predict_batched

    cfg = _toy_config()
    cfg.batch_size = 8
    cfg.dump_dir = str(tmp_path)
    cfg.seeds = [101]
    cfg.infer_setting.batch_max_padding_ratio = 1.0
    calls = []
    written = []

    def feature(job):
        return dict(
            input_feature_dict=_toy_features(4, 101), N_token=4, entity_poly_type={}
        ), list(range(16))

    def predict(data):
        calls.append(len(data))
        if failure == "capture":
            raise DenoiserGraphCaptureError("injected")
        if failure == "oom" and len(data) > 4:
            raise torch.cuda.OutOfMemoryError("injected")
        return [_prediction(16, 4, 101) for _ in data]

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        error_dir=str(tmp_path / "ERR"),
        featurizer=SimpleNamespace(featurize=feature),
        predict_batch=predict,
        dumper=SimpleNamespace(dump=lambda **kw: written.append(kw["pdb_id"])),
    )
    jobs = [dict(name=f"job{i}", sequences=[]) for i in range(16)]
    if failure == "capture":
        with pytest.raises(DenoiserGraphCaptureError):
            infer_predict_batched(runner, cfg, jobs)
        assert calls == [8] and not written
    else:
        infer_predict_batched(runner, cfg, jobs)
        assert calls == ([8, 8] if failure is None else [8, 4, 4, 8, 4, 4])
        assert written == [j["name"] for j in jobs]


def test_cli_native_settings_and_kernel_context(monkeypatch):
    from runner.batch_inference import build_predict_config
    from runner.inference import opendde_kernel_inference_context

    cfg = build_predict_config(batch_size=2, batch_max_padding_ratio=1.0, use_msa=True)
    assert cfg.triangle_multiplicative == "flashpairformer"
    assert cfg.triangle_attention == "cuequivariance"
    assert not cfg.enable_tf32
    assert cfg.infer_setting.confidence_sample_chunk_size == 5
    assert cfg.infer_setting.sample_diffusion_chunk_size == 5
    assert (
        not cfg.infer_setting.diffusion_cuda_graph
        and not cfg.infer_setting.batch_refill
    )
    monkeypatch.setenv("OPENDDE_KERNEL", "1")
    with pytest.raises(ValueError, match="OPENDDE_KERNEL"):
        with opendde_kernel_inference_context(cfg):
            pass
    monkeypatch.setenv("OPENDDE_KERNEL", "auto")
    with opendde_kernel_inference_context(cfg):
        pass
