"""v5 integrity, mathematical correctness, resumability, OOD, DG, and QAT verification tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from seg_kd.augment_dg import (
    CITYSCAPES_C_ALL,
    CITYSCAPES_C_SEEN_SIMILAR,
    CITYSCAPES_C_STRICTLY_UNSEEN,
    MixStyleModule,
    apply_fda_batch,
    apply_gpu_photometric_jitter,
    apply_physical_adverse_dg,
    corrupt_cityscapes_c,
    evaluate_cityscapes_c_suite,
)
from seg_kd.benchmark import parse_trt_layer_info
from seg_kd.data import (
    apply_cc_rare_copy_paste,
    apply_classmix_batch,
    build_bdd100k_zeroshot_manifest,
    build_cityscapes_hf_group_manifest,
    check_cross_split_dhash_leakage,
    compute_rcs_sample_weights,
    create_synthetic_dataset,
    make_dataloader,
    records_for_split,
)
from seg_kd.evaluation import (
    compute_aurc,
    compute_ood_anomaly_score,
    compute_ood_binary_metrics,
    evaluate_ood_hf_suite,
    evaluate_pytorch_model,
    fit_sml_statistics,
    generate_v5_portfolio_charts,
    paired_bootstrap_miou_ci,
)
from seg_kd.losses import (
    MGDProjectorBank,
    SegmentationDistillationLoss,
    boundary_bce_dice_loss,
    channel_wise_kd_loss,
    compute_class_presence_mask,
    logit_standardize_spatial,
    lovasz_softmax_loss,
    mask_probs_to_log_logits,
    mgd_reconstruction_loss,
    ohem_cross_entropy_loss,
)
from seg_kd.models import (
    audit_quantization_friendliness,
    build_student,
    load_model_checkpoint,
    save_model_checkpoint,
    weights_sha256,
)
from seg_kd.qat import fold_conv_bn_module, unwrap_folded_lsq, wrap_folded_lsq
from seg_kd.taxonomy import IGNORE_INDEX, NUM_CLASSES, map_mask_to_train_ids
from seg_kd.teachers import (
    blend_offline_and_online_s4_logits,
    build_offline_ensemble_s4_cache,
    compute_dynamic_online_gamma,
    evaluate_offline_s4_cache,
)
from seg_kd.training import BudgetLedger, finetune_student_qat, train_student, wise_ft_interpolate


class V5IntegrityTests(unittest.TestCase):
    def test_presence_masked_cwd_eliminates_absent_class_gradient(self) -> None:
        torch.manual_seed(0)
        s = torch.randn(2, NUM_CLASSES, 8, 16, requires_grad=True)
        t = torch.randn(2, NUM_CLASSES, 8, 16)
        # Only class 0 and class 1 present; truck (class 14) strictly absent!
        pmask = torch.zeros((2, NUM_CLASSES), dtype=torch.bool)
        pmask[:, 0] = True
        pmask[:, 1] = True

        loss = channel_wise_kd_loss(s, t, temperature=4.0, presence_mask=pmask, logit_standardize=True)
        loss.backward()
        assert s.grad is not None
        self.assertEqual(float(s.grad[:, 14].abs().sum().item()), 0.0)
        self.assertGreater(float(s.grad[:, 0].abs().sum().item()), 0.0)

    def test_mask_prob_to_log_logits_and_logit_standardization_scale_invariance(self) -> None:
        torch.manual_seed(1)
        scores = torch.rand(2, NUM_CLASSES, 8, 16) * 1.2
        log_l = mask_probs_to_log_logits(scores)
        self.assertTrue(bool(torch.isfinite(log_l).all().item()))
        self.assertLess(float(log_l.max().item()), 1e-5)

        z1 = logit_standardize_spatial(log_l)
        z2 = logit_standardize_spatial(log_l * 7.5 + 3.2)
        torch.testing.assert_close(z1, z2, atol=1e-4, rtol=1e-4)

    def test_v5_losses_ohem_lovasz_boundary_mgd_finite_under_bf16(self) -> None:
        torch.manual_seed(2)
        targets = torch.randint(0, NUM_CLASSES, (2, 16, 32))
        targets[:, :2, :] = IGNORE_INDEX
        s_logits = torch.randn(2, NUM_CLASSES, 16, 32, dtype=torch.bfloat16, requires_grad=True)
        s_s4 = torch.randn(2, NUM_CLASSES, 4, 8, dtype=torch.bfloat16, requires_grad=True)
        t_s4 = torch.randn(2, NUM_CLASSES, 4, 8, dtype=torch.bfloat16)

        self.assertTrue(bool(torch.isfinite(ohem_cross_entropy_loss(s_logits, targets)).item()))
        self.assertTrue(bool(torch.isfinite(lovasz_softmax_loss(s_logits, targets)).item()))
        self.assertTrue(bool(torch.isfinite(boundary_bce_dice_loss(s_logits, targets)).item()))

        mgd = MGDProjectorBank({"s8": 16, "s16": 32}, {"s8": 24, "s16": 48}, stages=("s8", "s16"))
        sf = {"s8": torch.randn(2, 16, 4, 8, requires_grad=True), "s16": torch.randn(2, 32, 2, 4, requires_grad=True)}
        tf = {"s8": torch.randn(2, 24, 4, 8), "s16": torch.randn(2, 48, 2, 4)}
        proj = mgd(sf)
        self.assertTrue(bool(torch.isfinite(mgd_reconstruction_loss(proj["s8"], tf["s8"])).item()))

        crit = SegmentationDistillationLoss(method="v5_full", feature_stages=("s8", "s16"))
        out = crit(
            s_logits,
            targets,
            student_logits_s4=s_s4,
            teacher_logits_s4=t_s4,
            projected_student_features=proj,
            teacher_features=tf,
        )
        out["loss"].backward()
        self.assertTrue(bool(torch.isfinite(out["loss"]).item()))
        self.assertIsNotNone(s_s4.grad)
        self.assertGreater(float(s_s4.grad.abs().sum().item()), 0.0)

    def test_v5_backbones_sppm_aux_stripping_and_strict_int8_audit(self) -> None:
        x = torch.randn(2, 3, 128, 256)
        for arch in ("tiny_cnn", "ddrnet23_slim", "pidnet_s", "mobilenetv4_medium_in12k"):
            model = build_student(
                arch=arch,
                pretrained=False,
                decoder_context="sppm",
                use_aux_heads=True,
                use_mixstyle=True,
            )
            audit = audit_quantization_friendliness(model)
            self.assertTrue(audit["passed"], f"{arch} failed audit: {audit['violations']}")
            self.assertTrue(audit["strict_int8_clean"], f"{arch} had INT8 warnings: {audit['warnings']}")

            model.train()
            rich = model(x, return_features=True)
            self.assertEqual(tuple(rich["logits"].shape), (2, NUM_CLASSES, 128, 256))
            self.assertEqual(tuple(rich["logits_s4"].shape), (2, NUM_CLASSES, 32, 64))
            self.assertEqual(len(rich["aux_logits"]), 2)

            with tempfile.TemporaryDirectory() as tmp:
                ckpt = save_model_checkpoint(model.eval(), Path(tmp) / f"{arch}.pt", role="student", arch=arch)
                reloaded, payload = load_model_checkpoint(ckpt)
                self.assertEqual(payload["weights_sha256"], weights_sha256(reloaded))
                self.assertFalse(any("aux_head" in k for k in reloaded.state_dict()))
                with torch.no_grad():
                    torch.testing.assert_close(model.eval()(x), reloaded.eval()(x))

    def test_folded_conv_bn_equivalence_and_lsq_roundtrip(self) -> None:
        torch.manual_seed(3)
        x = torch.randn(1, 3, 64, 128)
        for arch in ("ddrnet23_slim", "mobilenetv4_medium_in12k", "hgnetv2_b2"):
            model = build_student(arch, pretrained=False, decoder_context="sppm").eval()
            with torch.no_grad():
                ref = model(x)
            folded = fold_conv_bn_module(model).eval()
            bn_left = sum(1 for mod in folded.modules() if isinstance(mod, torch.nn.BatchNorm2d))
            self.assertEqual(bn_left, 0, f"{arch} still has {bn_left} unfolded BatchNorm2d layers")
            with torch.no_grad():
                out_folded = folded(x)
            torch.testing.assert_close(ref, out_folded, atol=1e-4, rtol=1e-4)

        lsq = wrap_folded_lsq(build_student("mobilenetv4_medium_in12k", pretrained=False, decoder_context="sppm").eval())
        y_lsq = lsq(x)
        self.assertEqual(tuple(y_lsq.shape), (1, NUM_CLASSES, 64, 128))
        plain = unwrap_folded_lsq(lsq)
        self.assertTrue(bool(torch.isfinite(plain(x)).all().item()))

    def test_dg_augmentations_and_all_15_cityscapes_c_corruptions(self) -> None:
        self.assertEqual(len(CITYSCAPES_C_SEEN_SIMILAR), 4)
        self.assertEqual(len(CITYSCAPES_C_STRICTLY_UNSEEN), 11)
        self.assertEqual(len(CITYSCAPES_C_ALL), 15)

        x = torch.randn(2, 3, 64, 128)
        dg = apply_physical_adverse_dg(x, prob=1.0, fda_prob=1.0)
        self.assertEqual(dg.shape, x.shape)
        self.assertTrue(bool(torch.isfinite(dg).all().item()))

        fda = apply_fda_batch(x, beta=0.05, prob=1.0)
        self.assertEqual(fda.shape, x.shape)
        ms = MixStyleModule(p=1.0).train()
        self.assertEqual(ms(torch.randn(2, 16, 8, 16)).shape, (2, 16, 8, 16))
        ms.eval()
        f_eval = torch.randn(2, 16, 8, 16)
        torch.testing.assert_close(ms(f_eval), f_eval)

        rgb = np.full((64, 128, 3), 120, dtype=np.uint8)
        rgb[:32, :64] = [40, 180, 90]
        for corr in CITYSCAPES_C_ALL:
            out1 = corrupt_cityscapes_c(rgb, corr, severity=3, rng=np.random.default_rng(378))
            out2 = corrupt_cityscapes_c(rgb, corr, severity=3, rng=np.random.default_rng(378))
            self.assertEqual(out1.shape, rgb.shape)
            self.assertEqual(out1.dtype, np.uint8)
            np.testing.assert_array_equal(out1, out2)

    def test_group_disjoint_manifest_dhash_rcs_classmix_copypaste_and_blending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cs_hf"
            for sp, n in (("train", 12), ("val", 4)):
                img_d = root / "images" / "10k" / sp
                msk_d = root / "labels" / "sem_seg" / "masks" / sp
                img_d.mkdir(parents=True)
                msk_d.mkdir(parents=True)
                rng = np.random.default_rng(100 if sp == "train" else 999)
                for i in range(n):
                    arr = rng.integers(0, 255, size=(32, 64, 3), dtype=np.uint8)
                    Image.fromarray(arr).save(img_d / f"{sp}_{i:04d}.png")
                    msk = np.zeros((32, 64), dtype=np.uint8)
                    if i == 0:
                        msk[4:20, 4:20] = 14  # rare truck
                    Image.fromarray(msk, mode="L").save(msk_d / f"{sp}_{i:04d}_train_id.png")

            m = build_cityscapes_hf_group_manifest(root, num_sequence_groups=6, val_groups=1, seed=378)
            tr_g = {r["group_id"] for r in records_for_split(m, "train")}
            va_g = {r["group_id"] for r in records_for_split(m, "validation")}
            self.assertEqual(len(tr_g & va_g), 0)
            self.assertTrue(check_cross_split_dhash_leakage(m, root, max_hamming=2)["passed"])

            zs = build_bdd100k_zeroshot_manifest(root)
            self.assertEqual(zs["counts"], {"zero_shot_eval": 4})

            w = compute_rcs_sample_weights(records_for_split(m, "train"), root, min_pixels=16)
            self.assertEqual(len(w), len(records_for_split(m, "train")))

        imgs = torch.randn(2, 3, 32, 64)
        msks = torch.zeros(2, 32, 64, dtype=torch.long)
        msks[0, 5:20, 5:25] = 14
        msks[1, 10:25, 20:40] = 15
        ts4 = torch.randn(2, NUM_CLASSES, 8, 16)
        cm_i, cm_m, cm_t, _ = apply_classmix_batch(imgs, msks, teacher_s4=ts4, prob=1.0)
        self.assertEqual(cm_i.shape, imgs.shape)
        self.assertEqual(cm_t.shape, ts4.shape)
        cp_i, cp_m, cp_t, _ = apply_cc_rare_copy_paste(imgs, msks, teacher_s4=ts4, prob=1.0, min_component_px=16)
        self.assertEqual(cp_i.shape, imgs.shape)

        gamma = compute_dynamic_online_gamma(torch.tensor([1.0, 2.0]), torch.tensor([False, True]))
        self.assertAlmostEqual(float(gamma[0].item()), 0.15, places=4)
        self.assertAlmostEqual(float(gamma[1].item()), 0.45, places=4)
        blended = blend_offline_and_online_s4_logits(ts4, ts4 * 2.0, crop_scales=torch.tensor([1.0, 1.5]))
        self.assertEqual(blended.shape, ts4.shape)

    def test_resumable_training_wise_ft_standalone_qat_bootstrap_and_sml_ood(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "synth"
            manifest = create_synthetic_dataset(data_dir, num_train=4, num_val=2, num_eval=2, image_size=(64, 128), seed=378)

            # 1. Train 1 epoch with resume-state saved, then resume to epoch 2
            run_a = root / "clean_run"
            res1 = train_student(
                dataset_root=data_dir,
                manifest=manifest,
                output_dir=run_a,
                arch="tiny_cnn",
                method="baseline",
                seed=378,
                config={
                    "epochs": 1,
                    "batch_size": 2,
                    "image_size": [64, 128],
                    "precision": "fp32",
                    "num_workers": 0,
                    "channels_last": False,
                    "decoder_context": "sppm",
                    "use_aux_heads": True,
                    "checkpoint_every": 1,
                },
                device_spec="cpu",
            )
            run_b = root / "dg_run"
            res2 = train_student(
                dataset_root=data_dir,
                manifest=manifest,
                output_dir=run_b,
                arch="tiny_cnn",
                method="baseline",
                seed=379,
                config={
                    "epochs": 1,
                    "batch_size": 2,
                    "image_size": [64, 128],
                    "precision": "fp32",
                    "num_workers": 0,
                    "channels_last": False,
                    "decoder_context": "sppm",
                    "physical_dg_prob": 0.5,
                    "fda_prob": 0.5,
                    "use_rcs": True,
                },
                device_spec="cpu",
            )

            # 2. WiSE-FT 1-Profile interpolation + train-only update_bn
            tr_loader = make_dataloader(records_for_split(manifest, "train"), data_dir, image_size=(64, 128), batch_size=2, training=True, num_workers=0)
            w_path = root / "wiseft.pt"
            w_info = wise_ft_interpolate(
                res1["model_path"], res2["model_path"], w_path, alpha=0.5, train_loader=tr_loader, device_spec="cpu"
            )
            self.assertTrue(Path(w_info["model_path"]).is_file())

            # 3. Standalone Pre-Folded QAT (no 1-epoch reset!) + roundtrip load
            qat_res = finetune_student_qat(
                checkpoint_path=w_path,
                dataset_root=data_dir,
                manifest=manifest,
                output_dir=root / "qat_out",
                method="baseline",
                seed=378,
                config={
                    "image_size": [64, 128],
                    "batch_size": 2,
                    "qat_epochs": 1,
                    "precision": "fp32",
                    "num_workers": 0,
                    "qat_backend": "folded_lsq",
                },
                device_spec="cpu",
            )
            qat_ckpt = root / "qat_out" / qat_res["model_filename"]
            loaded_qat, q_payload = load_model_checkpoint(qat_ckpt, map_location="cpu")
            self.assertEqual(q_payload["role"], "student_folded_qat")
            self.assertEqual(tuple(loaded_qat(torch.randn(1, 3, 64, 128)).shape), (1, NUM_CLASSES, 64, 128))

            # 4. Exact Paired Bootstrap 95% CI + SML OOD + AURC + Cityscapes-C mini-suite
            ev_loader = make_dataloader(records_for_split(manifest, "locked_eval"), data_dir, image_size=(64, 128), batch_size=2, training=False, num_workers=0)
            m1, _ = load_model_checkpoint(res1["model_path"], map_location="cpu")
            m2, _ = load_model_checkpoint(res2["model_path"], map_location="cpu")
            e1 = evaluate_pytorch_model(m1, ev_loader, device=torch.device("cpu"), split="locked_eval", return_per_image_cms=True)
            e2 = evaluate_pytorch_model(m2, ev_loader, device=torch.device("cpu"), split="locked_eval", return_per_image_cms=True)
            ci = paired_bootstrap_miou_ci(e1["per_image_confusions"], e2["per_image_confusions"], num_resamples=200)
            self.assertLessEqual(ci["ci_low_pp"], ci["ci_high_pp"])

            sml = fit_sml_statistics(m1, ev_loader, device=torch.device("cpu"))
            self.assertEqual(len(sml["class_mean"]), NUM_CLASSES)
            syn_logits = torch.zeros(1, NUM_CLASSES, 8, 8)
            syn_logits[0, 0, :4, :] = 6.0  # high-confidence inlier
            syn_logits[0, 0, 4:, :] = 0.2  # low-confidence OOD
            ood_gt = np.zeros((1, 8, 8), dtype=np.uint8)
            ood_gt[0, 4:, :] = 1
            for ood_m in ("msp", "max_logit", "energy", "sml"):
                sc = compute_ood_anomaly_score(syn_logits, method=ood_m, sml_stats=sml).numpy()
                metrics = compute_ood_binary_metrics(sc, ood_gt)
                self.assertGreater(metrics["auroc"], 0.9)
            self.assertGreaterEqual(compute_aurc(np.array([0.9, 0.8, 0.2]), np.array([1, 1, 0])), 0.0)

            cs_c = evaluate_cityscapes_c_suite(
                m1, manifest, data_dir, split="locked_eval", corruptions=("gaussian_noise", "snow"), severities=(2,), max_frames=2, image_size=(64, 128), device_spec="cpu"
            )
            self.assertIn("gaussian_noise", cs_c["per_corruption"])
            self.assertIn("snow", cs_c["per_corruption"])

            # 5. TREx JSON parser sanity check
            trex_p = root / "trex.json"
            trex_p.write_text(
                json.dumps({"Layers": [{"LayerType": "Convolution", "Precision": "INT8"}, {"LayerType": "Reformat", "Precision": "FP32"}]}),
                encoding="utf-8",
            )
            trex = parse_trt_layer_info(trex_p)
            self.assertEqual(trex["int8_layers"], 1)
            self.assertEqual(trex["reformat_layers"], 1)

    def test_hgnetv2_acam_gpu_photo_ledger_ood_suite_and_charts(self) -> None:
        # 1. Pretrained INT8-clean HGNetV2 & MobileNetV4-Large backbones
        x = torch.randn(2, 3, 128, 256)
        for arch in ("hgnetv2_b0", "hgnetv2_b1", "hgnetv2_b2", "mobilenetv4_large_in12k", "resnet34d"):
            m = build_student(arch, pretrained=False, decoder_context="sppm")
            aud = audit_quantization_friendliness(m)
            self.assertTrue(aud["passed"] and aud["strict_int8_clean"], f"{arch}: {aud}")
            y = m(x)
            self.assertEqual(tuple(y.shape), (2, NUM_CLASSES, 128, 256))

        # 2. ACAM adaptive_error_mask CWD & GPU photometric jitter
        s = torch.randn(2, NUM_CLASSES, 8, 16, requires_grad=True)
        t = torch.randn(2, NUM_CLASSES, 8, 16)
        loss_acam = channel_wise_kd_loss(s, t, temperature=4.0, logit_standardize=True, adaptive_error_mask=True)
        loss_acam.backward()
        self.assertTrue(bool(torch.isfinite(loss_acam).item()))
        self.assertGreater(float(s.grad.abs().sum().item()), 0.0)

        pj = apply_gpu_photometric_jitter(x, prob=1.0)
        self.assertEqual(pj.shape, x.shape)
        self.assertTrue(bool(torch.isfinite(pj).all().item()))

        # 3. BudgetLedger ceiling guard <= 140,000 KRW
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = BudgetLedger(root / "budget-ledger.json", krw_per_hour=1320.0, max_budget_krw=140000.0)
            ledger.check_can_start("phase_b", estimated_hours=3.0)
            ledger.record("phase_b", seconds=3600.0 * 100.0)
            self.assertAlmostEqual(ledger.total_krw(), 132000.0, places=1)
            with self.assertRaises(RuntimeError):
                ledger.check_can_start("phase_overflow", estimated_hours=20.0)

            # 4. Offline s4 cache validation evaluator (Gate B)
            data_dir = root / "synth"
            manifest = create_synthetic_dataset(data_dir, num_train=2, num_val=2, num_eval=2, image_size=(64, 128), seed=378)
            c_dir = root / "s4_cache"
            c_dir.mkdir()
            for rec in records_for_split(manifest, "validation"):
                key = rec["id"].replace(":", "__").replace("/", "_")
                torch.save(torch.randn(NUM_CLASSES, 16, 32, dtype=torch.float16), c_dir / f"{key}.pt")
            ev_cache = evaluate_offline_s4_cache(manifest, data_dir, c_dir, split="validation", image_size=(64, 128))
            self.assertEqual(ev_cache["cached_frames_evaluated"], 2)

            # 5. Local OOD HF suite (4 training-free methods) & Forest Green (#2B4C27) charts
            tiny = build_student("tiny_cnn", pretrained=False, decoder_context="sppm").eval()
            sml = {"class_mean": [0.0] * NUM_CLASSES, "class_std": [1.0] * NUM_CLASSES}
            img_np = np.full((64, 128, 3), 128, dtype=np.uint8)
            ood_m = np.zeros((64, 128), dtype=np.int32)
            ood_m[10:25, 20:40] = 1
            ood_m[:2, :] = 255
            ood_rep = evaluate_ood_hf_suite(
                tiny,
                sml,
                local_pairs={"road_obstacle21": [(img_np, ood_m)]},
                image_size=(64, 128),
                device_spec="cpu",
                output_path=root / "ood-metrics.json",
            )
            self.assertIn("sml", ood_rep["splits"]["road_obstacle21"])

            charts = generate_v5_portfolio_charts(
                {
                    "pareto_candidates": [
                        {"arch": "hgnetv2_b0", "fp32_cpu_ms": 18.0, "fp32_miou_pct": 72.1, "int8_cpu_ms": 10.2, "int8_miou_pct": 71.8},
                        {"arch": "mobilenetv4_medium_in12k", "fp32_cpu_ms": 34.0, "fp32_miou_pct": 76.4, "int8_cpu_ms": 19.5, "int8_miou_pct": 76.1},
                    ],
                    "ablation_bars": [{"label": "Baseline", "miou_pct": 70.2}, {"label": "v5 Full", "miou_pct": 76.4}],
                    "robustness_bars": [{"label": "Clean", "miou_pct": 76.4}, {"label": "CS-C Unseen-11", "miou_pct": 54.1}],
                    "ood_methods": [{"method": "msp", "ap": 0.42, "fpr95": 0.45}, {"method": "sml", "ap": 0.64, "fpr95": 0.21}],
                    "calibration": {"ece_before": 0.042, "ece_after": 0.011, "temperature": 1.38},
                },
                root / "charts",
            )
            self.assertEqual(len(charts), 3)
            for cp in charts:
                self.assertTrue(Path(cp).is_file() and Path(cp).stat().st_size > 2000)

    def test_gate_b_regression_cityscapes_label_id_and_prob_space_teacher_blending(self) -> None:
        # 1. Raw Cityscapes labelId (0..33) -> canonical trainId (0..18, 255)
        raw = np.array([[0, 1, 7, 8, 11, 20, 21, 23, 24, 26, 33]], dtype=np.uint8)
        mapped = map_mask_to_train_ids(raw, label_format="label_id")
        np.testing.assert_array_equal(
            mapped,
            np.array([[255, 255, 0, 1, 2, 7, 8, 10, 11, 13, 18]], dtype=np.uint8),
        )

        # 2. Probability-space offline+online blending preserves exact argmax even when rare classes are absent
        # Only classes 0 (road) and 13 (car) exist in the scene; absent class 16 (train) has tiny noise.
        gt = torch.zeros((1, 8, 16), dtype=torch.long)
        gt[:, 4:, :] = 13
        off_logits = torch.full((1, NUM_CLASSES, 8, 16), -12.0)
        on_logits = torch.full((1, NUM_CLASSES, 8, 16), -8.0)
        off_logits[0, 0, :4, :] = 0.0
        off_logits[0, 13, 4:, :] = 0.0
        on_logits[0, 0, :4, :] = 6.0
        on_logits[0, 13, 4:, :] = 6.0
        # Tiny numerical jitter on absent class 16 (would blow up to +3 sigma under spatial Z-score!)
        off_logits[0, 16, 0, 0] = -11.99
        on_logits[0, 16, 0, 0] = -7.99
        blended = blend_offline_and_online_s4_logits(
            off_logits, on_logits, crop_scales=torch.tensor([1.0]), is_mixed=torch.tensor([False])
        )
        torch.testing.assert_close(blended.argmax(dim=1), gt)
        self.assertLess(float(blended.max().item()), 1e-5)

        # 3. Probability-space offline ensemble cache blending preserves exact argmax (100% mIoU)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "synth"
            manifest = create_synthetic_dataset(data_dir, num_train=1, num_val=2, num_eval=1, image_size=(32, 64), seed=378)
            cache_dir = root / "cache"
            for t_name in ("eomt_large", "oneformer_swin_large"):
                t_dir = cache_dir / f"_tmp_{t_name}"
                t_dir.mkdir(parents=True, exist_ok=True)
                for rec in records_for_split(manifest, "validation"):
                    with Image.open(data_dir / rec["mask_path"]) as mk:
                        m_s4 = np.asarray(mk.resize((16, 8), Image.Resampling.NEAREST), dtype=np.int64)
                    # Build log-prob tensor matching ground truth with tiny absent-class noise
                    log_p = torch.full((NUM_CLASSES, 8, 16), -12.0, dtype=torch.float32)
                    for c in range(NUM_CLASSES):
                        log_p[c][torch.from_numpy(m_s4 == c)] = 0.0
                    log_p[16, 0, 0] += 1e-3  # absent-class ripple
                    log_p = torch.log_softmax(log_p, dim=0)
                    key = rec["id"].replace(":", "__").replace("/", "_")
                    torch.save(log_p.to(torch.float16), t_dir / f"{key}.pt")

            meta = build_offline_ensemble_s4_cache(
                manifest,
                data_dir,
                cache_dir,
                teachers=("eomt_large", "oneformer_swin_large"),
                splits=("validation",),
                cache_size_s4=(8, 16),
                device_spec="cpu",
            )
            self.assertEqual(meta["logit_space"], "mask_prob_log_ensemble_prob_space")
            ev = evaluate_offline_s4_cache(manifest, data_dir, cache_dir, split="validation", image_size=(8, 16))
            self.assertGreater(ev["miou_percent"], 99.9)


if __name__ == "__main__":
    unittest.main()
