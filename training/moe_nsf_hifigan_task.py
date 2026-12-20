import pathlib
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt

from models.moe_nsf_hifigan.models import MoEGenerator, load_pretrained_with_upcycling
from models.nsf_HiFigan.models import (
    AttrDict,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
)
from training.nsf_HiFigan_task import (
    dynamic_range_compression_torch,
    nsf_HiFigan,
    nsf_HiFigan_dataset,
    wav_aug,
)
from utils.wav2F0 import PITCH_EXTRACTORS_ID_TO_NAME, get_pitch


def router_probs_to_figure(router_probs: torch.Tensor, f0: torch.Tensor):
    """Visualize frame-level expert routing probabilities aligned with F0 contour."""
    probs_np = router_probs.detach().cpu().float().numpy()  # (T, E)
    f0_np = f0.detach().cpu().float().numpy()  # (T,)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 6), dpi=100, sharex=True, gridspec_kw={"height_ratios": [1, 2]}
    )
    ax1.plot(f0_np, color="tab:blue", linewidth=1.2)
    ax1.set_ylabel("F0 (Hz)")
    ax1.set_title("F0 Contour & MoE Expert Routing Probabilities")
    ax1.grid(True, alpha=0.3)

    im = ax2.imshow(
        probs_np.T, aspect="auto", origin="lower", vmin=0.0, vmax=1.0, cmap="viridis"
    )
    ax2.set_ylabel("Expert ID")
    ax2.set_xlabel("Mel Frame")
    fig.colorbar(im, ax=ax2, orientation="vertical", fraction=0.02, pad=0.02)
    plt.tight_layout()
    return fig


class MoE_nsf_HiFigan_dataset(nsf_HiFigan_dataset):
    """
    Extends ``nsf_HiFigan_dataset`` to pass the true unvoiced/voiced mask (``uv`` saved by
    ``process.py``) as ``voiced`` (1.0 = voiced, 0.0 = unvoiced) to the MoE router and
    voiced-masked temporal smoothness loss.
    """

    def get_data(self, index):
        data_path = pathlib.Path(self.data_index[index])
        data = np.load(data_path)
        pe_name = PITCH_EXTRACTORS_ID_TO_NAME[int(data["pe"])]

        def _extract_voiced(npz_obj, f0_arr):
            if "uv" in npz_obj:
                # In utils/wav2F0.py, uv=True means unvoiced
                return (~npz_obj["uv"].astype(bool)).astype(np.float32)
            return (f0_arr > 1.0).astype(np.float32)

        if self.infer or not self.key_aug or random.random() > self.key_aug_prob:
            f0 = data["f0"]
            return {
                "f0": f0,
                "voiced": _extract_voiced(data, f0),
                "spectrogram": data["mel"],
                "audio": data["audio"],
            }

        speed = random.uniform(self.config["aug_min"], self.config["aug_max"])
        crop_mel_frames = int(np.ceil((self.config["crop_mel_frames"] + 4) * speed))
        samples_per_frame = self.config["hop_size"]
        crop_wav_samples = crop_mel_frames * samples_per_frame
        if crop_wav_samples >= data["audio"].shape[0]:
            f0 = data["f0"]
            return {
                "f0": f0,
                "voiced": _extract_voiced(data, f0),
                "spectrogram": data["mel"],
                "audio": data["audio"],
            }

        start = random.randint(0, data["audio"].shape[0] - 1 - crop_wav_samples)
        end = start + crop_wav_samples
        audio = data["audio"][start:end]
        audio_aug = wav_aug(torch.from_numpy(audio), self.config["hop_size"], speed=speed)
        mel_aug = dynamic_range_compression_torch(
            self.mel_spec_transform(audio_aug[None, :])
        )
        f0, uv = get_pitch(
            pe_name,
            audio,
            length=mel_aug.shape[-1],
            hparams=self.config,
            speed=speed,
            interp_uv=True,
        )
        if f0 is None:
            f0_orig = data["f0"]
            return {
                "f0": f0_orig,
                "voiced": _extract_voiced(data, f0_orig),
                "spectrogram": data["mel"],
                "audio": data["audio"],
            }

        audio_aug = audio_aug[2 * samples_per_frame : -2 * samples_per_frame].numpy()
        mel_aug = mel_aug[0, :, 2:-2].T.numpy()
        f0_aug = f0[2:-2] * speed
        voiced_aug = (~uv[2:-2].astype(bool)).astype(np.float32)
        return {
            "f0": f0_aug,
            "voiced": voiced_aug,
            "spectrogram": mel_aug,
            "audio": audio_aug,
        }

    def collater(self, minibatch):
        samples_per_frame = self.config["hop_size"]
        crop_mel_frames = 0 if self.infer else self.config["crop_mel_frames"]

        for record in minibatch:
            if record["spectrogram"].shape[0] < crop_mel_frames:
                for k in ("spectrogram", "audio", "f0", "voiced"):
                    record.pop(k, None)
                continue
            elif record["spectrogram"].shape[0] == crop_mel_frames:
                start = 0
            else:
                start = random.randint(
                    0, record["spectrogram"].shape[0] - 1 - crop_mel_frames
                )
            end = start + crop_mel_frames
            if self.infer:
                record["spectrogram"] = record["spectrogram"].T
            else:
                record["spectrogram"] = record["spectrogram"][start:end].T
                record["f0"] = record["f0"][start:end]
                record["voiced"] = record["voiced"][start:end]

            start_s = start * samples_per_frame
            end_s = end * samples_per_frame
            if self.infer:
                cty = len(record["spectrogram"].T) * samples_per_frame
                record["audio"] = record["audio"][:cty]
                record["audio"] = np.pad(
                    record["audio"], (0, cty - len(record["audio"])), mode="constant"
                )
            else:
                record["audio"] = record["audio"][start_s:end_s]
                record["audio"] = np.pad(
                    record["audio"],
                    (0, (end_s - start_s) - len(record["audio"])),
                    mode="constant",
                )

        if self.volume_aug:
            for record in minibatch:
                if record.get("audio") is None:
                    continue
                audio = record["audio"]
                audio_mel = record["spectrogram"]
                if random.random() < self.volume_aug_prob:
                    max_amp = float(np.max(np.abs(audio))) + 1e-5
                    max_shift = min(3, np.log(1 / max_amp))
                    log_mel_shift = random.uniform(-3, max_shift)
                    audio = audio * np.exp(log_mel_shift)
                    audio_mel = audio_mel + log_mel_shift
                audio_mel = torch.clamp(
                    torch.from_numpy(audio_mel), min=np.log(1e-5)
                ).numpy()
                record["audio"] = audio
                record["spectrogram"] = audio_mel

        valid_records = [r for r in minibatch if "audio" in r]
        audio = np.stack([r["audio"] for r in valid_records]).astype(np.float32)
        spectrogram = np.stack([r["spectrogram"] for r in valid_records]).astype(np.float32)
        f0 = np.stack([r["f0"] for r in valid_records]).astype(np.float32)
        voiced = np.stack([r["voiced"] for r in valid_records]).astype(np.float32)

        return {
            "audio": torch.from_numpy(audio).unsqueeze(1),
            "mel": torch.from_numpy(spectrogram),
            "f0": torch.from_numpy(f0),
            "voiced": torch.from_numpy(voiced),
        }


class MoE_nsf_HiFigan(nsf_HiFigan):
    """
    Lightning Task for training MoE-NSF-HiFiGAN / MoE-PC-NSF-HiFiGAN.
    Integrates:
      - Acoustic-guided MoE auxiliary losses (load balancing, router z-loss, voiced smoothness)
      - Optional GAN warmup (``moe_aux_warmup_steps``) for stabilizing routing before adversarial loss
      - Upcycling loader compatible with both PL checkpoints and exported community generator weights
      - TensorBoard logging of expert entropy and F0-aligned routing heatmaps
    """

    def __init__(self, config):
        super().__init__(config)
        self.moe_lb_weight = float(config.get("moe_lb_weight", 0.01))
        self.moe_z_weight = float(config.get("moe_z_weight", 0.001))
        self.moe_smooth_weight = float(config.get("moe_smooth_weight", 0.005))
        self.moe_aux_warmup_steps = int(config.get("moe_aux_warmup_steps", 0))
        self.moe_lr_scale = float(config.get("moe_lr_scale", 1.0))

    def configure_optimizers(self):
        from utils import build_object_from_class_name

        gen_args = dict(self.config["generater_optimizer_args"])
        if "beta1" in gen_args and "beta2" in gen_args and "betas" not in gen_args:
            gen_args["betas"] = (gen_args["beta1"], gen_args["beta2"])

        if self.moe_lr_scale != 1.0 and gen_args["optimizer_cls"] != "modules.optimizer.muon.Muon_AdamW":
            base_lr = float(gen_args["lr"])
            moe_params, base_params = [], []
            for name, p in self.generator.named_parameters():
                if not p.requires_grad:
                    continue
                if name.startswith("pre_moe.") or name.startswith("source_gates.") or ".router." in name:
                    moe_params.append(p)
                else:
                    base_params.append(p)
            param_groups = []
            if base_params:
                param_groups.append({"params": base_params, "lr": base_lr})
            if moe_params:
                param_groups.append({"params": moe_params, "lr": base_lr * self.moe_lr_scale})
            optG = build_object_from_class_name(
                gen_args["optimizer_cls"],
                torch.optim.Optimizer,
                param_groups,
                **gen_args,
            )
        else:
            optG = self.build_optimizer(self.generator, optimizer_args=gen_args)

        disc_args = dict(self.config["discriminate_optimizer_args"])
        optD = self.build_optimizer(self.discriminator, optimizer_args=disc_args)
        return [optG, optD]

    def on_train_start(self):
        # Ensure updated learning rates & moe_lr_scale take effect even when resuming from a checkpoint
        if self.moe_lr_scale != 1.0:
            opt_g, _ = self.optimizers()
            base_lr = float(self.config["generater_optimizer_args"]["lr"])
            if len(opt_g.param_groups) >= 2:
                opt_g.param_groups[0]["lr"] = base_lr
                opt_g.param_groups[1]["lr"] = base_lr * self.moe_lr_scale
                print(
                    f"| Active generator LRs: backbone={opt_g.param_groups[0]['lr']:.2e}, "
                    f"moe={opt_g.param_groups[1]['lr']:.2e}"
                )

    def build_dataset(self):
        self.train_dataset = MoE_nsf_HiFigan_dataset(
            config=self.config,
            data_dir=pathlib.Path(self.config["DataIndexPath"])
            / self.config["train_set_name"],
        )
        self.valid_dataset = MoE_nsf_HiFigan_dataset(
            config=self.config,
            data_dir=pathlib.Path(self.config["DataIndexPath"])
            / self.config["valid_set_name"],
            infer=True,
        )

    def build_losses_and_metrics(self):
        super().build_losses_and_metrics()
        from torchmetrics import MeanMetric

        self.register_metric("val_moe_entropy", MeanMetric())
        self.register_metric("val_mel_l1", MeanMetric())

    def train_dataloader(self):
        num_workers = int(self.config.get("ds_workers", 4))
        kwargs = dict(
            collate_fn=self.train_dataset.collater,
            batch_size=self.config["batch_size"],
            num_workers=num_workers,
            pin_memory=True,
            shuffle=True,
        )
        if num_workers > 0:
            kwargs["prefetch_factor"] = self.config.get("dataloader_prefetch_factor", 2)
            kwargs["persistent_workers"] = True
        return torch.utils.data.DataLoader(self.train_dataset, **kwargs)

    def val_dataloader(self):
        num_workers = int(self.config.get("ds_workers", 4))
        kwargs = dict(
            collate_fn=self.valid_dataset.collater,
            batch_size=1,
            num_workers=num_workers,
            shuffle=False,
        )
        if num_workers > 0:
            kwargs["prefetch_factor"] = self.config.get("dataloader_prefetch_factor", 2)
        return torch.utils.data.DataLoader(self.valid_dataset, **kwargs)

    def build_model(self):
        cfg = dict(self.config["model_args"])
        cfg.update(
            {
                "sampling_rate": self.config["audio_sample_rate"],
                "num_mels": self.config["audio_num_mel_bins"],
                "hop_size": self.config["hop_size"],
            }
        )
        cfg.setdefault("mini_nsf", True)
        cfg.setdefault("noise_sigma", 0.0)
        h = AttrDict(cfg)
        self.generator = MoEGenerator(h)
        self.discriminator = nn.ModuleDict(
            {
                "msd": MultiScaleDiscriminator(),
                "mpd": MultiPeriodDiscriminator(periods=cfg["discriminator_periods"]),
            }
        )

    def load_pre_train_model(self):
        """
        PyTorch 2.6+ safe loader supporting both Lightning checkpoints (``state_dict``)
        and exported community generator checkpoints (``generator``).
        """
        pre_train_ckpt_path = self.config.get("finetune_ckpt_path")
        blacklist = self.config.get("finetune_ignored_params") or []
        if pre_train_ckpt_path is None:
            raise RuntimeError("finetune_ckpt_path must be set when finetune_enabled=True")

        ckpt = torch.load(pre_train_ckpt_path, map_location="cpu", weights_only=False)
        if "state_dict" in ckpt:
            raw_sd = ckpt["state_dict"]
        elif "generator" in ckpt:
            raw_sd = {f"generator.{k}": v for k, v in ckpt["generator"].items()}
        else:
            raw_sd = ckpt

        state_dict = {}
        for k, v in raw_sd.items():
            if any(k.startswith(b) for b in blacklist):
                continue
            state_dict[k] = v
        return state_dict

    def load_finetune_ckpt(self, state_dict) -> None:
        # Separate generator weights to enable V2 DynamicConv upcycling cleanly
        gen_sd = {
            k[len("generator.") :]: v
            for k, v in state_dict.items()
            if k.startswith("generator.")
        }
        other_sd = {k: v for k, v in state_dict.items() if not k.startswith("generator.")}

        if gen_sd:
            load_pretrained_with_upcycling(self.generator, gen_sd)
        if other_sd:
            super().load_finetune_ckpt(other_sd)

    def Gforward(self, sample):
        wav = self.generator(
            x=sample["mel"],
            f0=sample["f0"],
            voiced=sample.get("voiced", None),
        )
        return {"audio": wav}

    def G2forward(self, sample, pc_aug_num):
        if pc_aug_num <= 0:
            raise ValueError("pc_aug_num should be greater than 0")
        f0 = sample["f0"]
        voiced = sample.get("voiced", None)
        voiced_sub = voiced[:pc_aug_num] if voiced is not None else None

        key_c = (
            2 * torch.rand(pc_aug_num, device=f0.device).unsqueeze(-1) - 1
        ) * self.pc_aug_key
        # (1) c + (-c) = 0
        f0_shift_c = torch.clip(f0[:pc_aug_num] * 2 ** (key_c / 12), max=self.max_f0)
        wav_mixed = self.generator(
            x=sample["mel"],
            f0=torch.cat((f0_shift_c, f0[pc_aug_num:]), dim=0),
            voiced=voiced,
        )
        wav_shift_c, wav_shift_0 = wav_mixed[:pc_aug_num], wav_mixed[pc_aug_num:]
        mel_shift_c = self.TF.dynamic_range_compression_torch(
            self.TF(wav_shift_c.squeeze(1))
        )
        wav_shift_back = self.generator(
            x=mel_shift_c, f0=f0[:pc_aug_num], voiced=voiced_sub
        )
        wav_ret = torch.cat((wav_shift_back, wav_shift_0), dim=0)

        # (2) a + b = c
        key_a_max = self.pc_aug_key + key_c.clamp(max=0)
        key_a_min = -self.pc_aug_key + key_c.clamp(min=0)
        key_a = (key_a_max - key_a_min) * torch.rand(
            pc_aug_num, device=f0.device
        ).unsqueeze(-1) + key_a_min
        f0_shift_a = torch.clip(f0[:pc_aug_num] * 2 ** (key_a / 12), max=self.max_f0)
        wav_shift_a = self.generator(
            x=sample["mel"][:pc_aug_num],
            f0=f0_shift_a,
            voiced=voiced_sub,
        )
        mel_shift_a = self.TF.dynamic_range_compression_torch(
            self.TF(wav_shift_a.squeeze(1))
        )
        wav_shift_ab = self.generator(
            x=mel_shift_a, f0=f0_shift_c, voiced=voiced_sub
        )

        return {
            "audio": wav_ret,
            "audio_shift_c": wav_shift_c,
            "audio_shift_a": wav_shift_a,
            "audio_shift_ab": wav_shift_ab,
        }

    def _training_step(self, sample, batch_idx):
        log_dict = {}
        opt_g, opt_d = self.optimizers()
        warmup_only = (
            self.moe_aux_warmup_steps > 0 and self.global_step < self.moe_aux_warmup_steps
        )

        # 1. Generator forward (reset MoE stats so multi-call pc_aug averages cleanly)
        self.generator.reset_moe_stats()
        pc_aug_num = int(np.ceil(sample["audio"].shape[0] * self.pc_aug_rate))
        pc_aug = self.pc_aug and pc_aug_num > 0
        if pc_aug:
            if not self.generator.mini_nsf:
                raise ValueError(
                    "PC augmentation is only available for generator with MiniNSF module."
                )
            Goutput = self.G2forward(sample=sample, pc_aug_num=pc_aug_num)
            audio_fake = torch.cat(
                (
                    Goutput["audio"],
                    Goutput["audio_shift_c"],
                    Goutput["audio_shift_a"],
                    Goutput["audio_shift_ab"],
                ),
                dim=0,
            )
        else:
            Goutput = self.Gforward(sample=sample)
            audio_fake = Goutput["audio"]

        moe_aux = self.generator.pop_moe_aux_losses(device=sample["audio"].device)

        # 2. Discriminator step (skipped during MoE warmup if configured)
        if not warmup_only:
            Dfake = self.Dforward(Goutput=audio_fake.detach())
            Dtrue = self.Dforward(Goutput=sample["audio"])
            Dloss, Dlog = self.mix_loss.Dloss(Dfake=Dfake, Dtrue=Dtrue)
            log_dict.update(Dlog)

            opt_d.zero_grad()
            self.manual_backward(Dloss)
            if self.clip_grad_norm is not None:
                self.clip_gradients(
                    opt_d,
                    gradient_clip_val=self.clip_grad_norm,
                    gradient_clip_algorithm="norm",
                )
            opt_d.step()

        # Freeze discriminator params during generator backward
        d_trainable_params = [
            p for D in self.discriminator.values() for p in D.parameters() if p.requires_grad
        ]
        for p in d_trainable_params:
            p.requires_grad = False

        # 3. Generator step
        if not warmup_only:
            GDfake = self.Dforward(Goutput=audio_fake)
            GDtrue = self.Dforward(Goutput=sample["audio"])
            GDloss, GDlog = self.mix_loss.GDloss(GDfake=GDfake, GDtrue=GDtrue)
            log_dict.update(GDlog)
        else:
            GDloss = sample["audio"].new_zeros(())

        if pc_aug:
            pc_wav_loss = F.l1_loss(Goutput["audio_shift_ab"], Goutput["audio_shift_c"]) * 30
            sample_for_loss = {
                "audio": torch.cat((sample["audio"], Goutput["audio_shift_c"]), dim=0)
            }
            Goutput_for_loss = {
                "audio": torch.cat((Goutput["audio"], Goutput["audio_shift_ab"]), dim=0)
            }
            log_dict["pc_wav_loss"] = pc_wav_loss
        else:
            pc_wav_loss = 0
            sample_for_loss = sample
            Goutput_for_loss = Goutput

        spec_loss, Auxlog = self.mix_loss.Auxloss(
            Goutput=Goutput_for_loss, sample=sample_for_loss
        )
        moe_loss = (
            self.moe_lb_weight * moe_aux["lb_loss"]
            + self.moe_z_weight * moe_aux["z_loss"]
            + self.moe_smooth_weight * moe_aux["smooth_loss"]
        )

        log_dict.update(Auxlog)
        log_dict["moe_lb_loss"] = (self.moe_lb_weight * moe_aux["lb_loss"]).detach()
        log_dict["moe_z_loss"] = (self.moe_z_weight * moe_aux["z_loss"]).detach()
        log_dict["moe_smooth_loss"] = (
            self.moe_smooth_weight * moe_aux["smooth_loss"]
        ).detach()

        Gloss = GDloss + spec_loss + pc_wav_loss + moe_loss

        opt_g.zero_grad()
        self.manual_backward(Gloss)
        if self.clip_grad_norm is not None:
            self.clip_gradients(
                opt_g,
                gradient_clip_val=self.clip_grad_norm,
                gradient_clip_algorithm="norm",
            )
        opt_g.step()

        if self.logger is not None and self.global_step % self.config["log_interval"] == 0:
            tb_extra = {
                "training/moe_entropy": moe_aux["entropy"].detach(),
                "training/moe_lb_raw": moe_aux["lb_loss"].detach(),
                "training/moe_smooth_raw": moe_aux["smooth_loss"].detach(),
            }
            if len(self.generator.pre_moe) > 0:
                tb_extra["training/moe_gamma_mean"] = torch.stack(
                    [b.gamma.detach().abs().mean() for b in self.generator.pre_moe]
                ).mean()
            self.logger.log_metrics(tb_extra, step=self.global_step)

        for p in d_trainable_params:
            p.requires_grad = True

        return log_dict

    def _validation_step(self, sample, batch_idx):
        self.generator.reset_moe_stats()
        wav = self.Gforward(sample)["audio"]
        moe_aux = self.generator.pop_moe_aux_losses(device=sample["audio"].device)

        with torch.no_grad():
            mel_pred = self.TF.dynamic_range_compression_torch(self.TF(wav.squeeze(1)))
            mel_gt = self.TF.dynamic_range_compression_torch(self.TF(sample["audio"].squeeze(1)))
            val_mel_l1 = F.l1_loss(mel_pred, mel_gt)

            stfts = self.stft.exc(wav.squeeze(0).cpu().float())
            Gstfts = self.stft.exc(sample["audio"].squeeze(0).cpu().float())
            stfts_log10 = torch.log10(torch.clamp(stfts, min=1e-7))
            Gstfts_log10 = torch.log10(torch.clamp(Gstfts, min=1e-7))

            if self.global_rank == 0 and self.logger is not None:
                self.plot_mel(
                    batch_idx,
                    Gstfts_log10.transpose(1, 2),
                    stfts_log10.transpose(1, 2),
                    name=f"log10stft_{batch_idx}",
                )
                if moe_aux["router_probs"] is not None:
                    fig = router_probs_to_figure(
                        moe_aux["router_probs"][0], sample["f0"][0]
                    )
                    self.logger.experiment.add_figure(
                        f"moe_routing_{batch_idx}", fig, self.global_step
                    )
                    plt.close(fig)

                self.logger.experiment.add_audio(
                    f"HIFI_{batch_idx}_",
                    wav,
                    sample_rate=self.config["audio_sample_rate"],
                    global_step=self.global_step,
                )
                if batch_idx not in self.logged_gt_wav:
                    self.logger.experiment.add_audio(
                        f"gt_{batch_idx}_",
                        sample["audio"],
                        sample_rate=self.config["audio_sample_rate"],
                        global_step=self.global_step,
                    )
                    self.logged_gt_wav.add(batch_idx)

        if hasattr(self, "val_moe_entropy"):
            self.val_moe_entropy.update(moe_aux["entropy"].to(self.device))
        if hasattr(self, "val_mel_l1"):
            self.val_mel_l1.update(val_mel_l1.to(self.device))

        return {
            "stft_loss": nn.L1Loss()(Gstfts_log10, stfts_log10),
        }, 1
