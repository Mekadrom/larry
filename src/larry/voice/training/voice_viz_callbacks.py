import math
import textwrap
from abc import ABC, abstractmethod
from typing import Any, cast

import torch
import torchaudio.functional as AF
from matplotlib.figure import Figure

import larry.common.training.trainers as trainers
from larry.common.model.masks import make_non_pad_mask
from larry.common.model.padding import crop_padded
from larry.common.training.viz_callbacks import pick_rows
from larry.text.tokenizer.text_tokenizer import TextTokenizer
from larry.voice.config.model.voice_model_configs import SpeechEncoderDecoderModelConfig
from larry.voice.config.preprocessing.voice_configs import ExcitationConfig, ReferenceMetricsConfig, WorldConfig
from larry.voice.data.dataloading.voice_dataloading import WaveformCollator
from larry.voice.evaluation.reference_metrics import ReferenceMetrics
from larry.voice.evaluation.vocoding import MelVocoder
from larry.voice.features.excitation import ExcitationAnalyzer
from larry.voice.features.world import WorldAnalyzer
from larry.voice.model.prosody import F0Statistics
from larry.voice.model.speech_decoder import SpeechDecoderGeneration, SpeechDecoderModel
from larry.voice.model.speech_encoder import SpeechEncoderModel, SpeechEncoderPreBottleneck
from larry.voice.model.vocoder import LarryVocoder, LarryVocoderGeneration
from larry.voice.training import voice_trainers
from larry.voice.training.intelligibility_probe import IntelligibilityProbe
from larry.voice.utils import collapse_ctc_emissions, unpad


class VoiceVizCallback(trainers.VizCallback, ABC):
    """Superclass for voice viz callbacks."""

    def source_name(self, item: dict[str, Any]) -> str:
        return self.trainer.config.mixture_config.eval_sources[item["source"]].name

    def source_names(self) -> list[str]:
        return [source.name for source in self.trainer.config.mixture_config.eval_sources]

    def log_intelligibility(self, scores: dict[str, float], step: int) -> None:
        for name, value in scores.items():
            self.trainer.metrics.add_scalar(f"viz/intelligibility/{name}", value, step)

    @staticmethod
    def comparison_figure(real_mel: torch.Tensor, fake_mel: torch.Tensor, frame_seconds: float) -> Figure:
        seconds = real_mel.shape[-1] * frame_seconds
        extent = (0.0, seconds, 0.0, float(real_mel.shape[0]))
        lo, hi = float(real_mel.min()), float(real_mel.max())
        diff = fake_mel - real_mel
        limit = max(float(diff.abs().quantile(0.99)), 1e-6)

        fig = Figure(figsize=(14, 10))
        axes = fig.subplots(4, 1, gridspec_kw={"height_ratios": [3, 3, 3, 2]})
        for ax, data, title in ((axes[0], real_mel, "real"), (axes[1], fake_mel, "generated")):
            ax.imshow(data.numpy(), origin="lower", aspect="auto", extent=extent, vmin=lo, vmax=hi)
            ax.set_title(title, loc="left")
            ax.set_ylabel("mel bin")

        image = axes[2].imshow(
            diff.numpy(), origin="lower", aspect="auto", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit
        )
        axes[2].set_title("generated - real", loc="left")
        axes[2].set_ylabel("mel bin")
        axes[2].set_xlabel("seconds")
        fig.colorbar(image, ax=axes[2], fraction=0.02)

        axes[3].plot(real_mel.mean(dim=-1).numpy(), label="real")
        axes[3].plot(fake_mel.mean(dim=-1).numpy(), label="generated")
        axes[3].set_title("average log-mel spectrum", loc="left")
        axes[3].set_xlabel("mel bin")
        axes[3].legend()
        fig.tight_layout()
        return fig


class SpeechEncoderDecoderVizCallback(VoiceVizCallback, ABC):
    def __init__(
            self,
            trainer: trainers.TrainerBase[Any, Any, Any],
            viz_steps: int,
            examples_per_source: int = 2,
            figure_label_rows: int = 3,
    ) -> None:
        """Simple init."""
        super().__init__(trainer, viz_steps)

        self.examples_per_source = examples_per_source
        self.figure_label_rows = figure_label_rows

        self.audio_logged = False

        self.dataset = trainer.eval_loader.dataset
        self.rows = pick_rows(self.dataset.offsets, self.examples_per_source)

    def viz(self, step: int) -> None:
        if not self.trainer.accelerator.is_main_process:
            return

        self.log.info(f"Performing visualization at step {step}")

        if not isinstance(self.trainer, voice_trainers.SpeechEncoderDecoderTrainerBase):
            raise ValueError(f"{type(self).__name__} requires a SpeechEncoderDecoderTrainerBase trainer type")

        items = [self.dataset[k] for k in self.rows]
        collate_fn = self.trainer.make_collate_fn()

        assert collate_fn is not None
        batch = collate_fn(items)

        model = self.trainer.accelerator.unwrap_model(self.trainer.model)
        device = self.trainer.accelerator.device

        self._viz(items, batch, model, model.config, device, step)

    @abstractmethod
    def _viz(
            self,
            items: list[Any],
            batch: dict[str, Any],
            model: SpeechEncoderModel | SpeechDecoderModel,
            model_config: SpeechEncoderDecoderModelConfig,
            device: torch.device,
            step: int,
    ) -> None:
        ...


class SpeechEncoderVizCallback(SpeechEncoderDecoderVizCallback):
    """Visualization callback for a speech tokenizer tasked with CTC alignment.

    Saves audio with captions and mel figures that are captioned/labeled with aligned token placements according to the
    model's confidence when force to output the ground truth tokens.
    """

    def __init__(
            self,
            trainer: trainers.TrainerBase[Any, Any, Any],
            viz_steps: int,
            blank: int,
            tokenizer: TextTokenizer,
    ) -> None:
        super().__init__(trainer, viz_steps)
        self.tokenizer = tokenizer
        self.blank = blank

    def _viz(
            self,
            items: list[Any],
            batch: dict[str, Any],
            model: SpeechEncoderModel | SpeechDecoderModel,
            model_config: SpeechEncoderDecoderModelConfig,
            device: torch.device,
            step: int,
    ) -> None:
        """Logs visualizations of audio as mels with aligned CTC tokens, as well as saving the audio and labels."""
        waveforms = batch["waveforms"].to(device)
        waveform_lengths = batch["waveform_lengths"].to(device)

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad(), self.trainer.accelerator.autocast():
                output = model(waveforms, waveform_lengths)
                mels, mel_lengths = model.frontend(waveforms, waveform_lengths)
        finally:
            model.train(was_training)

        encoder = cast(SpeechEncoderModel, model)
        frame_seconds = cast(SpeechEncoderPreBottleneck, encoder.encoder1).frame_seconds / encoder.config.ctc_upsample
        mel_seconds = model.frontend.hop_length / model_config.sample_rate

        for i, item in enumerate(items):
            log_probs = output.logits[i, :int(output.ctc_lengths[i])].float().cpu()
            target = batch["targets"][i, :int(batch["target_lengths"][i])].cpu()

            greedy = log_probs.argmax(-1)
            forced = self._forced_path(log_probs, target)

            tag = f"viz/{i}/{self.source_name(item)}"
            if not self.audio_logged:
                self.trainer.metrics.add_audio(
                    f"{tag}/audio",
                    batch["waveforms"][i, :int(batch["waveform_lengths"][i])],
                    step,
                    sample_rate=self.trainer.config.mixture_config.sample_rate,
                )

            target_text = self.tokenizer.decode(target.tolist())
            greedy_text = self.tokenizer.decode(collapse_ctc_emissions(greedy, self.blank))
            self.trainer.metrics.add_text(f"{tag}/ctc", "  \n".join([
                f"**target:** {target_text}",
                f"**greedy:** {greedy_text}",
                f"**greedy alignment:** {self._timeline(greedy, frame_seconds)}",
                f"**target alignment:** {self._timeline(forced, frame_seconds)}",
            ]), step)
            self.trainer.metrics.add_figure(f"{tag}/alignment", SpeechEncoderVizCallback.alignment_figure(
                self.tokenizer,
                mels[i, :, :int(mel_lengths[i])].float().cpu(),
                mel_seconds,
                forced,
                frame_seconds,
                target_text,
                greedy_text,
                self.blank,
                figure_label_rows=self.figure_label_rows,
            ), step)

        self.audio_logged = True

    def _forced_path(self, log_probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor | None:
        """Judges CTC emissions for the ground truth labels per position to find where it aligns them."""
        if len(target) == 0:
            return None

        try:
            path, _ = AF.forced_align(log_probs.unsqueeze(0), target.unsqueeze(0).int(), blank=self.blank)
        except RuntimeError:
            return None

        return path[0]

    @staticmethod
    def _token_starts(frames: torch.Tensor, blank: int) -> list[tuple[int, int]]:
        """For non-blank provided tokens, returns the frame where each token appears first."""
        starts: list[tuple[int, int]] = []
        previous = blank
        for t, token in enumerate(frames.tolist()):
            if token != blank and token != previous:
                starts.append((t, token))

            previous = token

        return starts

    def _timeline(self, frames: torch.Tensor | None, frame_seconds: float) -> str:
        """Produces the alignment provided with timings prefixing each token."""
        if frames is None:
            return "(no alignment)"

        return " ".join(
            f"`{t * frame_seconds:.2f}` {self.tokenizer.id_to_piece(token)}"
            for t, token in SpeechEncoderVizCallback._token_starts(frames, self.blank)
        )

    @staticmethod
    def alignment_figure(
            tokenizer: TextTokenizer,
            mels: torch.Tensor,
            mel_seconds: float,
            forced: torch.Tensor | None,
            frame_seconds: float,
            target_text: str,
            greedy_text: str,
            blank: int,
            figure_label_rows: int = 3,
    ) -> Figure:
        """Makes a figure of mels with the top containing the target transcript and alignments and the greedy output."""
        n_mels = mels.shape[0]
        band = n_mels * 0.12 * figure_label_rows
        top = n_mels + band
        duration = mels.shape[-1] * mel_seconds

        fig = Figure(figsize=(14, 5.5))
        ax = fig.subplots()
        ax.set_facecolor("black")
        ax.imshow(mels.numpy(), origin="lower", aspect="auto", extent=(0.0, duration, 0.0, n_mels))
        ax.set_xlim(0.0, duration)
        ax.set_ylim(0.0, top)
        ax.set_yticks([0, n_mels // 2, n_mels])

        if forced is not None:
            for i, (t, token) in enumerate(SpeechEncoderVizCallback._token_starts(forced, blank)):
                x = t * frame_seconds
                y = n_mels + band * (figure_label_rows - i % figure_label_rows - 0.5) / figure_label_rows
                ax.vlines(x, 0.0, y, colors="white", linewidth=0.6, alpha=0.6)
                piece = tokenizer.id_to_piece(token).replace("\u2581", " ").strip() or "\u2581"
                ax.text(
                    x,
                    y,
                    piece,
                    color="white",
                    fontsize=8,
                    ha="left",
                    va="center",
                    clip_on=True,
                    bbox={"boxstyle": "square,pad=0.1", "facecolor": "black", "edgecolor": "none", "alpha": 0.7}
                )

        wrap = 170
        ax.set_title(
            "\n".join(
                textwrap.wrap(f"target: {target_text}", wrap) + textwrap.wrap(f"greedy: {greedy_text}", wrap)
            ),
            loc="left",
            fontsize=8,
            family="monospace",
        )
        ax.set_xlabel("seconds")
        ax.set_ylabel("mel bin")
        fig.tight_layout()
        return fig


class SpeechDecoderVizCallback(SpeechEncoderDecoderVizCallback):
    def __init__(
            self,
            trainer: trainers.TrainerBase[Any, Any, Any],
            viz_steps: int,
            generation_steps: int = 32,
            cfg_scale: float = 2.0,
            sway_coefficient: float | None = -1.0,
            seed: int = 0,
            flat_f0_hz: float = 165.0,
            examples_per_source: int = 2,
            vocoder: MelVocoder | None = None,
            intelligibility: IntelligibilityProbe | None = None,
            prompt_fraction: float = 0.3,
    ) -> None:
        super().__init__(trainer, viz_steps, examples_per_source=examples_per_source)
        self.generation_steps = generation_steps
        self.cfg_scale = cfg_scale
        self.sway_coefficient = sway_coefficient
        self.seed = seed
        self.flat_f0_hz = flat_f0_hz
        self.prompt_fraction = prompt_fraction
        self.vocoder = vocoder
        self.intelligibility = intelligibility
        if intelligibility is not None and vocoder is None:
            raise ValueError("intelligibility needs a vocoder to turn generated mels into audio")

    def prosody_variants(self, batch: dict[str, Any], device: torch.device) -> dict[str, dict[str, Any]]:
        if "f0" not in batch:
            return {"no_f0": {}}

        f0 = batch["f0"].to(device)
        aperiodicity = batch["aperiodicity"].to(device) if "aperiodicity" in batch else None
        stats = F0Statistics.from_f0(f0.float(), f0 > 0)
        flat = torch.where(f0 > 0, torch.full_like(f0, self.flat_f0_hz), torch.zeros_like(f0))
        flat_mean = torch.full((f0.shape[0],), math.log(self.flat_f0_hz), device=device)
        return {
            "true_f0": {
                "f0": f0,
                "aperiodicity": aperiodicity,
                "log_f0_mean": stats.log_f0_mean,
                "log_f0_spread": stats.log_f0_spread,
            },
            "true_contour": {"f0": f0, "aperiodicity": aperiodicity},
            "no_f0": {},
            "flat_f0": {"f0": flat, "aperiodicity": aperiodicity, "log_f0_mean": flat_mean},
        }

    def prompt_units(self, unit_id_lengths: torch.Tensor) -> torch.Tensor:
        return (unit_id_lengths.float() * self.prompt_fraction).long().clamp(min=1)

    def real_offsets(self, name: str, batch: dict[str, Any], upsample: int) -> torch.Tensor:
        unit_id_lengths = batch["unit_id_lengths"]
        if name == "prompted":
            return upsample * self.prompt_units(unit_id_lengths)

        return torch.zeros_like(unit_id_lengths)

    def prompted_variants(
            self,
            decoder: SpeechDecoderModel,
            batch: dict[str, Any],
            device: torch.device,
            speakers: torch.Tensor,
            sampling: dict[str, Any],
            same_clip: bool = True,
    ) -> dict[str, SpeechDecoderGeneration]:
        if not decoder.config.infill_enabled:
            return {}

        upsample = decoder.config.unit_upsample
        units, unit_lengths = batch["unit_ids"].to(device), batch["unit_id_lengths"].to(device)
        f0 = batch["f0"].to(device) if "f0" in batch else None
        aperiodicity = batch["aperiodicity"].to(device) if "aperiodicity" in batch else None
        stats = self.prosody_variants(batch, device).get("true_f0", {})
        pitch = {key: stats[key] for key in ("log_f0_mean", "log_f0_spread") if key in stats}

        mels, _ = decoder.frontend(batch["waveforms"].to(device), batch["waveform_lengths"].to(device))
        split = self.prompt_units(unit_lengths)
        rest = (unit_lengths - split).clamp(min=0)
        frames = upsample * split
        prosody: dict[str, Any] = {}
        for key, values in (("f0", f0), ("aperiodicity", aperiodicity)):
            if values is not None:
                lengths = torch.minimum(upsample * rest, (values.shape[1] - frames).clamp(min=0))
                prosody |= {f"prompt_{key}": values, key: crop_padded(values, frames, lengths)}

        variants: dict[str, SpeechDecoderGeneration] = {}
        if same_clip:
            variants["prompted"] = decoder.continue_prompt(
                units, split, mels, frames, crop_padded(units, split, rest), rest, speakers,
                **sampling, **prosody, **(pitch if f0 is not None else {}),
            )

        if "reference_unit_ids" in batch:
            reference_mels, reference_lengths = decoder.frontend(
                batch["reference_waveforms"].to(device), batch["reference_lengths"].to(device)
            )
            prosody = {}
            if f0 is not None and "reference_f0" in batch:
                prosody = {"prompt_f0": batch["reference_f0"].to(device), "f0": f0, **pitch}
                if aperiodicity is not None and "reference_aperiodicity" in batch:
                    prosody |= {
                        "prompt_aperiodicity": batch["reference_aperiodicity"].to(device),
                        "aperiodicity": aperiodicity,
                    }

            variants["prompted_reference"] = decoder.continue_prompt(
                batch["reference_unit_ids"].to(device),
                batch["reference_unit_id_lengths"].to(device),
                reference_mels,
                reference_lengths,
                units,
                unit_lengths,
                speakers,
                **sampling,
                **prosody,
            )

        return variants

    def generate(
            self,
            decoder: SpeechDecoderModel,
            batch: dict[str, Any],
            device: torch.device,
            same_clip_prompt: bool = True,
    ) -> dict[str, SpeechDecoderGeneration]:
        speakers = decoder.speaker_vectors(batch["reference_waveforms"].to(device), batch["reference_lengths"].to(device))
        units, unit_lengths = batch["unit_ids"].to(device), batch["unit_id_lengths"].to(device)
        generations = {
            name: decoder.generate(units, unit_lengths, speakers, **self.sampling(device), **prosody)
            for name, prosody in self.prosody_variants(batch, device).items()
        }
        generations |= self.prompted_variants(
            decoder, batch, device, speakers, self.sampling(device), same_clip=same_clip_prompt,
        )

        return generations

    def sampling(self, device: torch.device) -> dict[str, Any]:
        return {
            "steps": self.generation_steps,
            "cfg_scale": self.cfg_scale,
            "generator": torch.Generator(device=device).manual_seed(self.seed),
            "sway_coefficient": self.sway_coefficient,
        }

    def real_clips(
            self,
            vocoder: MelVocoder,
            batch: dict[str, Any],
            device: torch.device,
    ) -> dict[str, list[torch.Tensor]]:
        waveforms, waveform_lengths = batch["waveforms"].to(device), batch["waveform_lengths"].to(device)
        mels, mel_lengths = vocoder.frontend(waveforms, waveform_lengths)
        return {"original": unpad(waveforms, waveform_lengths), "vocoded": vocoder.clips(mels, mel_lengths)}

    def _viz(
            self,
            items: list[Any],
            batch: dict[str, Any],
            model: SpeechEncoderModel | SpeechDecoderModel,
            model_config: SpeechEncoderDecoderModelConfig,
            device: torch.device,
            step: int,
    ) -> None:
        decoder = cast(SpeechDecoderModel, model)
        was_training = decoder.training
        decoder.eval()
        rendered: dict[str, list[torch.Tensor]] = {}
        try:
            with torch.no_grad(), self.trainer.accelerator.autocast():
                real, real_lengths = decoder.frontend(
                    batch["waveforms"].to(device), batch["waveform_lengths"].to(device)
                )
                generations = self.generate(decoder, batch, device)
                if self.vocoder is not None:
                    rendered = {
                        name: self.vocoder.clips(generated.mels, generated.mel_lengths)
                        for name, generated in generations.items()
                    }
                    if not self.audio_logged:
                        rendered |= self.real_clips(self.vocoder, batch, device)

            scores = self.score(decoder, device) if self.intelligibility is not None else {}
        finally:
            decoder.train(was_training)

        frame_seconds = model_config.hop_length / model_config.sample_rate
        for name, generated in generations.items():
            offsets = self.real_offsets(name, batch, decoder.config.unit_upsample)
            l1s = []
            for i, item in enumerate(items):
                tag = f"viz/{i}/{self.source_name(item)}/{name}"
                offset = int(offsets[i])
                frames = max(1, min(int(real_lengths[i]) - offset, int(generated.mel_lengths[i])))
                real_mel = real[i, :, offset:offset + frames].float().cpu()
                fake_mel = generated.mels[i, :, :frames].float().cpu()
                l1 = float((fake_mel - real_mel).abs().mean())
                l1s.append(l1)

                self.trainer.metrics.add_figure(
                    f"{tag}/comparison", self.comparison_figure(real_mel, fake_mel, frame_seconds), step
                )
                self.trainer.metrics.add_scalar(f"{tag}/mel_l1", l1, step)

            self.trainer.metrics.add_scalar(f"viz/{name}/mel_l1", sum(l1s) / max(len(l1s), 1), step)

        if self.vocoder is not None:
            for name, clips in rendered.items():
                for i, item in enumerate(items):
                    self.trainer.metrics.add_audio(
                        f"viz/{i}/{self.source_name(item)}/{name}/audio",
                        clips[i],
                        step,
                        sample_rate=self.vocoder.sample_rate,
                    )

            self.audio_logged = True

        self.log_intelligibility(scores, step)

    def score(self, decoder: SpeechDecoderModel, device: torch.device) -> dict[str, float]:
        probe, vocoder = cast(IntelligibilityProbe, self.intelligibility), cast(MelVocoder, self.vocoder)

        def render(batch: dict[str, Any]) -> dict[str, list[torch.Tensor]]:
            with self.trainer.accelerator.autocast():
                return {
                    name: vocoder.clips(generated.mels, generated.mel_lengths)
                    for name, generated in self.generate(decoder, batch, device, same_clip_prompt=False).items()
                }

        def fixed(batch: dict[str, Any]) -> dict[str, list[torch.Tensor]]:
            with self.trainer.accelerator.autocast():
                return self.real_clips(vocoder, batch, device)

        return probe.score(render, vocoder.sample_rate, baseline="vocoded", fixed=fixed)


class VocoderVizCallback(VoiceVizCallback):
    PER_SOURCE_METRICS = (*ExcitationAnalyzer.METRICS, *ReferenceMetrics.METRICS, "f0_median_cents")

    def __init__(
            self,
            trainer: trainers.TrainerBase[Any, Any, Any],
            viz_steps: int,
            examples_per_source: int = 2,
            generation_steps: int = 32,
            step_sweep: tuple[int, ...] = (4, 8, 16, 32),
            sway_coefficient: float | None = -1.0,
            seed: int = 0,
            world: WorldConfig | None = None,
            excitation: ExcitationConfig | None = None,
            reference_metrics: ReferenceMetricsConfig | None = None,
            intelligibility: IntelligibilityProbe | None = None,
    ) -> None:
        super().__init__(trainer, viz_steps)
        self.intelligibility = intelligibility
        self.generation_steps = generation_steps
        self.step_sweep = step_sweep
        self.sway_coefficient = sway_coefficient
        self.seed = seed
        self.world = WorldAnalyzer(world or WorldConfig())
        self.excitation = ExcitationAnalyzer(excitation or ExcitationConfig())
        self.reference_metrics = ReferenceMetrics(reference_metrics or ReferenceMetricsConfig())
        self.dataset = trainer.eval_loader.dataset
        self.rows = pick_rows(self.dataset.offsets, examples_per_source)
        self.reference_logged = False

    def viz(self, step: int) -> None:
        if not self.trainer.accelerator.is_main_process:
            return

        if not isinstance(self.trainer, voice_trainers.VocoderTrainer):
            raise ValueError(f"{type(self).__name__} requires a VocoderTrainer trainer type")

        self.log.info(f"Performing visualization at step {step}")

        items = [self.dataset[k] for k in self.rows]
        batch = WaveformCollator()(items)
        model = cast(LarryVocoder, self.trainer.accelerator.unwrap_model(self.trainer.model))
        vocoder = MelVocoder(model, self.generation_steps, self.seed, self.sway_coefficient)
        device = self.trainer.accelerator.device
        waveforms = batch["waveforms"].to(device)
        waveform_lengths = batch["waveform_lengths"].to(device)

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad(), self.trainer.accelerator.autocast():
                mels, mel_lengths = model.frontend(waveforms, waveform_lengths)
                generated = vocoder.generate(mels, mel_lengths)
                fake_mels, fake_lengths = model.frontend(generated.waveforms, generated.waveform_lengths)
                sweep = {n: vocoder.generate(mels, mel_lengths, steps=n) for n in self.step_sweep}
                sweep_mel_l1 = {n: self._mel_l1(model, mels, mel_lengths, swept) for n, swept in sweep.items()}

            scores = self.score(vocoder, device) if self.intelligibility is not None else {}
        finally:
            model.train(was_training)

        sample_rate = model.config.sample_rate
        totals: dict[str, list[float]] = {}
        for i, item in enumerate(items):
            tag = f"viz/{i}/{self.source_name(item)}"
            n = int(generated.waveform_lengths[i])
            frames = int(torch.minimum(fake_lengths[i], mel_lengths[i]))
            real = waveforms[i, :n].float().cpu()
            fake = generated.waveforms[i, :n].float().cpu()
            real_mel = mels[i, :, :frames].float().cpu()
            fake_mel = fake_mels[i, :, :frames].float().cpu()

            if not self.reference_logged:
                self.trainer.metrics.add_audio(f"{tag}/real", real, step, sample_rate=sample_rate)

            self.trainer.metrics.add_audio(f"{tag}/generated", fake, step, sample_rate=sample_rate)
            frame_seconds = model.config.hop_length / sample_rate
            self.trainer.metrics.add_figure(
                f"{tag}/comparison", self.comparison_figure(real_mel, fake_mel, frame_seconds), step
            )
            scalars = self._scalars(real, fake, real_mel, fake_mel) | self.audio_scalars(real, fake)
            for name, value in scalars.items():
                self.trainer.metrics.add_scalar(f"{tag}/{name}", value, step)
                totals.setdefault(name, []).append(value)
                if name in self.PER_SOURCE_METRICS:
                    totals.setdefault(f"{name}/{self.source_name(item)}", []).append(value)

        for name, values in totals.items():
            self.trainer.metrics.add_scalar(f"viz/{name}", sum(values) / len(values), step)

        for n, value in sweep_mel_l1.items():
            self.trainer.metrics.add_scalar(f"viz/mel_l1_by_steps/{n}", value, step)

        self.reference_logged = True
        self.log_intelligibility(scores, step)

    def score(self, vocoder: MelVocoder, device: torch.device) -> dict[str, float]:
        probe = cast(IntelligibilityProbe, self.intelligibility)

        def render(batch: dict[str, Any]) -> dict[str, list[torch.Tensor]]:
            mels, mel_lengths = vocoder.frontend(batch["waveforms"].to(device), batch["waveform_lengths"].to(device))
            with self.trainer.accelerator.autocast():
                return {"generated": vocoder.clips(mels, mel_lengths)}

        return probe.score(
            render,
            vocoder.sample_rate,
            baseline="original",
            fixed=lambda batch: {"original": unpad(batch["waveforms"], batch["waveform_lengths"])},
        )

    def audio_scalars(self, real: torch.Tensor, fake: torch.Tensor) -> dict[str, float]:
        real_world = self.world.analyze(real)
        scalars = self.world.compare(real_world, self.world.analyze(fake))
        scalars |= self.excitation.compare(
            real.numpy(), fake.numpy(), real_world.voiced, self.world.config.hop_length
        )
        return scalars | self.reference_metrics.compare(real, fake)

    @staticmethod
    def _mel_l1(
            model: LarryVocoder,
            mels: torch.Tensor,
            mel_lengths: torch.Tensor,
            generated: LarryVocoderGeneration,
    ) -> float:
        fake, fake_lengths = model.frontend(generated.waveforms, generated.waveform_lengths)
        frames = min(fake.shape[-1], mels.shape[-1])
        mask = make_non_pad_mask(torch.minimum(fake_lengths, mel_lengths), frames).unsqueeze(1)
        diff = (fake[..., :frames] - mels[..., :frames]).abs() * mask
        return float(diff.sum() / (mask.sum() * mels.shape[1]).clamp(min=1))

    @staticmethod
    def _scalars(
            real: torch.Tensor,
            fake: torch.Tensor,
            real_mel: torch.Tensor,
            fake_mel: torch.Tensor,
    ) -> dict[str, float]:
        third = real_mel.shape[0] // 3
        l1 = (fake_mel - real_mel).abs()
        real_rms = real.square().mean().sqrt().clamp(min=1e-8)
        fake_rms = fake.square().mean().sqrt().clamp(min=1e-8)
        return {
            "mel_l1": float(l1.mean()),
            "mel_l1_high_band": float(l1[2 * third:].mean()),
            "loudness_db_delta": float(20 * torch.log10(fake_rms / real_rms)),
        }
