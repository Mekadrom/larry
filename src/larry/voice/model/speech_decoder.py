import dataclasses
import itertools
from typing import Any, cast

import torch
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from torch import nn

from larry.common.config.model.model_configs import LarryConditionalEncoderBlockModuleConfig, LLMBlockModuleConfig
from larry.common.model.flow import ConditionalFlowMatching, TimestepEmbedding
from larry.common.model.init import WeightInitializer
from larry.common.model.kv_cache import KVCache
from larry.common.model.llm import LarryConditionalEncoderBlock, LarrySimpleEncoderBlock
from larry.common.model.masks import make_non_pad_mask
from larry.common.model.norms import AdaLayerNorm
from larry.common.model.padding import concat_padded, crop_padded
from larry.common.training.training_model import GenerationOutput
from larry.voice.config.model.voice_model_configs import SpeechDecoderModelConfig
from larry.voice.model.prosody import F0RangePredictor, F0Statistics, HarmonicConditioning
from larry.voice.model.speaker_encoder import SpeakerReferenceEncoder
from larry.voice.model.voice_models import SpeechDecoderModelOutput, VoiceModel
from larry.voice.model.voice_modules import TTSLogMelFrontend


@dataclasses.dataclass(kw_only=True)
class SpeechDecoderGeneration(GenerationOutput):
    mels: torch.Tensor
    mel_lengths: torch.Tensor


@dataclasses.dataclass(kw_only=True)
class StreamingCache:
    kv: list[KVCache]
    frames: int
    inputs: torch.Tensor | None = None


def chunk_attention_mask(valid: torch.Tensor, chunk: int | None) -> torch.Tensor:
    if chunk is None:
        return valid

    index = torch.arange(valid.shape[1], device=valid.device) // chunk
    visible = index[None, :] <= index[:, None]
    return (visible[None] & valid.bool()[:, None, :]).unsqueeze(1)


class SpeechCodesUnitEmbedding(nn.Module):
    def __init__(self, config: SpeechDecoderModelConfig) -> None:
        super().__init__()

        self.upsample = config.unit_upsample
        self.unit_embedding = nn.Embedding(config.n_units, config.d_model)
        self.blocks = nn.ModuleList([
            LarrySimpleEncoderBlock(LLMBlockModuleConfig.from_child(config))
            for _ in range(config.n_encoder_layers)
        ])
        self.post_blocks_norm = nn.RMSNorm(config.d_model)
        self.upsampler = nn.ConvTranspose1d(
            config.d_model, config.d_model, kernel_size=self.upsample, stride=self.upsample,
        )
        self.proj = nn.Linear(config.d_model, config.n_mels)

    def forward(
            self, unit_ids: torch.Tensor, unit_id_lengths: torch.Tensor, chunk_units: int | None = None,
    ) -> torch.Tensor:
        mask = make_non_pad_mask(unit_id_lengths, unit_ids.shape[1]).to(unit_ids.device)
        attention_mask = chunk_attention_mask(mask, chunk_units)
        x = self.unit_embedding(unit_ids)
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask).logits

        return self.project(x, mask)

    def forward_chunk(
            self, unit_ids: torch.Tensor, cache: StreamingCache | None = None,
    ) -> tuple[torch.Tensor, StreamingCache]:
        offset = 0 if cache is None else cache.frames
        x = self.unit_embedding(unit_ids)
        kv = []
        for i, block in enumerate(self.blocks):
            output = block(x, kv_cache=None if cache is None else cache.kv[i], position_offset=offset, use_cache=True)
            x = output.logits
            kv.append(cast(KVCache, output.kv_cache))

        mask = torch.ones(unit_ids.shape, device=unit_ids.device)
        return self.project(x, mask), StreamingCache(kv=kv, frames=offset + unit_ids.shape[1])

    def project(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.post_blocks_norm(x) * mask.unsqueeze(-1).to(x.dtype)
        x = self.upsampler(x.transpose(1, 2))
        return self.proj(x.transpose(1, 2)).transpose(1, 2)


class SpeechDecoderVelocityNetwork(nn.Module):
    def __init__(self, config: SpeechDecoderModelConfig, prosody_channels: int = 0) -> None:
        super().__init__()
        in_channels = (3 if config.infill_enabled else 2) * config.n_mels + prosody_channels
        self.embed_kernel_size = 7
        self.embed = nn.Conv1d(in_channels, config.d_model, kernel_size=self.embed_kernel_size)
        self.time = TimestepEmbedding(config.d_model)
        self.blocks = nn.ModuleList([
            LarryConditionalEncoderBlock(LarryConditionalEncoderBlockModuleConfig.from_child(config))
            for _ in range(config.n_backbone_layers)
        ])
        self.final_norm = AdaLayerNorm(config.d_model, config.d_model)
        self.out = nn.Linear(config.d_model, config.n_mels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
            self,
            xt: torch.Tensor,
            t: torch.Tensor,
            speaker_cond: torch.Tensor,
            unit_cond: torch.Tensor,
            mask: torch.Tensor,
            context: torch.Tensor | None = None,
            prosody: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cond = self.time(t) + speaker_cond
        x = self.inputs(xt, unit_cond, mask, context, prosody)
        x = self.embed(F.pad(x, (self.embed_kernel_size - 1, 0))).transpose(1, 2)
        for block in self.blocks:
            x = block(x, cond, mask if attention_mask is None else attention_mask).logits

        return self.out(self.final_norm(x, cond)).transpose(1, 2) * mask.unsqueeze(1)

    def forward_chunk(
            self,
            xt: torch.Tensor,
            t: torch.Tensor,
            speaker_cond: torch.Tensor,
            unit_cond: torch.Tensor,
            context: torch.Tensor | None = None,
            prosody: torch.Tensor | None = None,
            cache: StreamingCache | None = None,
    ) -> tuple[torch.Tensor, StreamingCache]:
        cond = self.time(t) + speaker_cond
        mask = torch.ones(xt.shape[0], xt.shape[-1], device=xt.device, dtype=xt.dtype)
        x = self.inputs(xt, unit_cond, mask, context, prosody)
        history = cache.inputs if cache is not None and cache.inputs is not None else F.pad(
            x[..., :0], (self.embed_kernel_size - 1, 0)
        )
        x = torch.cat([history, x], dim=-1)
        offset = 0 if cache is None else cache.frames
        h = self.embed(x).transpose(1, 2)
        kv = []
        for i, block in enumerate(self.blocks):
            output = block(
                h, cond, kv_cache=None if cache is None else cache.kv[i], position_offset=offset, use_cache=True,
            )
            h = output.logits
            kv.append(cast(KVCache, output.kv_cache))

        velocity = self.out(self.final_norm(h, cond)).transpose(1, 2)
        tail = x[..., x.shape[-1] - (self.embed_kernel_size - 1):]
        return velocity, StreamingCache(kv=kv, frames=offset + xt.shape[-1], inputs=tail)

    @staticmethod
    def inputs(
            xt: torch.Tensor,
            unit_cond: torch.Tensor,
            mask: torch.Tensor,
            context: torch.Tensor | None,
            prosody: torch.Tensor | None,
    ) -> torch.Tensor:
        inputs = [xt, unit_cond] if context is None else [xt, unit_cond, context]
        if prosody is not None:
            inputs.append(prosody.to(xt.dtype))

        return torch.cat(inputs, dim=1) * mask.unsqueeze(1)


class SpeechDecoderModel(VoiceModel[SpeechDecoderModelConfig], PyTorchModelHubMixin, ConditionalFlowMatching):
    def __init__(self, config: SpeechDecoderModelConfig) -> None:
        VoiceModel.__init__(self, config)
        ConditionalFlowMatching.__init__(self, config)

        self.frontend = TTSLogMelFrontend(config.sample_rate, config.n_mels, config.n_fft, config.hop_length)
        self.speaker_encoder = SpeakerReferenceEncoder(
            config.n_mels,
            config.speaker_encoder_channels,
            config.speaker_encoder_layers,
            config.speaker_encoder_kernel_size,
            config.speaker_dim,
            config.speaker_logvar_init,
            config.speaker_prior_momentum,
        )
        self.cfg_null_speaker_embedding = nn.Parameter(torch.zeros(config.speaker_dim))
        self.speaker_projection = nn.Linear(config.speaker_dim, config.d_model)
        self.unit_encoder = SpeechCodesUnitEmbedding(config)
        self.harmonics = None
        self.f0_range = None
        if config.prosody_conditioning:
            self.harmonics = HarmonicConditioning(
                config.harmonic_mode,
                cast(torch.Tensor, self.frontend.mel.mel_scale.fb),
                config.sample_rate,
                config.hop_length,
                config.n_harmonics,
                config.comb_sharpness,
                config.n_aperiodicity_bands if config.use_aperiodicity else None,
            )
            self.f0_range = F0RangePredictor(config.speaker_dim, config.f0_range_hidden_dim)

        self.backbone = SpeechDecoderVelocityNetwork(config, self.harmonics.channels if self.harmonics else 0)
        self.init_weights()

    @torch.no_grad()
    def init_weights(self) -> None:
        # DiT-style: xavier projections, small embeddings and timestep MLP, zeroed modulations and output
        initializer = WeightInitializer("xavier_uniform", 0.02)
        initializer.apply(self)
        for layer in self.backbone.time.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)

        initializer.scale_residuals(self.unit_encoder.blocks, len(self.unit_encoder.blocks))
        self.speaker_encoder.reset_parameters()
        nn.init.zeros_(self.backbone.out.weight)
        nn.init.zeros_(self.backbone.out.bias)
        if self.f0_range is not None:
            self.f0_range.reset_parameters()

    def sample_chunk_units(self) -> int | None:
        generator = self.noise_generator
        device = generator.device if generator is not None else torch.device("cpu")
        chunks = self.config.training_chunk_units
        if not chunks or float(torch.rand(1, device=device, generator=generator)) < self.config.full_context_rate:
            return None

        return chunks[int(torch.randint(len(chunks), (1,), device=device, generator=generator))]

    def mel_attention_mask(self, frame_mask: torch.Tensor, chunk_units: int | None) -> torch.Tensor | None:
        if chunk_units is None:
            return None

        return chunk_attention_mask(frame_mask > 0, chunk_units * self.config.unit_upsample)

    @staticmethod
    def fit_frames(values: torch.Tensor, frames: int) -> torch.Tensor:
        if values.shape[1] >= frames:
            return values[:, :frames]

        padding = [0, 0] * (values.dim() - 2) + [0, frames - values.shape[1]]
        return F.pad(values, padding)

    def prosody(
            self,
            f0: torch.Tensor | None,
            aperiodicity: torch.Tensor | None,
            frame_mask: torch.Tensor,
            log_f0_mean: torch.Tensor | None = None,
            log_f0_spread: torch.Tensor | None = None,
            use_true_f0: bool = False,
    ) -> tuple[torch.Tensor | None, F0Statistics | None]:
        if self.harmonics is None:
            return None, None

        batch_size, frames = frame_mask.shape
        if f0 is None:
            return torch.zeros(batch_size, self.harmonics.channels, frames, device=frame_mask.device), None

        stats = F0Statistics.from_f0(self.fit_frames(f0.float(), frames), frame_mask)
        features, _ = self.contour_prosody(
            stats.contour, stats.voiced, aperiodicity, frame_mask, log_f0_mean, log_f0_spread,
            stats.log_f0 if use_true_f0 else None,
        )
        return features, stats

    def contour_prosody(
            self,
            contour: torch.Tensor,
            voiced: torch.Tensor,
            aperiodicity: torch.Tensor | None,
            frame_mask: torch.Tensor,
            log_f0_mean: torch.Tensor | None = None,
            log_f0_spread: torch.Tensor | None = None,
            log_f0: torch.Tensor | None = None,
            f0_offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.harmonics is not None
        frames = frame_mask.shape[1]
        voiced = self.fit_frames(voiced.float(), frames) * frame_mask
        contour = self.fit_frames(contour.float(), frames) * voiced
        if log_f0 is None:
            assert log_f0_mean is not None and log_f0_spread is not None
            log_f0 = (log_f0_mean[:, None] + log_f0_spread[:, None] * contour) * voiced

        if aperiodicity is not None:
            aperiodicity = self.fit_frames(aperiodicity.float(), frames)

        features = self.harmonics(contour, voiced, log_f0, aperiodicity, f0_offset)
        return features * frame_mask.unsqueeze(1).to(features.dtype), log_f0

    def encode_speakers(
            self, reference_waveforms: torch.Tensor, reference_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mels, mel_lengths = self.frontend(reference_waveforms, reference_lengths)
        return self.speaker_encoder(self.normalize(mels), mel_lengths)

    def speaker_vectors(self, reference_waveforms: torch.Tensor, reference_lengths: torch.Tensor) -> torch.Tensor:
        return self.encode_speakers(reference_waveforms, reference_lengths)[0]

    def sample_speakers(
            self, n: int, seeds: torch.Tensor | None = None, generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return self.speaker_encoder.sample(n, seeds, generator)

    def speaker_conditions(
            self, speaker_vectors: torch.Tensor | None, batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        null_embedding = self.cfg_null_speaker_embedding.expand(batch_size, -1)
        speaker_vectors = null_embedding if speaker_vectors is None else speaker_vectors.to(null_embedding.dtype)
        return speaker_vectors, self.speaker_projection(speaker_vectors), self.speaker_projection(null_embedding)

    def pitch_range(
            self,
            speaker_vectors: torch.Tensor,
            log_f0_mean: torch.Tensor | None = None,
            log_f0_spread: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.f0_range is not None
        mean, log_spread = self.f0_range(speaker_vectors)
        return (
            mean if log_f0_mean is None else log_f0_mean.float(),
            log_spread.exp() if log_f0_spread is None else log_f0_spread.float(),
        )

    def stream(
            self,
            speaker_vectors: torch.Tensor | None,
            batch_size: int,
            steps: int,
            chunk_units: int,
            cfg_scale: float = 1.0,
            generator: torch.Generator | None = None,
            sway_coefficient: float | None = None,
            log_f0_mean: torch.Tensor | None = None,
            log_f0_spread: torch.Tensor | None = None,
    ) -> SpeechDecoderStream:
        return SpeechDecoderStream(
            self, speaker_vectors, batch_size, steps, chunk_units, cfg_scale, generator, sway_coefficient, log_f0_mean,
            log_f0_spread,
        )

    def normalize(self, mels: torch.Tensor) -> torch.Tensor:
        return (mels - self.config.mel_mean) / self.config.mel_std

    def denormalize(self, mels: torch.Tensor) -> torch.Tensor:
        return mels * self.config.mel_std + self.config.mel_mean

    def infill_mask(self, lengths: torch.Tensor, frames: int) -> torch.Tensor:
        generator = self.noise_generator
        fraction = torch.empty(len(lengths), device=lengths.device).uniform_(
            self.config.infill_min_fraction, self.config.infill_max_fraction, generator=generator
        )
        span = (lengths.float() * fraction).long().clamp(min=1)
        offsets = torch.rand(len(lengths), device=lengths.device, generator=generator)
        start = (offsets * (lengths - span + 1).clamp(min=1).float()).long()
        positions = torch.arange(frames, device=lengths.device)[None]
        return (positions >= start[:, None]) & (positions < (start + span)[:, None])

    def forward(
            self,
            unit_ids: torch.Tensor,
            unit_id_lengths: torch.Tensor,
            waveforms: torch.Tensor,
            waveform_lengths: torch.Tensor,
            reference_waveforms: torch.Tensor,
            reference_lengths: torch.Tensor,
            f0: torch.Tensor | None = None,
            aperiodicity: torch.Tensor | None = None,
            use_true_f0: bool = False,
    ) -> SpeechDecoderModelOutput:
        mu, logvar = self.encode_speakers(reference_waveforms, reference_lengths)
        speaker_embs = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        drop = torch.zeros(speaker_embs.shape[0], 1, dtype=torch.bool, device=speaker_embs.device)
        if self.training and self.config.cfg_dropout_rate > 0.0:
            drop = torch.rand(speaker_embs.shape[0], 1, device=speaker_embs.device) < self.config.cfg_dropout_rate
            speaker_embs = torch.where(drop, self.cfg_null_speaker_embedding, speaker_embs)

        mels, mel_lengths = self.frontend(waveforms, waveform_lengths)
        chunk_units = self.sample_chunk_units() if self.training else None
        unit_cond = self.unit_encoder(unit_ids, unit_id_lengths, chunk_units)

        frames = min(mels.shape[-1], unit_cond.shape[-1])
        mels, unit_cond = self.normalize(mels[..., :frames]), unit_cond[..., :frames]
        lengths = torch.minimum(mel_lengths, self.config.unit_upsample * unit_id_lengths).clamp(max=frames)
        frame_mask = make_non_pad_mask(lengths, frames).to(mels.dtype)

        context = None
        loss_mask = frame_mask
        if self.config.infill_enabled:
            hidden = self.infill_mask(lengths, frames)
            context = mels * (~hidden & ~drop).unsqueeze(1) * frame_mask.unsqueeze(1)
            loss_mask = frame_mask * hidden.to(frame_mask.dtype)

        f0_range = f0_range_targets = f0_range_mask = None
        prosody = None
        if self.f0_range is not None:
            mean, log_spread = self.f0_range(speaker_embs)
            prosody, stats = self.prosody(
                f0, aperiodicity, frame_mask > 0, mean.detach(), log_spread.detach().exp(), use_true_f0
            )
            if stats is not None and prosody is not None:
                f0_range = torch.stack([mean, log_spread], dim=1)
                f0_range_targets = torch.stack([stats.log_f0_mean, stats.log_f0_spread.log()], dim=1)
                f0_range_mask = stats.has_range
                if self.training and self.config.f0_dropout_rate > 0.0:
                    keep = torch.rand(prosody.shape[0], device=prosody.device) >= self.config.f0_dropout_rate
                    prosody = prosody * keep.view(-1, 1, 1).to(prosody.dtype)

        attention_mask = self.mel_attention_mask(frame_mask, chunk_units)
        xt, t, target = self.path(mels)
        pred = self.backbone(
            xt, t, self.speaker_projection(speaker_embs), unit_cond, frame_mask, context, prosody, attention_mask,
        )

        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)
        return SpeechDecoderModelOutput(
            logits=pred,
            targets=target,
            mask=loss_mask,
            speaker_mus=mu,
            speaker_logvars=logvar,
            kl=kl,
            speaker_embeddings=speaker_embs,
            prior=unit_cond,
            prior_targets=mels,
            frame_mask=frame_mask,
            f0_range=f0_range,
            f0_range_targets=f0_range_targets,
            f0_range_mask=f0_range_mask,
        )

    def generate(
            self,
            unit_ids: torch.Tensor,
            unit_id_lengths: torch.Tensor,
            speaker_vectors: torch.Tensor | None,
            steps: int,
            cfg_scale: float = 1.0,
            generator: torch.Generator | None = None,
            sway_coefficient: float | None = None,
            prompt_mels: torch.Tensor | None = None,
            prompt_mel_lengths: torch.Tensor | None = None,
            f0: torch.Tensor | None = None,
            aperiodicity: torch.Tensor | None = None,
            log_f0_mean: torch.Tensor | None = None,
            log_f0_spread: torch.Tensor | None = None,
            chunk_units: int | None = None,
            contour: torch.Tensor | None = None,
            voiced: torch.Tensor | None = None,
            noise: torch.Tensor | None = None,
    ) -> SpeechDecoderGeneration:
        if prompt_mels is not None and not self.config.infill_enabled:
            raise ValueError("prompt_mels requires a model trained with infill_enabled")

        unit_cond = self.unit_encoder(unit_ids, unit_id_lengths, chunk_units)
        frames = unit_cond.shape[-1]
        lengths = (self.config.unit_upsample * unit_id_lengths).clamp(max=frames)
        mask = make_non_pad_mask(lengths, frames).to(unit_cond.dtype)
        attention_mask = self.mel_attention_mask(mask, chunk_units)

        speaker_vectors, speaker_cond, null_cond = self.speaker_conditions(speaker_vectors, unit_ids.shape[0])

        prosody = None
        if self.f0_range is not None:
            mean, spread = self.pitch_range(speaker_vectors, log_f0_mean, log_f0_spread)
            if contour is None:
                prosody, _ = self.prosody(f0, aperiodicity, mask > 0, mean, spread)
            elif f0 is not None or voiced is None:
                raise ValueError("pass either f0, or contour together with voiced")
            else:
                prosody, _ = self.contour_prosody(contour, voiced, aperiodicity, mask > 0, mean, spread)

        context = None
        prompt_mask = None
        if self.config.infill_enabled:
            context = torch.zeros(unit_ids.shape[0], self.config.n_mels, frames, device=unit_ids.device)
            if prompt_mels is not None:
                assert prompt_mel_lengths is not None
                width = min(prompt_mels.shape[-1], frames)
                prompt_mask = make_non_pad_mask(prompt_mel_lengths.clamp(max=width), frames).unsqueeze(1)
                context[..., :width] = self.normalize(prompt_mels[..., :width])
                context = context * prompt_mask

        if cfg_scale == 1.0:
            def velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return self.backbone(x, t, speaker_cond, unit_cond, mask, context, prosody, attention_mask)
        else:
            both_speakers = torch.cat([speaker_cond, null_cond])
            both_units = torch.cat([unit_cond, unit_cond])
            both_masks = torch.cat([mask, mask])
            both_contexts = None if context is None else torch.cat([context, torch.zeros_like(context)])
            both_prosody = None if prosody is None else torch.cat([prosody, prosody])
            both_attention = None if attention_mask is None else torch.cat([attention_mask, attention_mask])

            def velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                conditional, unconditional = self.backbone(
                    torch.cat([x, x]), torch.cat([t, t]), both_speakers, both_units, both_masks, both_contexts,
                    both_prosody, both_attention,
                ).chunk(2)
                return unconditional + cfg_scale * (conditional - unconditional)

        shape = (unit_ids.shape[0], self.config.n_mels, frames)
        mels = self.sample(velocity, shape, steps, unit_ids.device, generator, sway_coefficient, noise)
        if prompt_mask is not None and context is not None:
            mels = torch.where(prompt_mask, context, mels)

        return SpeechDecoderGeneration(mels=self.denormalize(mels) * mask.unsqueeze(1), mel_lengths=lengths)

    def continue_prompt(
            self,
            prompt_unit_ids: torch.Tensor,
            prompt_unit_lengths: torch.Tensor,
            prompt_mels: torch.Tensor,
            prompt_mel_lengths: torch.Tensor,
            unit_ids: torch.Tensor,
            unit_id_lengths: torch.Tensor,
            speaker_vectors: torch.Tensor | None,
            steps: int,
            prompt_f0: torch.Tensor | None = None,
            prompt_aperiodicity: torch.Tensor | None = None,
            f0: torch.Tensor | None = None,
            aperiodicity: torch.Tensor | None = None,
            **generate_kwargs: Any,
    ) -> SpeechDecoderGeneration:
        if (f0 is None) != (prompt_f0 is None):
            raise ValueError("pass f0 for both the prompt and the continuation, or for neither")

        if (aperiodicity is None) != (prompt_aperiodicity is None):
            raise ValueError("pass aperiodicity for both the prompt and the continuation, or for neither")

        upsample = self.config.unit_upsample
        prompt_units = torch.minimum(prompt_unit_lengths, prompt_mel_lengths // upsample)
        prompt_frames = upsample * prompt_units
        units, lengths = concat_padded(prompt_unit_ids, prompt_units, unit_ids, unit_id_lengths)
        frames = upsample * unit_id_lengths
        widest = int(prompt_frames.max())
        if f0 is not None and prompt_f0 is not None:
            f0, _ = concat_padded(
                self.fit_frames(prompt_f0, widest), prompt_frames, f0, frames.clamp(max=f0.shape[1]),
            )

        if aperiodicity is not None and prompt_aperiodicity is not None:
            aperiodicity, _ = concat_padded(
                self.fit_frames(prompt_aperiodicity, widest),
                prompt_frames,
                aperiodicity,
                frames.clamp(max=aperiodicity.shape[1]),
            )

        generated = self.generate(
            units,
            lengths,
            speaker_vectors,
            steps,
            prompt_mels=prompt_mels,
            prompt_mel_lengths=prompt_frames,
            f0=f0,
            aperiodicity=aperiodicity,
            **generate_kwargs,
        )
        continuation = (generated.mel_lengths - prompt_frames).clamp(min=0)
        return SpeechDecoderGeneration(
            mels=crop_padded(generated.mels, prompt_frames, continuation, dim=-1), mel_lengths=continuation,
        )


class SpeechDecoderStream:
    def __init__(
            self,
            model: SpeechDecoderModel,
            speaker_vectors: torch.Tensor | None,
            batch_size: int,
            steps: int,
            chunk_units: int,
            cfg_scale: float = 1.0,
            generator: torch.Generator | None = None,
            sway_coefficient: float | None = None,
            log_f0_mean: torch.Tensor | None = None,
            log_f0_spread: torch.Tensor | None = None,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.chunk_units = chunk_units
        self.cfg_scale = cfg_scale
        self.generator = generator
        self.device = model.cfg_null_speaker_embedding.device
        with torch.inference_mode():
            speaker_vectors, speaker_cond, null_cond = model.speaker_conditions(speaker_vectors, batch_size)
            self.speaker_cond = speaker_cond if cfg_scale == 1.0 else torch.cat([speaker_cond, null_cond])
            self.log_f0_mean = self.log_f0_spread = None
            if model.f0_range is not None:
                self.log_f0_mean, self.log_f0_spread = model.pitch_range(speaker_vectors, log_f0_mean, log_f0_spread)

        self.ts = model.timesteps(steps, self.device, sway_coefficient)
        self.unit_cache: StreamingCache | None = None
        self.step_caches: list[StreamingCache | None] = [None] * steps
        self.f0_offset = torch.zeros(batch_size, device=self.device)
        self.finished = False

    @torch.inference_mode()
    def push(
            self,
            unit_ids: torch.Tensor,
            contour: torch.Tensor | None = None,
            voiced: torch.Tensor | None = None,
            aperiodicity: torch.Tensor | None = None,
            noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.finished:
            raise ValueError("the stream already ended with a short chunk")

        n_units = unit_ids.shape[1]
        if not 0 < n_units <= self.chunk_units:
            raise ValueError(f"push between 1 and {self.chunk_units} units at a time, got {n_units}")

        self.finished = n_units < self.chunk_units
        model = self.model
        unit_cond, self.unit_cache = model.unit_encoder.forward_chunk(unit_ids, self.unit_cache)
        frames = unit_cond.shape[-1]
        prosody = self.prosody(contour, voiced, aperiodicity, frames)
        context = torch.zeros_like(unit_cond) if model.config.infill_enabled else None
        if self.cfg_scale != 1.0:
            unit_cond = torch.cat([unit_cond, unit_cond])
            context = None if context is None else torch.cat([context, context])
            prosody = None if prosody is None else torch.cat([prosody, prosody])

        shape = (self.batch_size, model.config.n_mels, frames)
        x = torch.randn(shape, device=self.device, generator=self.generator) if noise is None else noise.to(self.device)
        for step, (t0, t1) in enumerate(itertools.pairwise(self.ts)):
            x = x + (t1 - t0) * self.velocity(x, t0, unit_cond, context, prosody, step)

        return model.denormalize(x)

    def velocity(
            self,
            x: torch.Tensor,
            t: torch.Tensor,
            unit_cond: torch.Tensor,
            context: torch.Tensor | None,
            prosody: torch.Tensor | None,
            step: int,
    ) -> torch.Tensor:
        backbone = self.model.backbone
        if self.cfg_scale == 1.0:
            velocity, self.step_caches[step] = backbone.forward_chunk(
                x, t.expand(x.shape[0]), self.speaker_cond, unit_cond, context, prosody, self.step_caches[step],
            )
            return velocity

        both, self.step_caches[step] = backbone.forward_chunk(
            torch.cat([x, x]), t.expand(2 * x.shape[0]), self.speaker_cond, unit_cond, context, prosody,
            self.step_caches[step],
        )
        conditional, unconditional = both.chunk(2)
        return unconditional + self.cfg_scale * (conditional - unconditional)

    def prosody(
            self,
            contour: torch.Tensor | None,
            voiced: torch.Tensor | None,
            aperiodicity: torch.Tensor | None,
            frames: int,
    ) -> torch.Tensor | None:
        model = self.model
        if model.harmonics is None:
            return None

        if contour is None:
            return torch.zeros(self.batch_size, model.harmonics.channels, frames, device=self.device)

        if voiced is None:
            raise ValueError("contour needs voiced")

        frame_mask = torch.ones(self.batch_size, frames, dtype=torch.bool, device=self.device)
        features, log_f0 = model.contour_prosody(
            contour, voiced, aperiodicity, frame_mask, self.log_f0_mean, self.log_f0_spread, f0_offset=self.f0_offset,
        )
        cycle = model.config.sample_rate / model.config.hop_length
        self.f0_offset = torch.remainder(self.f0_offset + log_f0.exp().sum(dim=1), cycle)
        return features
