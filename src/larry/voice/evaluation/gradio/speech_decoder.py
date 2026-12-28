import argparse
import logging
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch
from matplotlib.figure import Figure

from larry.common.model.pretrained import load_pretrained
from larry.common.utils import reexec_with_hash_seed, set_seed_everywhere
from larry.common.utils.init_helpers import import_submodules
from larry.voice.config.evaluation.evaluation_configs import PretrainedVocoderConfig
from larry.voice.config.preprocessing.voice_configs import WorldConfig
from larry.voice.evaluation.gradio.audio import gradio_clip, gradio_waveform
from larry.voice.evaluation.vocoding import MelVocoder
from larry.voice.features.world import WorldAnalyzer
from larry.voice.model.prosody import F0Statistics
from larry.voice.model.speech_decoder import SpeechDecoderGeneration, SpeechDecoderModel
from larry.voice.model.speech_encoder import SpeechEncoderModel
from larry.voice.training.voice_viz_callbacks import VoiceVizCallback

log = logging.getLogger(__name__)


class SpeechDecoderInterface:
    def __init__(
            self,
            decoder: SpeechDecoderModel,
            encoder: SpeechEncoderModel,
            vocoder: MelVocoder,
            device: torch.device,
            seed: int = 0,
            speaker_max_seconds: float = 6.0,
    ) -> None:
        self.decoder = decoder
        self.encoder = encoder
        self.vocoder = vocoder
        self.device = device
        self.seed = seed
        config = decoder.config
        self.sample_rate = config.sample_rate
        self.samples_per_unit = config.hop_length * config.unit_upsample
        units = int(speaker_max_seconds * self.sample_rate) // self.samples_per_unit
        self.speaker_max_samples = units * self.samples_per_unit
        self.world = WorldAnalyzer(WorldConfig(
            sample_rate=self.sample_rate, f0_method="dio", hop_length=config.hop_length, n_aperiodicity_bands=8,
        ))

    @property
    def infill_enabled(self) -> bool:
        return self.decoder.config.infill_enabled

    def batch(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return waveform[None].to(self.device), torch.tensor([waveform.shape[-1]], device=self.device)

    def units(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        unit_ids, frame_lengths = self.encoder.tokenize(*self.batch(waveform))
        return unit_ids[:, :int(frame_lengths[0])], frame_lengths

    def prosody(self, waveform: torch.Tensor) -> dict[str, Any]:
        features = self.world.analyze(waveform)
        return {
            "f0": torch.from_numpy(features.f0)[None].to(self.device),
            "aperiodicity": torch.from_numpy(features.aperiodicity)[None].to(self.device),
        }

    def sampling(self, steps: int, cfg_scale: float) -> dict[str, Any]:
        return {
            "steps": steps,
            "cfg_scale": cfg_scale,
            "generator": torch.Generator(device=self.device).manual_seed(self.seed),
            "sway_coefficient": -1.0,
        }

    def render(
            self,
            source: torch.Tensor,
            speaker: torch.Tensor,
            prefix: bool,
            true_f0: bool,
            steps: int,
            cfg_scale: float,
    ) -> SpeechDecoderGeneration:
        speaker = speaker[:self.speaker_max_samples]
        speaker_vectors = self.decoder.speaker_vectors(*self.batch(speaker))
        units, unit_lengths = self.units(source)
        prosody: dict[str, Any] = {}
        if true_f0:
            prosody = self.prosody(source)
            stats = F0Statistics.from_f0(prosody["f0"], prosody["f0"] > 0)
            prosody |= {"log_f0_mean": stats.log_f0_mean, "log_f0_spread": stats.log_f0_spread}

        if not (prefix and self.infill_enabled):
            sampling = self.sampling(steps, cfg_scale)
            return self.decoder.generate(units, unit_lengths, speaker_vectors, **sampling, **prosody)

        prompt_units, prompt_unit_lengths = self.units(speaker)
        prompt_mels, prompt_mel_lengths = self.decoder.frontend(*self.batch(speaker))
        if true_f0:
            prosody |= {f"prompt_{key}": value for key, value in self.prosody(speaker).items()}

        return self.decoder.continue_prompt(
            prompt_units,
            prompt_unit_lengths,
            prompt_mels,
            prompt_mel_lengths,
            units,
            unit_lengths,
            speaker_vectors,
            **self.sampling(steps, cfg_scale),
            **prosody,
        )

    @torch.inference_mode()
    def infer(
            self,
            source_audio: tuple[int, np.ndarray] | None,
            speaker_audio: tuple[int, np.ndarray] | None,
            prefix: bool,
            true_f0: bool,
            steps: int,
            cfg_scale: float,
    ) -> tuple[Figure, tuple[int, np.ndarray]]:
        source = gradio_waveform(source_audio, self.sample_rate, "source clip")
        speaker = source if speaker_audio is None else gradio_waveform(speaker_audio, self.sample_rate, "speaker clip")

        generated = self.render(source, speaker, prefix, true_f0, int(steps), float(cfg_scale))
        real, real_lengths = self.decoder.frontend(*self.batch(source))
        frames = int(torch.minimum(real_lengths[0], generated.mel_lengths[0]))
        figure = VoiceVizCallback.comparison_figure(
            real[0, :, :frames].float().cpu(), generated.mels[0, :, :frames].float().cpu(), self.vocoder.frame_seconds,
        )
        clip = self.vocoder.clips(generated.mels, generated.mel_lengths)[0]
        return figure, gradio_clip(clip, self.vocoder.sample_rate)

    def launch(self) -> None:
        prefix_label = "prefix the speaker clip (infill)" if self.infill_enabled else "prefix (model has no infill)"
        gr.Interface(
            fn=self.infer,
            inputs=[
                gr.Audio(label="source clip (content)"),
                gr.Audio(label="speaker clip (optional; defaults to the source clip)"),
                gr.Checkbox(value=self.infill_enabled, interactive=self.infill_enabled, label=prefix_label),
                gr.Checkbox(value=True, label="use the source clip's F0"),
                gr.Slider(1, 64, value=32, step=1, label="decoder steps"),
                gr.Slider(1.0, 5.0, value=2.0, step=0.1, label="CFG scale"),
            ],
            outputs=[gr.Plot(label="mels: source, generated, difference"), gr.Audio(label="generated")],
        ).launch()


def main() -> None:
    """Main entrypoint for the gradio interface for re-rendering a clip with the larry-speech-decoder model."""
    argparser = argparse.ArgumentParser(
        prog="eval-speech-decoder",
        description="Entrypoint for the speech decoder gradio eval interface.",
    )
    argparser.add_argument("--seed", type=int, required=False, default=42, help="Seed for generation noise.")
    argparser.add_argument(
        "--model", type=str, required=True,
        help="A local speech decoder model or training checkpoint directory, or a huggingface model id.",
    )
    argparser.add_argument(
        "--speech_encoder", type=str, required=False,
        default="~/.cache/larry/models/voice/larry-speech-encoder/v1/",
        help="The speech encoder that produces the decoder's input units.",
    )
    argparser.add_argument(
        "--vocoder", type=str, required=False, default="~/.cache/larry/models/voice/larry-vocoder/v1/",
        help="The vocoder that turns generated mels into audio.",
    )
    argparser.add_argument(
        "--device", type=str, required=False, default="cuda" if torch.cuda.is_available() else "cpu",
        help="What device to load the models to for inference.",
    )
    args = argparser.parse_args()
    reexec_with_hash_seed(args.seed)

    import_submodules("larry")

    set_seed_everywhere(args.seed)

    device = torch.device(args.device)
    decoder = load_pretrained(SpeechDecoderModel, args.model).to(device).eval()
    encoder = load_pretrained(SpeechEncoderModel, str(Path(args.speech_encoder).expanduser()))
    vocoder_config = PretrainedVocoderConfig(model_path=str(Path(args.vocoder).expanduser()), seed=args.seed)
    vocoder = MelVocoder.from_config(vocoder_config, device)
    vocoder.check_compatible(decoder.config)
    SpeechDecoderInterface(decoder, encoder.to(device).eval(), vocoder, device, args.seed).launch()


if __name__ == "__main__":
    main()
