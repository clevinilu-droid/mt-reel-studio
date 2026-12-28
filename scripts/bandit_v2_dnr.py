"""
BandIt v2 Multilingual Cinematic 3-Stem Separator (Dialogue / Music / Effects @ 48 kHz).
Standalone PyTorch inference module (zero pytorch_lightning / pandas dependency).
Weights: Politrees/UVR_resources -> models/Bandit/Bandit_v2/{config_dnr_bandit_v2_mus64.yaml, checkpoint-multi_fixed.ckpt}
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import torch
import yaml
from librosa import hz_to_midi, midi_to_hz
from torch import nn
from torch.nn.modules import activation, rnn

try:
    import torchaudio as _ta  # type: ignore
except ImportError:
    _ta = None


class _FallbackSpectrogram(nn.Module):
    """Bit-compatible replacement for torchaudio.transforms.Spectrogram(power=None, normalized=True)."""

    def __init__(
        self,
        n_fft: int = 2048,
        win_length: Optional[int] = 2048,
        hop_length: int = 512,
        pad_mode: str = "reflect",
        window_fn: Callable = torch.hann_window,
        wkwargs: Optional[Dict] = None,
        normalized: bool = True,
        center: bool = True,
        onesided: bool = True,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length if win_length is not None else n_fft
        self.hop_length = hop_length
        self.pad_mode = pad_mode
        self.normalized = normalized
        self.center = center
        self.onesided = onesided
        win = window_fn(self.win_length, **(wkwargs or {}))
        self.register_buffer("window", win)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x_2d = x.reshape(-1, shape[-1])
        spec = torch.stft(
            x_2d,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            pad_mode=self.pad_mode,
            normalized=False,
            onesided=self.onesided,
            return_complex=True,
        )
        if self.normalized:
            spec = spec / self.window.pow(2.0).sum().sqrt()
        return spec.reshape(shape[:-1] + spec.shape[-2:])


class _FallbackInverseSpectrogram(nn.Module):
    """Bit-compatible replacement for torchaudio.transforms.InverseSpectrogram(normalized=True)."""

    def __init__(
        self,
        n_fft: int = 2048,
        win_length: Optional[int] = 2048,
        hop_length: int = 512,
        pad_mode: str = "reflect",
        window_fn: Callable = torch.hann_window,
        wkwargs: Optional[Dict] = None,
        normalized: bool = True,
        center: bool = True,
        onesided: bool = True,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length if win_length is not None else n_fft
        self.hop_length = hop_length
        self.pad_mode = pad_mode
        self.normalized = normalized
        self.center = center
        self.onesided = onesided
        win = window_fn(self.win_length, **(wkwargs or {}))
        self.register_buffer("window", win)

    def forward(self, spec: torch.Tensor, length: Optional[int] = None) -> torch.Tensor:
        if self.normalized:
            spec = spec * self.window.pow(2.0).sum().sqrt()
        shape = spec.shape
        spec_3d = spec.reshape(-1, shape[-2], shape[-1])
        wav = torch.istft(
            spec_3d,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            normalized=False,
            onesided=self.onesided,
            length=length,
        )
        return wav.reshape(shape[:-2] + (wav.shape[-1],))


def _band_widths_from_specs(band_specs: List[Tuple[int, int]]) -> List[int]:
    return [e - i for i, e in band_specs]


def _check_nonzero_bandwidth(band_specs: List[Tuple[int, int]]) -> None:
    for fstart, fend in band_specs:
        if fend - fstart <= 0:
            raise ValueError("Bands cannot be zero-width")


def _check_no_gap(band_specs: List[Tuple[int, int]]) -> None:
    fstart, _ = band_specs[0]
    if fstart != 0:
        raise ValueError("First band must start at 0")
    fend_prev = -1
    for fstart_curr, fend_curr in band_specs:
        if fstart_curr - fend_prev > 1:
            raise ValueError("Bands cannot leave gap")
        fend_prev = fend_curr


def _musical_filterbank(n_bands: int, fs: int, f_min: float, f_max: Optional[float], n_freqs: int) -> torch.Tensor:
    nfft = 2 * (n_freqs - 1)
    df = fs / nfft
    f_max_val = f_max or (fs / 2)
    f_min_val = fs / nfft

    n_octaves = np.log2(f_max_val / f_min_val)
    n_octaves_per_band = n_octaves / n_bands
    bandwidth_mult = np.power(2.0, n_octaves_per_band)

    low_midi = max(0.0, float(hz_to_midi(f_min_val)))
    high_midi = float(hz_to_midi(f_max_val))
    midi_points = np.linspace(low_midi, high_midi, n_bands)
    hz_pts = midi_to_hz(midi_points)

    low_pts = hz_pts / bandwidth_mult
    high_pts = hz_pts * bandwidth_mult

    low_bins = np.floor(low_pts / df).astype(int)
    high_bins = np.ceil(high_pts / df).astype(int)

    fb = np.zeros((n_bands, n_freqs), dtype=np.float64)
    for i in range(n_bands):
        fb[i, low_bins[i] : high_bins[i] + 1] = 1.0
    fb[0, : low_bins[0]] = 1.0
    fb[-1, high_bins[-1] + 1 :] = 1.0
    return torch.as_tensor(fb)


class MusicalBandsplitSpecification:
    def __init__(self, nfft: int, fs: int, n_bands: int, f_min: float = 0.0, f_max: Optional[float] = None) -> None:
        self.fs = fs
        self.nfft = nfft
        self.max_index = nfft // 2 + 1
        self.n_bands = n_bands
        f_max_val = fs / 2 if f_max is None else f_max

        self.filterbank = _musical_filterbank(n_bands, fs, f_min, f_max_val, self.max_index)
        weight_per_bin = torch.sum(self.filterbank, dim=0, keepdim=True)
        normalized_fb = self.filterbank / weight_per_bin

        freq_weights: List[torch.Tensor] = []
        band_specs: List[Tuple[int, int]] = []
        for i in range(self.n_bands):
            active_bins = torch.nonzero(self.filterbank[i, :]).squeeze().tolist()
            if isinstance(active_bins, int):
                active_bins = [active_bins, active_bins]
            if not active_bins:
                continue
            start_index = int(active_bins[0])
            end_index = int(active_bins[-1]) + 1
            band_specs.append((start_index, end_index))
            freq_weights.append(normalized_fb[i, start_index:end_index])

        self.freq_weights = freq_weights
        self.band_specs = band_specs

    def get_band_specs(self) -> List[Tuple[int, int]]:
        return self.band_specs

    def get_freq_weights(self) -> List[torch.Tensor]:
        return self.freq_weights


class NormFC(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        bandwidth: int,
        in_channels: int,
        normalize_channel_independently: bool = False,
        treat_channel_as_feature: bool = True,
    ) -> None:
        super().__init__()
        if not treat_channel_as_feature or normalize_channel_independently:
            raise NotImplementedError
        reim = 2
        norm = nn.LayerNorm(in_channels * bandwidth * reim)
        fc = nn.Linear(in_channels * bandwidth * reim, emb_dim)
        self.combined = nn.Sequential(norm, fc)

    def forward(self, xb: torch.Tensor) -> torch.Tensor:
        return self.combined(xb)


class BandSplitModule(nn.Module):
    def __init__(
        self,
        band_specs: List[Tuple[int, int]],
        emb_dim: int,
        in_channels: int,
        require_no_overlap: bool = False,
        require_no_gap: bool = True,
        normalize_channel_independently: bool = False,
        treat_channel_as_feature: bool = True,
    ) -> None:
        super().__init__()
        _check_nonzero_bandwidth(band_specs)
        if require_no_gap:
            _check_no_gap(band_specs)
        self.band_specs = band_specs
        self.band_widths = _band_widths_from_specs(band_specs)
        self.n_bands = len(band_specs)
        self.emb_dim = emb_dim
        self.norm_fc_modules = nn.ModuleList(
            [
                NormFC(
                    emb_dim=emb_dim,
                    bandwidth=bw,
                    in_channels=in_channels,
                    normalize_channel_independently=normalize_channel_independently,
                    treat_channel_as_feature=treat_channel_as_feature,
                )
                for bw in self.band_widths
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _in_chan, _n_freq, n_time = x.shape
        z = torch.zeros((batch, self.n_bands, n_time, self.emb_dim), device=x.device, dtype=torch.float32)
        x_p = torch.permute(x, (0, 3, 1, 2)).contiguous()
        for i, nfm in enumerate(self.norm_fc_modules):
            fstart, fend = self.band_specs[i]
            xb = torch.view_as_real(x_p[:, :, :, fstart:fend]).reshape(batch, n_time, -1)
            z[:, i, :, :] = nfm(xb).float()
        return z


class ResidualRNN(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        rnn_dim: int,
        bidirectional: bool = True,
        rnn_type: str = "GRU",
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(emb_dim)
        self.rnn = rnn.__dict__[rnn_type](
            input_size=emb_dim,
            hidden_size=rnn_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.fc = nn.Linear(rnn_dim * (2 if bidirectional else 1), emb_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z0 = z
        zn = self.norm(z)
        batch, n_uncrossed, n_across, emb_dim = zn.shape
        zr = zn.reshape(batch * n_uncrossed, n_across, emb_dim)
        zr = self.rnn(zr)[0]
        zr = zr.reshape(batch, n_uncrossed, n_across, -1)
        return self.fc(zr) + z0


class Transpose(nn.Module):
    def __init__(self, dim0: int, dim1: int) -> None:
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z.transpose(self.dim0, self.dim1)


class SeqBandModellingModule(nn.Module):
    def __init__(
        self,
        n_modules: int = 8,
        emb_dim: int = 128,
        rnn_dim: int = 256,
        bidirectional: bool = True,
        rnn_type: str = "GRU",
    ) -> None:
        super().__init__()
        seqband: List[nn.Module] = []
        for _ in range(2 * n_modules):
            seqband.append(ResidualRNN(emb_dim=emb_dim, rnn_dim=rnn_dim, bidirectional=bidirectional, rnn_type=rnn_type))
            seqband.append(Transpose(1, 2))
        self.seqband = nn.Sequential(*seqband)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.seqband(z)


class NormMLP(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        mlp_dim: int,
        bandwidth: int,
        in_channels: int,
        hidden_activation: str = "Tanh",
        hidden_activation_kwargs: Optional[Dict] = None,
        complex_mask: bool = True,
    ) -> None:
        super().__init__()
        act_kw = hidden_activation_kwargs or {}
        self.bandwidth = bandwidth
        self.in_channels = in_channels
        self.complex_mask = complex_mask
        self.reim = 2 if complex_mask else 1

        self.norm = nn.LayerNorm(emb_dim)
        self.hidden = nn.Sequential(
            nn.Linear(emb_dim, mlp_dim),
            activation.__dict__[hidden_activation](**act_kw),
        )
        self.output = nn.Sequential(
            nn.Linear(mlp_dim, bandwidth * in_channels * self.reim * 2),
            nn.GLU(dim=-1),
        )
        self.combined = nn.Sequential(self.norm, self.hidden, self.output)

    def forward(self, qb: torch.Tensor) -> torch.Tensor:
        mb = self.combined(qb).float()
        batch, n_time, _ = mb.shape
        if self.complex_mask:
            mb = mb.reshape(batch, n_time, self.in_channels, self.bandwidth, self.reim).contiguous()
            mb = torch.view_as_complex(mb)
        else:
            mb = mb.reshape(batch, n_time, self.in_channels, self.bandwidth)
        return torch.permute(mb, (0, 2, 3, 1))


class OverlappingMaskEstimationModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        band_specs: List[Tuple[int, int]],
        freq_weights: List[torch.Tensor],
        n_freq: int,
        emb_dim: int,
        mlp_dim: int,
        hidden_activation: str = "Tanh",
        hidden_activation_kwargs: Optional[Dict] = None,
        complex_mask: bool = True,
        norm_mlp_cls: Type[nn.Module] = NormMLP,
        use_freq_weights: bool = True,
    ) -> None:
        super().__init__()
        _check_nonzero_bandwidth(band_specs)
        _check_no_gap(band_specs)
        self.band_widths = _band_widths_from_specs(band_specs)
        self.n_bands = len(band_specs)
        self.n_freq = n_freq
        self.band_specs = band_specs
        self.in_channels = in_channels
        self.norm_mlp = nn.ModuleList(
            [
                norm_mlp_cls(
                    bandwidth=self.band_widths[b],
                    emb_dim=emb_dim,
                    mlp_dim=mlp_dim,
                    in_channels=in_channels,
                    hidden_activation=hidden_activation,
                    hidden_activation_kwargs=hidden_activation_kwargs,
                    complex_mask=complex_mask,
                )
                for b in range(self.n_bands)
            ]
        )
        self.use_freq_weights = bool(freq_weights is not None and use_freq_weights)
        if self.use_freq_weights:
            for i, fw in enumerate(freq_weights):
                self.register_buffer(f"freq_weights/{i}", fw)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        batch, n_bands, n_time, _emb_dim = q.shape
        masks = torch.zeros((batch, self.in_channels, self.n_freq, n_time), device=q.device, dtype=torch.complex64)
        for im in range(n_bands):
            fstart, fend = self.band_specs[im]
            mask = self.norm_mlp[im](q[:, im, :, :])
            if self.use_freq_weights:
                fw = self.get_buffer(f"freq_weights/{im}").to(dtype=torch.float32)[:, None]
                mask = mask * fw
            masks[:, :, fstart:fend, :] += mask
        return masks


class Bandit(nn.Module):
    def __init__(
        self,
        in_channels: int,
        stems: List[str],
        band_type: str = "musical",
        n_bands: int = 64,
        require_no_overlap: bool = False,
        require_no_gap: bool = True,
        normalize_channel_independently: bool = False,
        treat_channel_as_feature: bool = True,
        n_sqm_modules: int = 8,
        emb_dim: int = 128,
        rnn_dim: int = 256,
        bidirectional: bool = True,
        rnn_type: str = "GRU",
        mlp_dim: int = 512,
        hidden_activation: str = "Tanh",
        hidden_activation_kwargs: Optional[Dict] = None,
        complex_mask: bool = True,
        use_freq_weights: bool = True,
        n_fft: int = 2048,
        win_length: Optional[int] = 2048,
        hop_length: int = 512,
        window_fn: str = "hann_window",
        wkwargs: Optional[Dict] = None,
        power: Optional[int] = None,
        center: bool = True,
        normalized: bool = True,
        pad_mode: str = "reflect",
        onesided: bool = True,
        fs: int = 44100,
        **_unused_kwargs,
    ) -> None:
        super().__init__()
        if band_type != "musical" or power is not None:
            raise ValueError(f"Unsupported band_type={band_type} or power={power}")
        self.in_channels = in_channels
        self.stems = list(stems)
        win_callable = torch.__dict__[window_fn]

        if _ta is not None:
            self.stft = _ta.transforms.Spectrogram(
                n_fft=n_fft,
                win_length=win_length,
                hop_length=hop_length,
                pad_mode=pad_mode,
                pad=0,
                window_fn=win_callable,
                wkwargs=wkwargs,
                power=None,
                normalized=normalized,
                center=center,
                onesided=onesided,
            )
            self.istft = _ta.transforms.InverseSpectrogram(
                n_fft=n_fft,
                win_length=win_length,
                hop_length=hop_length,
                pad_mode=pad_mode,
                pad=0,
                window_fn=win_callable,
                wkwargs=wkwargs,
                normalized=normalized,
                center=center,
                onesided=onesided,
            )
        else:
            self.stft = _FallbackSpectrogram(
                n_fft=n_fft,
                win_length=win_length,
                hop_length=hop_length,
                pad_mode=pad_mode,
                window_fn=win_callable,
                wkwargs=wkwargs,
                normalized=normalized,
                center=center,
                onesided=onesided,
            )
            self.istft = _FallbackInverseSpectrogram(
                n_fft=n_fft,
                win_length=win_length,
                hop_length=hop_length,
                pad_mode=pad_mode,
                window_fn=win_callable,
                wkwargs=wkwargs,
                normalized=normalized,
                center=center,
                onesided=onesided,
            )

        self.band_specs = MusicalBandsplitSpecification(nfft=n_fft, fs=fs, n_bands=n_bands)
        self.band_split = BandSplitModule(
            in_channels=in_channels,
            band_specs=self.band_specs.get_band_specs(),
            require_no_overlap=require_no_overlap,
            require_no_gap=require_no_gap,
            normalize_channel_independently=normalize_channel_independently,
            treat_channel_as_feature=treat_channel_as_feature,
            emb_dim=emb_dim,
        )
        self.tf_model = SeqBandModellingModule(
            n_modules=n_sqm_modules,
            emb_dim=emb_dim,
            rnn_dim=rnn_dim,
            bidirectional=bidirectional,
            rnn_type=rnn_type,
        )
        self.mask_estim = nn.ModuleDict(
            {
                stem: OverlappingMaskEstimationModule(
                    band_specs=self.band_specs.get_band_specs(),
                    freq_weights=self.band_specs.get_freq_weights(),
                    n_freq=n_fft // 2 + 1,
                    emb_dim=emb_dim,
                    mlp_dim=mlp_dim,
                    in_channels=in_channels,
                    hidden_activation=hidden_activation,
                    hidden_activation_kwargs=hidden_activation_kwargs,
                    complex_mask=complex_mask,
                    use_freq_weights=use_freq_weights,
                )
                for stem in self.stems
            }
        )

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        # batch: (B, C, T) -> process each channel independently as mono (B*C, 1, T)
        init_shape = batch.shape
        mono = batch.reshape(-1, 1, init_shape[-1])
        dev_type = "cuda" if mono.is_cuda else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            x = self.stft(mono.float())
        length = mono.shape[-1]
        z = self.band_split(x)
        q = self.tf_model(z)

        out_stems: List[torch.Tensor] = []
        for stem in self.stems:
            m = self.mask_estim[stem](q)
            with torch.autocast(device_type=dev_type, enabled=False):
                s = (x * m.to(x.dtype)).reshape(x.shape)
                wav_s = self.istft(s, length).reshape(init_shape[0], init_shape[1], init_shape[2])
            out_stems.append(wav_s)
        return torch.stack(out_stems, dim=1)  # (B, n_stems, C, T)


def load_bandit_v2(
    config_path: Path,
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[Bandit, dict]:
    """Load BandIt v2 Multilingual 3-stem checkpoint & YAML config onto target device."""
    # Safe load ignoring python/tuple tags inside unused training.augmentations section
    class _SafeTupleLoader(yaml.SafeLoader):
        pass

    _SafeTupleLoader.add_constructor(
        "tag:yaml.org,2002:python/tuple",
        lambda loader, node: tuple(loader.construct_sequence(node)),
    )
    cfg = yaml.load(config_path.read_text(encoding="utf-8"), Loader=_SafeTupleLoader)
    model = Bandit(**cfg["kwargs"])
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    model.to(device)
    return model, cfg


def _windowing_array(window_size: int, fade_size: int, device: torch.device) -> torch.Tensor:
    win = torch.ones(window_size, dtype=torch.float32, device=device)
    if fade_size > 0:
        fadein = torch.linspace(0.0, 1.0, fade_size, dtype=torch.float32, device=device)
        fadeout = torch.linspace(1.0, 0.0, fade_size, dtype=torch.float32, device=device)
        win[:fade_size] = fadein
        win[-fade_size:] = fadeout
    return win


@torch.no_grad()
def demix_bandit_v2(
    model: Bandit,
    cfg: dict,
    mix_np: np.ndarray,
    device: torch.device,
    batch_size: Optional[int] = None,
    num_overlap: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """
    Separate stereo 48kHz waveform (shape: [2, T] or [T, 2], float32) into
    {'speech': [2, T], 'music': [2, T], 'sfx': [2, T]} using overlap-add windowing & FP16 autocast.
    """
    if mix_np.ndim == 1:
        mix_np = np.stack([mix_np, mix_np], axis=0)
    elif mix_np.shape[0] != 2 and mix_np.shape[1] == 2:
        mix_np = mix_np.T
    mix_np = np.ascontiguousarray(mix_np, dtype=np.float32)

    audio_cfg = cfg.get("audio") or {}
    inf_cfg = cfg.get("inference") or {}
    chunk_size = int(inf_cfg.get("chunk_size") or audio_cfg.get("chunk_size") or 384000)
    n_ov = int(num_overlap or inf_cfg.get("num_overlap") or 4)
    b_sz = int(batch_size or inf_cfg.get("batch_size") or 8)

    fade_size = chunk_size // 10
    step = chunk_size // n_ov
    border = chunk_size - step
    length_init = mix_np.shape[-1]

    mix_t = torch.from_numpy(mix_np)
    padded = False
    if length_init > 2 * border and border > 0:
        mix_t = nn.functional.pad(mix_t, (border, border), mode="reflect")
        padded = True

    total_len = mix_t.shape[-1]
    n_stems = len(model.stems)

    # Accumulate on CPU float32 so 30-min 48kHz chunks (~1.38 GB for 3 stereo stems) never risk GPU OOM
    result = torch.zeros((n_stems, mix_t.shape[0], total_len), dtype=torch.float32, device="cpu")
    counter = torch.zeros(total_len, dtype=torch.float32, device="cpu")
    win_cpu = _windowing_array(chunk_size, fade_size, torch.device("cpu"))

    use_amp = device.type == "cuda"
    i = 0
    batch_parts: List[torch.Tensor] = []
    batch_locs: List[Tuple[int, int]] = []

    while i < total_len:
        part = mix_t[:, i : i + chunk_size]
        seg_len = part.shape[-1]
        if seg_len < chunk_size:
            pad_mode = "reflect" if seg_len > chunk_size // 2 else "constant"
            part = nn.functional.pad(part, (0, chunk_size - seg_len), mode=pad_mode, value=0.0)
        batch_parts.append(part)
        batch_locs.append((i, seg_len))
        i += step

        if len(batch_parts) >= b_sz or i >= total_len:
            arr = torch.stack(batch_parts, dim=0).to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(arr).to("cpu", dtype=torch.float32)

            for j, (start, s_len) in enumerate(batch_locs):
                first = start == 0
                last = start + step >= total_len
                if fade_size and (first or last):
                    w = win_cpu.clone()
                    if first:
                        w[:fade_size] = 1.0
                    if last:
                        w[-fade_size:] = 1.0
                else:
                    w = win_cpu
                w_seg = w[:s_len]
                result[:, :, start : start + s_len] += pred[j, :, :, :s_len] * w_seg
                counter[start : start + s_len] += w_seg

            batch_parts.clear()
            batch_locs.clear()

    est = result / counter.clamp_min(1e-8)
    if padded:
        est = est[:, :, border:-border]
    est_np = est.numpy()
    return {stem: est_np[idx] for idx, stem in enumerate(model.stems)}
