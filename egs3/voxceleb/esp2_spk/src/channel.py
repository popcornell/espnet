"""Per-speaker channel filters, to test whether a model learns the channel.

A speaker verification model trained on closed-set classification can learn
any cue that is constant within a speaker, including the recording channel.
:class:`ChannelArtifact` makes that cue explicit: every key (a speaker label,
or a trial-side identity at test time) gets its own fixed random equalizer,
and every utterance with that key is filtered through it. Random noise or
reverberation changes from one utterance to the next; this filter does not,
so it survives MUSAN and RIR augmentation.

The filter is a linear-phase FIR whose magnitude response is a smooth random
curve: ``num_bands`` gains drawn from ``N(0, gain_db)`` dB, spaced evenly from
0 Hz to Nyquist and interpolated by :func:`scipy.signal.firwin2`. It is scaled
to unit energy, so it colors the spectrum without changing white-noise
loudness. The same ``seed`` and key always give the same filter, in any
process, because the key is hashed with CRC-32 rather than Python's salted
``hash``.

Examples:
    >>> artifact = ChannelArtifact(seed=0)
    >>> np.allclose(artifact.filter("id10001"), artifact.filter("id10001"))
    True
    >>> np.allclose(artifact.filter("id10001"), artifact.filter("id10002"))
    False
    >>> artifact.apply(np.random.randn(48000), "id10001").shape
    (48000,)
"""

from __future__ import annotations

import zlib
from typing import Dict

import numpy as np
from scipy.signal import firwin2, oaconvolve


class ChannelArtifact:
    """A fixed random equalizer per key.

    Args:
        seed: Selects the family of filters; a key maps to a different filter
            under another seed.
        num_bands: Number of random gains across 0 Hz to Nyquist. More bands
            give a more detailed response.
        gain_db: Standard deviation of the gains, in dB. 0 makes every filter
            (nearly) flat.
        num_taps: FIR length. Must be odd, for a type I linear-phase filter
            whose Nyquist gain is free.

    Raises:
        ValueError: If ``num_bands < 2``, ``gain_db < 0`` or ``num_taps`` is
            not a positive odd number.
    """

    def __init__(
        self,
        seed: int = 0,
        num_bands: int = 16,
        gain_db: float = 6.0,
        num_taps: int = 129,
    ) -> None:
        """Check the parameters and start an empty filter cache."""
        if int(num_bands) < 2:
            raise ValueError(f"num_bands must be at least 2, got {num_bands}")
        if float(gain_db) < 0:
            raise ValueError(f"gain_db must be non-negative, got {gain_db}")
        if int(num_taps) < 1 or int(num_taps) % 2 == 0:
            raise ValueError(f"num_taps must be a positive odd number, got {num_taps}")
        self.seed = int(seed)
        self.num_bands = int(num_bands)
        self.gain_db = float(gain_db)
        self.num_taps = int(num_taps)
        self._cache: Dict[str, np.ndarray] = {}

    def filter(self, key: str) -> np.ndarray:
        """Return the unit-energy FIR taps of ``key``.

        Args:
            key: Identity the filter belongs to, such as a speaker label.

        Returns:
            ``(num_taps,)`` float64 array.
        """
        taps = self._cache.get(key)
        if taps is None:
            rng = np.random.default_rng(zlib.crc32(f"{self.seed}:{key}".encode()))
            gains = 10.0 ** (rng.normal(0.0, self.gain_db, self.num_bands) / 20.0)
            taps = firwin2(self.num_taps, np.linspace(0.0, 1.0, self.num_bands), gains)
            taps /= np.linalg.norm(taps)
            self._cache[key] = taps
        return taps

    def apply(self, audio: np.ndarray, key: str) -> np.ndarray:
        """Filter ``audio`` through the filter of ``key``.

        Args:
            audio: 1-D waveform.
            key: Identity whose filter to use.

        Returns:
            The filtered waveform, same length and dtype as ``audio``.
        """
        out = oaconvolve(audio, self.filter(key), mode="same")
        return out.astype(audio.dtype, copy=False)
