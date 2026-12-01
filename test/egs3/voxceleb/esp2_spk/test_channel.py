import numpy as np
import pytest

from egs3.voxceleb.esp2_spk.src.channel import ChannelArtifact


def _response_db(taps, n=512):
    return 20 * np.log10(np.abs(np.fft.rfft(taps, n)) + 1e-12)


def test_a_key_always_gets_the_same_filter_across_instances():
    first = ChannelArtifact(seed=3).filter("id10001")
    # A fresh instance, as in another dataloader worker, rebuilds it exactly.
    np.testing.assert_array_equal(first, ChannelArtifact(seed=3).filter("id10001"))


def test_keys_and_seeds_give_different_filters():
    artifact = ChannelArtifact(seed=0)
    assert not np.allclose(artifact.filter("id10001"), artifact.filter("id10002"))
    assert not np.allclose(
        artifact.filter("id10001"), ChannelArtifact(seed=1).filter("id10001")
    )


def test_filters_have_unit_energy_and_follow_gain_db():
    flat = ChannelArtifact(gain_db=0.0).filter("a")
    colored = ChannelArtifact(gain_db=6.0).filter("a")

    assert np.linalg.norm(colored) == pytest.approx(1.0)
    # Away from the band edges a 0 dB filter is flat; a 6 dB one is not.
    band = slice(20, 236)
    assert np.ptp(_response_db(flat)[band]) < 1.0
    assert np.ptp(_response_db(colored)[band]) > 6.0


def test_apply_keeps_length_and_dtype():
    audio = np.random.default_rng(0).standard_normal(16000).astype(np.float32)
    out = ChannelArtifact().apply(audio, "a")
    assert out.shape == audio.shape and out.dtype == np.float32


@pytest.mark.parametrize(
    "kwargs", [{"num_bands": 1}, {"gain_db": -1.0}, {"num_taps": 128}]
)
def test_invalid_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ChannelArtifact(**kwargs)
