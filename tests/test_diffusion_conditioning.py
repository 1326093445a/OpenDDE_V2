import pytest
import torch

from opendde.model.modules.diffusion import DiffusionConditioning


def _conditioning() -> DiffusionConditioning:
    module = DiffusionConditioning(
        c_z=2,
        c_z_pair_diffusion=2,
        c_s=4,
        c_s_inputs=3,
        c_noise_embedding=4,
    )
    module.prepare_cache = lambda _relp, z_trunk: z_trunk
    return module


def test_unconditioned_diffusion_drops_single_inputs_and_trunk():
    module = _conditioning()
    noise = torch.tensor([1.0])
    s_trunk = torch.randn(2, 4)
    z_trunk = torch.randn(2, 2, 2)
    first_inputs = torch.randn(2, 3)
    second_inputs = torch.randn(2, 3)

    first_single, first_pair = module(
        noise,
        None,
        first_inputs,
        s_trunk,
        z_trunk,
        None,
        use_conditioning=False,
    )
    second_single, second_pair = module(
        noise,
        None,
        second_inputs,
        3 * s_trunk,
        5 * z_trunk,
        None,
        use_conditioning=False,
    )

    torch.testing.assert_close(first_single, second_single)
    torch.testing.assert_close(first_pair, second_pair)


def test_unconditioned_diffusion_rejects_conditioned_pair_cache():
    module = _conditioning()
    with pytest.raises(ValueError, match="conditioned pair cache"):
        module(
            torch.tensor([1.0]),
            None,
            torch.randn(2, 3),
            torch.randn(2, 4),
            None,
            torch.randn(2, 2, 2),
            use_conditioning=False,
        )


@pytest.mark.parametrize("batch_shape", [(), (2,)])
@pytest.mark.parametrize("pair_width", [8, 16])
def test_pair_row_chunks_keep_compression_and_skip_amp(batch_shape, pair_width):
    torch.manual_seed(11)
    module = DiffusionConditioning(c_z=16, c_z_pair_diffusion=pair_width).eval()
    tokens = 11
    trunk = torch.randn(*batch_shape, tokens, tokens, 16).bfloat16()
    relp = torch.randn(
        *batch_shape, tokens, tokens, module.relpe.linear_no_bias.in_features
    ).bfloat16()
    with torch.no_grad():
        for transition in (module.transition_z1, module.transition_z2):
            transition.linear_no_bias.weight.normal_(std=0.05)
        expected = module.prepare_cache(relp, trunk, disable_amp=True)
        actual = module.prepare_cache(relp, trunk, row_chunk_size=4, disable_amp=True)
    assert actual.dtype == torch.float32
    assert actual.shape == (*batch_shape, tokens, tokens, pair_width)
    torch.testing.assert_close(actual, expected)
