"""Decoder depth must not duplicate random initial weights."""
import itertools

import pytest
import torch

from mask2former.modeling.object_decoder import ObjectDecoder


@pytest.mark.parametrize('rope', [False, True])
def test_layers_start_with_independent_weights(rope):
    torch.manual_seed(1234)
    decoder = ObjectDecoder(32, 32, 10, 5, 4, 64, rope=rope)
    for first, second in itertools.combinations(decoder.layers.layers, 2):
        for name, parameter in first.named_parameters():
            other = dict(second.named_parameters())[name]
            assert parameter.data_ptr() != other.data_ptr()
            if parameter.ndim > 1:
                assert not torch.equal(parameter, other), name
