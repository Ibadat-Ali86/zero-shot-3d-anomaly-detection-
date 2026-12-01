
import torch
import torch.nn.functional as F


def encode_learned_prompts(encoder, learner):
    """Candidate differentiable embedding-input path.

    Reconstructs 77 positions from the released 81-position
    prompt output, preserving text and EOS tokens.
    Not authenticated as the historical CVPR implementation.
    """
    model = encoder.open_clip_model
    embeddings, token_ids = learner()

    n_ctx = learner.n_ctx
    length = model.positional_embedding.shape[0]
    token_ids = token_ids.to(embeddings.device)

    assert length == 77
    assert embeddings.shape[1] == length + n_ctx
    assert token_ids.shape[1] == length
    assert model.text_pool_type == "argmax"

    prompt_embeddings = torch.cat([
        embeddings[:, :1],
        embeddings[:, 1:1+n_ctx],
        embeddings[:, 1+n_ctx:-n_ctx],
    ], dim=1)

    placeholders = torch.zeros(
        token_ids.shape[0], n_ctx,
        dtype=token_ids.dtype,
        device=token_ids.device,
    )

    shifted_tokens = torch.cat([
        token_ids[:, :1],
        placeholders,
        token_ids[:, 1:-n_ctx],
    ], dim=1)

    assert prompt_embeddings.shape[1] == length
    assert shifted_tokens.shape[1] == length

    # The installed OpenCLIP model pools by token-ID argmax.
    original_eos = token_ids.argmax(dim=-1)
    shifted_eos = shifted_tokens.argmax(dim=-1)
    assert torch.equal(shifted_eos, original_eos + n_ctx)

    dtype = model.transformer.get_cast_dtype()

    x = prompt_embeddings.to(dtype)
    x = x + model.positional_embedding.to(dtype)
    x = model.transformer(x, attn_mask=model.attn_mask)
    x = model.ln_final(x)

    indices = torch.arange(x.shape[0], device=x.device)
    x = x[indices, shifted_eos]

    projection = model.text_projection
    if projection is not None:
        if isinstance(projection, torch.nn.Linear):
            x = projection(x)
        else:
            x = x @ projection

    x = F.normalize(x, dim=-1)
    assert x.shape[0] == 2
    return x[:1], x[1:2]
