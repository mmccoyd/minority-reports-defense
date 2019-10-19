


# Similar Masking / multi input code
    RNN

    # Keras mask code
    Uses: self.supports_masking, call(x, mask=None), compute_mask(x, mask)
    Embedding -> 1D mask
    core.Masking ->
      takes scalar mask. Masks if last dim is all mask value.
      compute_mask ignores mask arg, returns shape = inputs.shape[:-1]
    core.Lambda -> compute_mask -> shape = result of mask() argument

