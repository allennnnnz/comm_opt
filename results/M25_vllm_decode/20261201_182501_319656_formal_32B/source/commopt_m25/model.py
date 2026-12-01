"""Qwen2 model-side handling of partial projections and residual ownership."""

from types import MethodType


def local_projection(linear, call, *args, **kwargs):
    if linear.bias is not None or not linear.reduce_results:
        raise RuntimeError("M25 requires standard bias-free Qwen2 row-parallel projections")
    linear.reduce_results = False
    try:
        return call(*args, **kwargs)
    finally:
        linear.reduce_results = True


def install_forward(model, storage, get_step, on_fused_forward=None):
    original = model.forward

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        step = get_step()
        if step is None or step.kernel is None:
            return original(input_ids, positions, intermediate_tensors, inputs_embeds)
        if intermediate_tensors is not None or inputs_embeds is not None or input_ids is None:
            if step.graph == "NONE":
                return original(input_ids, positions, intermediate_tensors, inputs_embeds)
            raise RuntimeError("M25 graph route was selected for unsupported external model inputs")
        if input_ids.shape[0] != step.padded:
            raise RuntimeError("M25 policy does not match model input token extent")
        if on_fused_forward is not None:
            on_fused_forward(step)
        token_embeddings = self.embed_input_ids(input_ids)
        residual = token_embeddings
        layers = self.layers
        hidden = layers[self.start_layer].input_layernorm(token_embeddings)
        for idx in range(self.start_layer, self.end_layer):
            layer = layers[idx]
            attn = local_projection(layer.self_attn.o_proj, layer.self_attn,
                                    positions=positions, hidden_states=hidden)
            hidden = storage(attn, residual, layer.post_attention_layernorm, step.kernel, idx, "attention")
            mlp = local_projection(layer.mlp.down_proj, layer.mlp, hidden)
            next_norm = layers[idx + 1].input_layernorm if idx + 1 < self.end_layer else self.norm
            hidden = storage(mlp, residual, next_norm, step.kernel, idx, "mlp")
        return hidden

    model.forward = MethodType(forward, model)
