"""Independent CPU fixtures for model topology, gradients and native beam scoring."""
import hashlib
from pathlib import Path

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

from lc_rec.beauty_llama_ed import generate, model as implementation


def fresh_model(seed, precision, vocab, max_positions):
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=vocab, hidden_size=64, intermediate_size=96,
                         num_hidden_layers=3, num_attention_heads=4,
                         max_position_embeddings=max_positions, pad_token_id=0)
    model = implementation.EncoderDecoder(LlamaForCausalLM(config), [0, 2], 64,
                                          801, 0.8, precision=precision).eval()
    with torch.no_grad():
        for cross in model.cross.values():
            cross.output.weight.normal_(std=0.03)
    return model


def verify_structure():
    model = fresh_model(191, torch.float32, 53, 32)
    source = torch.tensor([[1, 4, 6, 12], [1, 8, 0, 0]])
    mask = source.ne(0)
    ids = torch.tensor([[1, 5, 9, 11, 3], [1, 7, 13, 22, 18]])
    labels = torch.tensor([[5, 9, 11, 3, 2], [7, 13, 22, 18, 2]])
    with torch.no_grad():
        memory = model.encode(source, mask)
        logits = model(source, mask, ids)
        later_source = source.clone()
        later_source[0, -1] = 17
        encoder_effect = (model.encode(later_source, mask)[0, 0] - memory[0, 0]).abs().max()
        changed = model(later_source, mask, ids)
        cross_effect = (changed[0] - logits[0]).abs().max()
        assert encoder_effect > 1e-3 and cross_effect > 1e-3
        assert torch.equal(changed[1], logits[1])
        later_target = ids.clone()
        later_target[:, -1] = 20
        assert torch.equal(model(source, mask, later_target)[:, :-1], logits[:, :-1])
        pad_noise = source.clone()
        pad_noise[1, 2:] = torch.tensor([28, 30])
        assert torch.equal(model(pad_noise, mask, ids), logits)
        torch.testing.assert_close(model(source[1:, :2], mask[1:, :2], ids[1:]), logits[1:],
                                   atol=1e-6, rtol=1e-6)
        cache = None
        actual = []
        projected = model.project_memory(memory)
        for offset in range(ids.shape[1]):
            step, cache = model.decode(ids[:, offset:offset + 1], memory, mask, past=cache,
                                       projected=projected, cache=True)
            actual.append(step)
        cached = torch.cat(actual, dim=1)
        torch.testing.assert_close(cached, logits, atol=1e-6, rtol=1e-6)
        loss, teacher = model(source, mask, ids, labels)
        reference = -torch.log_softmax(teacher.double() / 0.8, -1).gather(-1, labels[..., None]).mean()
        torch.testing.assert_close(reference, loss.double(), atol=1e-6, rtol=0)
        print(f'Encoder later-to-first effect {float(encoder_effect):.9g}')
        print(f'Decoder conditioned source effect {float(cross_effect):.9g}')
        print('Unrelated user, future target and padding-content invariance pass')
        print(f'Teacher CE {float(loss):.10g}, cached logits max diff {float((cached-logits).abs().max()):.10g}')
    for layer in model.backbone.model.layers:
        layer.self_attn.q_proj = nn.Sequential(layer.self_attn.q_proj, nn.Dropout(0.05))
    model.train()
    outputs = []
    for enabled in (False, True):
        torch.manual_seed(778)
        model.checkpointing = enabled
        model.zero_grad(set_to_none=True)
        loss, _ = model(source, mask, ids, labels)
        loss.backward()
        outputs.append((loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}))
    original, trial = outputs
    assert torch.equal(original[0], trial[0]) and set(original[1]) == set(trial[1])
    for name, gradient in original[1].items():
        assert torch.equal(gradient, trial[1][name]), name
    print(f'Checkpointing exact CPU dropout gradient/loss parity for {len(original[1])} tensors')


def verify_beam():
    model = fresh_model(3945, torch.bfloat16, 135, 128)
    source = torch.tensor([[1, 4, 6, 12], [1, 8, 0, 0]])
    mask = source.ne(0)
    slots = [tuple(range(4 + i * 30, 29 + i * 30)) for i in range(4)]
    beams = generate.BEAMS

    class NativeDriver(LlamaForCausalLM):
        """Use native Transformers beam search over identical target logits."""
        def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                    past_key_values=None, use_cache=None, return_dict=None, **kwargs):
            logits, cache = model.decode(input_ids, self.mem, self.mask, past=past_key_values,
                                         projected=self.proj, cache=bool(use_cache))
            return CausalLMOutputWithPast(logits=logits, past_key_values=cache)

    proposed, _ = generate.beam(model, source, mask, slots)
    driver = NativeDriver(model.backbone.config).eval()
    with torch.no_grad(), torch.autocast('cpu', torch.bfloat16):
        memory = model.encode(source, mask)
        driver.mem = memory.repeat_interleave(beams, dim=0)
        driver.mask = mask.repeat_interleave(beams, dim=0)
        driver.proj = {k: tuple(x.repeat_interleave(beams, dim=0) for x in kv)
                       for k, kv in model.project_memory(memory).items()}
        native = driver.generate(
            torch.ones(2, 1, dtype=torch.long), num_beams=beams, num_return_sequences=beams,
            do_sample=False, early_stopping=True, max_new_tokens=10, return_dict_in_generate=True,
            output_scores=True, use_cache=True,
            prefix_allowed_tokens_fn=lambda batch_id, ids: [*slots, (2,)][len(ids) - 1],
        )
    maximum = 0.
    for i in range(2):
        bounds = slice(i * beams, (i + 1) * beams)
        assert [ids for ids, _ in proposed[i]] == native.sequences[bounds, 1:].tolist()
        maximum = max(maximum, *[abs(left - right) for (_, left), right in
                                zip(proposed[i], native.sequences_scores[bounds].tolist(), strict=True)])
    assert maximum <= 1e-6, maximum
    print(f'Native HF beam search, {2 * beams} ordered candidates matched, max score diff {maximum:.10g}')


def main():
    assert not torch.cuda.is_available(), 'Run with CUDA_VISIBLE_DEVICES empty'
    torch.set_num_threads(1)
    for module in (implementation, generate):
        source = Path(module.__file__)
        print(f'{source.name} SHA-256 {hashlib.sha256(source.read_bytes()).hexdigest()}', flush=True)
    verify_structure()
    verify_beam()


if __name__ == '__main__':
    main()
