# SICK++ model: BART with a second (commonsense) decoder sharing the encoder.
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers import BartConfig, BartForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput, Seq2SeqLMOutput
from transformers.models.bart.modeling_bart import BartDecoder, shift_tokens_right


def resize_like_upstream(model: BartForConditionalGeneration, new_num_tokens: int) -> None:
    # Add <I>, </I> rows with normal init like transformers 4.13 (no mean resizing).
    from transformers import PreTrainedModel
    try:
        PreTrainedModel.resize_token_embeddings(model, new_num_tokens, mean_resizing=False)
    except TypeError:  # transformers < 4.46 has no mean_resizing (and no mean init)
        PreTrainedModel.resize_token_embeddings(model, new_num_tokens)
    model._resize_final_logits_bias(new_num_tokens)


@dataclass
class DualDecoderLMOutput(Seq2SeqLMOutput):
    extra_loss: Optional[torch.FloatTensor] = None


class BartForConditionalGenerationDualDecoder(BartForConditionalGeneration):
    _tied_weights_keys = [
        "encoder.embed_tokens.weight",
        "decoder.embed_tokens.weight",
        "lm_head.weight",
        "extra_decoder.embed_tokens.weight",
    ]

    def __init__(self, config: BartConfig):
        super().__init__(config)
        self.extra_decoder = BartDecoder(config, self.model.shared)
        self.extra_lm_head = nn.Linear(config.d_model, self.model.shared.num_embeddings, bias=False)
        self.register_buffer("extra_final_logits_bias",
                             torch.zeros((1, self.model.shared.num_embeddings)))
        self.post_init()
        self._share_extra_embeddings()

    # utils
    def _share_extra_embeddings(self):
        self.extra_decoder.embed_tokens.weight = self.model.shared.weight

    def tie_weights(self):
        super().tie_weights()
        if hasattr(self, "extra_decoder"):
            self._share_extra_embeddings()

    def resize_token_embeddings(self, *args, **kwargs):  # pragma: no cover - guard
        raise RuntimeError("Resize the base BartForConditionalGeneration before building "
                           "the dual-decoder model (see from_base).")

    @classmethod
    def from_base(cls, base: BartForConditionalGeneration, init: str = "random",
                  seed: Optional[int] = None) -> "BartForConditionalGenerationDualDecoder":
        # Build SICK++ from a resized BART; extra decoder random (as upstream) or copied.
        if seed is not None:
            torch.manual_seed(seed)
        model = cls(base.config)
        missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
        bad = [k for k in missing if not k.startswith("extra_")]
        if bad or unexpected:
            raise RuntimeError(f"unexpected weight mismatch: missing={bad} unexpected={unexpected}")
        if init == "copy":
            dec_state = {k: v for k, v in model.model.decoder.state_dict().items()}
            model.extra_decoder.load_state_dict(dec_state)
            model.extra_lm_head.weight.data.copy_(model.lm_head.weight.data)
            model.extra_final_logits_bias.copy_(model.final_logits_bias)
        elif init != "random":
            raise ValueError("init must be 'random' or 'copy'")
        model._share_extra_embeddings()
        model.generation_config = base.generation_config
        return model

    def export_summarizer(self) -> BartForConditionalGeneration:
        # Drop the commonsense decoder and return a plain BART.
        base = BartForConditionalGeneration(self.config)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("extra_")}
        missing, unexpected = base.load_state_dict(state, strict=False)
        missing = [k for k in missing if k not in ("lm_head.weight",)]
        if missing or unexpected:
            raise RuntimeError(f"export mismatch: missing={missing} unexpected={unexpected}")
        base.tie_weights()
        base.generation_config = self.generation_config
        return base

    # forward
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        labels=None,
        extra_labels=None,
        encoder_outputs=None,
        past_key_values=None,
        inputs_embeds=None,
        decoder_inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs,
    ):
        if extra_labels is None:
            # validation / generation: identical to the plain summarizer
            return super().forward(
                input_ids=input_ids, attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids, decoder_attention_mask=decoder_attention_mask,
                labels=labels, encoder_outputs=encoder_outputs, past_key_values=past_key_values,
                inputs_embeds=inputs_embeds, decoder_inputs_embeds=decoder_inputs_embeds,
                use_cache=use_cache, output_attentions=output_attentions,
                output_hidden_states=output_hidden_states, return_dict=True, **kwargs,
            )

        if labels is None:
            raise ValueError("SICK++ training needs both labels and extra_labels")
        pad, start = self.config.pad_token_id, self.config.decoder_start_token_id
        if decoder_input_ids is None:
            decoder_input_ids = shift_tokens_right(labels, pad, start)
        extra_decoder_input_ids = shift_tokens_right(extra_labels, pad, start)

        if encoder_outputs is None:
            encoder_outputs = self.model.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                                 inputs_embeds=inputs_embeds, return_dict=True)
        elif not isinstance(encoder_outputs, BaseModelOutput):
            encoder_outputs = BaseModelOutput(last_hidden_state=encoder_outputs[0])
        enc = encoder_outputs.last_hidden_state

        dec = self.model.decoder(input_ids=decoder_input_ids, attention_mask=decoder_attention_mask,
                                 encoder_hidden_states=enc, encoder_attention_mask=attention_mask,
                                 use_cache=False, return_dict=True)
        extra = self.extra_decoder(input_ids=extra_decoder_input_ids,
                                   encoder_hidden_states=enc, encoder_attention_mask=attention_mask,
                                   use_cache=False, return_dict=True)

        lm_logits = self.lm_head(dec.last_hidden_state) + self.final_logits_bias.to(dec.last_hidden_state.device)
        extra_logits = (self.extra_lm_head(extra.last_hidden_state)
                        + self.extra_final_logits_bias.to(extra.last_hidden_state.device))

        loss_fct = CrossEntropyLoss()
        vocab = self.config.vocab_size
        loss = loss_fct(lm_logits.view(-1, vocab), labels.view(-1))
        extra_loss = loss_fct(extra_logits.view(-1, vocab), extra_labels.view(-1))
        return DualDecoderLMOutput(loss=loss, logits=lm_logits, extra_loss=extra_loss,
                                   encoder_last_hidden_state=enc)


def upstream_load_checkpoint(orig_model, new_model):
    # Verbatim copy of upstream utils/util.py::load_checkpoint.
    orig_model_dict = orig_model.state_dict()
    new_model_dict = new_model.state_dict()
    decoder_weights = {k: v for k, v in orig_model_dict.items() if k[0:13] == "model.decoder"}
    name_list = []
    for k, v in decoder_weights.items():
        name_list.append((k, k[0:6] + "extra_" + k[6:]))
    extra_decoder_weights = {}
    for old_name, new_name in name_list:
        extra_decoder_weights[new_name] = decoder_weights.pop(old_name)
    new_model_dict.update(extra_decoder_weights)
    new_model.load_state_dict(new_model_dict)
    return new_model, len(name_list)
