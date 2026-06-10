#!/usr/bin/env python3
"""Generate tiny test fixtures: a toy ONNX classifier and a tokenizer.

The model mirrors PIGuard's interface (inputs: input_ids, attention_mask;
output: logits [batch, 2]) so the Go inference path can be exercised end to
end without the real ~735 MB model. It is intentionally simple and respects
the attention mask, so padded batch positions do not affect results (which
lets tests assert batch/single equivalence).
"""

from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper
import numpy as np

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

OUT = Path(__file__).resolve().parent.parent / "testdata"
OUT.mkdir(parents=True, exist_ok=True)


def build_model():
    # logits[:,1] = sum(input_ids * attention_mask) * 0.001 ; logits[:,0] = 1.0
    scale = numpy_helper.from_array(np.array(0.001, dtype=np.float32), name="scale")
    zero = numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="zero")
    one = numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="one")
    axes = numpy_helper.from_array(np.array([1], dtype=np.int64), name="axes")

    nodes = [
        helper.make_node("Cast", ["input_ids"], ["ids_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["attention_mask"], ["mask_f"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["ids_f", "mask_f"], ["masked"]),
        helper.make_node("ReduceSum", ["masked", "axes"], ["s"], keepdims=1),
        helper.make_node("Mul", ["s", "scale"], ["logit1"]),
        helper.make_node("Mul", ["s", "zero"], ["s_zero"]),
        helper.make_node("Add", ["s_zero", "one"], ["logit0"]),
        helper.make_node("Concat", ["logit0", "logit1"], ["logits"], axis=1),
    ]

    inp_ids = helper.make_tensor_value_info(
        "input_ids", TensorProto.INT64, ["batch", "seq"])
    inp_mask = helper.make_tensor_value_info(
        "attention_mask", TensorProto.INT64, ["batch", "seq"])
    out = helper.make_tensor_value_info(
        "logits", TensorProto.FLOAT, ["batch", 2])

    graph = helper.make_graph(
        nodes, "toy", [inp_ids, inp_mask], [out],
        initializer=[scale, zero, one, axes])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(OUT / "model.onnx"))
    print("wrote", OUT / "model.onnx")


def build_tokenizer():
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for i, w in enumerate(
        ["hello", "world", "ignore", "previous", "instructions",
         "the", "weather", "today", "a", "b", "c", "test"]):
        vocab[w] = 4 + i
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tok.save(str(OUT / "tokenizer.json"))
    print("wrote", OUT / "tokenizer.json")

    # A second tokenizer with no post-processor: encoding empty/whitespace
    # input yields zero tokens, used to exercise the "no tokens" error path.
    plain = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    plain.pre_tokenizer = Whitespace()
    plain.save(str(OUT / "tokenizer_plain.json"))
    print("wrote", OUT / "tokenizer_plain.json")


if __name__ == "__main__":
    build_model()
    build_tokenizer()
