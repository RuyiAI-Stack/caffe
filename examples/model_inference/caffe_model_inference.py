#!/usr/bin/env python3
"""Forward-only Caffe Model Zoo inference, with deterministic task-book fixtures."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
from vision_inference_common import (
    ITERATIONS, INPUT_SHAPE, TensorDigester, add_arguments, check_openblas,
    deterministic_input, file_hash, fill_tensor, input_hash, run_inference, save_json,
)

MODEL_SHA256 = {
    "vgg16": "9fdb04e3f5b9224af473e82441b05b76368dfa6dc841e80655303823e9770962",
    "resnet50": "2f8fb64f68c6bcda94eb2640f80aed94efb91664122e72a6b7587012cc57dedc",
    "mobilenetv1": "8e6a26b8f2c7cf7a066d571660cfd8a1544a5a25399df33ad499f3d733f16729",
}


def prepare_net(caffe, model_file, seed):
    from caffe.proto import caffe_pb2
    from google.protobuf import text_format

    definition = caffe_pb2.NetParameter()
    text_format.Merge(model_file.read_text(encoding="utf-8"), definition)
    # All three author-provided deploy graphs have the legacy input_dim field.
    # Normalize only batch size, retaining every layer and shape otherwise.
    if list(definition.input) != ["data"] or list(definition.input_dim[1:]) != list(INPUT_SHAPE[1:]):
        raise ValueError(f"unexpected input declaration in {model_file}")
    definition.input_dim[0] = INPUT_SHAPE[0]
    caffe.set_mode_cpu()
    caffe.set_random_seed(seed)
    with tempfile.TemporaryDirectory(prefix="caffe-model-inference-") as work:
        path = Path(work) / "deploy.prototxt"
        path.write_text(text_format.MessageToString(definition), encoding="utf-8")
        net = caffe.Net(str(path), caffe.TEST)
    if tuple(net.blobs["data"].data.shape) != INPUT_SHAPE or "prob" not in net.outputs:
        raise ValueError("expected a CPU 224x224 ImageNet classification graph")
    return net


def initialize_parameters(net, seed, model):
    kinds = dict(zip(net._layer_names, (layer.type for layer in net.layers)))
    digest = TensorDigester()
    count = 0
    for layer_name, blobs in sorted(net.params.items()):
        kind = kinds[layer_name]
        for index, blob in enumerate(blobs):
            key = f"{layer_name}/{index}"
            if kind == "BatchNorm":
                # Mean, variance, number of accumulated batches. Identity BN.
                role = "zero" if index == 0 else "one"
            elif kind == "Scale":
                role = "one" if index == 0 else "zero"
            elif kind in ("Convolution", "InnerProduct"):
                role = "weight" if index == 0 else "bias"
            else:
                raise ValueError(f"unsupported parameterized layer: {layer_name}: {kind}")
            fill_tensor(blob.data, key, role, seed, weight_gain=0.7 if model == "resnet50" else 1.0)
            digest.update(key, blob.data)
            count += blob.data.size
    if count <= 0:
        raise ValueError("Caffe model has no parameters")
    return digest.hexdigest(), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--model-file", type=Path)
    args = parser.parse_args()
    path = args.model_file or Path(__file__).resolve().parent / "models" / f"{args.model}.prototxt"
    model_sha = file_hash(path)
    if model_sha != MODEL_SHA256[args.model]:
        raise ValueError(f"model definition checksum mismatch: {path}")

    import caffe
    net = prepare_net(caffe, path, args.seed)
    native_shape = tuple(net.blobs["prob"].data.shape)
    if native_shape not in ((1, 1000), (1, 1000, 1, 1)):
        raise ValueError(f"unexpected native classifier output shape: {native_shape}")
    blas = check_openblas()
    weights_sha, count = initialize_parameters(net, args.seed, args.model)
    data = deterministic_input(args.seed)
    last_data = None

    def forward(value, collect=True):
        nonlocal last_data
        if value is not last_data:
            net.blobs["data"].data[...] = value
            last_data = value
        net.forward()
        return np.asarray(net.blobs["prob"].data).reshape(1, 1000) if collect else None

    result = run_inference(forward, data, args.mode,
                           args.iterations if args.iterations is not None else ITERATIONS[args.model],
                           args.warmup, args.perf_window, args.perf_scope, args.perf_cpus)
    save_json(args.output, {
        "schema_version": 1, "framework": "caffe", "model": args.model, "source": str(path),
        "model_sha256": model_sha, "parameter_sha256": weights_sha,
        "native_output_shape": list(native_shape),
        "parameter_count": count, "input_sha256": input_hash(data),
        "input_shape": list(INPUT_SHAPE), "dtype": "float32", "seed": args.seed,
        "fixture": "deterministic untrained parameters; inference correctness, not accuracy",
        "openblas": blas, **result,
    })
    print(f"PASSED: {args.model} {args.mode}, evidence={args.output}", flush=True)


if __name__ == "__main__":
    main()
