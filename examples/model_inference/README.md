# CPU model inference (VGG16, ResNet-50, MobileNetV1)

This suite checks and times complete FP32 classification forward passes using
Caffe 1.0 / PyCaffe (CPU mode, TEST phase), not an operator-only microbenchmark
and not the original "caffe time" forward/backward command.

- Input: 1 x 3 x 224 x 224; seed 20261009; deterministic nonzero untrained
  parameters, identity BatchNorm statistics and a stable residual-network gain.
- Each functional invocation checks the 1000-class output for finite values,
  normalization, repeatability, and sensitivity to a distinct input. It writes
  graph/input/parameter hashes and all 1000 probabilities. Neither random
  initial parameters nor this input constitute an ImageNet accuracy evaluation.
- Benchmark mode repeats a fixed forward-only loop after 10 warmup iterations.
  Defaults: VGG16 20, ResNet-50 50, MobileNetV1 200. It excludes graph construction,
  initialization, correctness checks, and warmup. The optional Linux perf
  hook samples only the measured window and preserves the raw perf files.

After building PyCaffe and setting the normal PYTHONPATH:

    python3 examples/model_inference/caffe_model_inference.py --model vgg16 \
        --mode functional --output vgg16.functional.json
    python3 examples/model_inference/caffe_model_inference.py --model resnet50 \
        --mode benchmark --output resnet50.benchmark.json
    python3 examples/model_inference/caffe_model_inference.py --model mobilenetv1 \
        --mode benchmark --output mobilenetv1.benchmark.json

The source graphs are unchanged author/community model-zoo files; the runner
only sets their declared input batch to 1. See [model provenance](models/README.md).
The MobileNet graph's native (1,1000,1,1) output is recorded and viewed as
(1,1000) for comparison. Weights are constructed in memory, not downloaded.
