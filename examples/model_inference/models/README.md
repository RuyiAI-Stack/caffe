# Model definition provenance

Original prototxt files, LF normalized only. This repository does not claim
authorship of these networks; no pretrained weights are included.

- **VGG16 (configuration D)** — Karen Simonyan and Andrew Zisserman,
  [author project](https://www.robots.ox.ac.uk/~vgg/research/very_deep/),
  [exact Caffe Model Zoo revision](https://gist.githubusercontent.com/ksimonyan/211839e770f7b538e2d8/raw/0067c9b32f60362c74f4c445a080beed06b07eb3/VGG_ILSVRC_16_layers_deploy.prototxt)
  (CC BY 4.0, as linked on the author project; cite *Very Deep Convolutional
  Networks for Large-Scale Image Recognition*).
  SHA-256: 9fdb04e3f5b9224af473e82441b05b76368dfa6dc841e80655303823e9770962.
- **ResNet-50** — Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun,
  [original authors' Caffe definition](https://github.com/KaimingHe/deep-residual-networks/blob/a7026cb6d478e131b765b898c312e25f9f6dc031/prototxt/ResNet-50-deploy.prototxt)
  (MIT, see LICENSE-resnet50.txt; cite *Deep Residual Learning for Image
  Recognition*).
  SHA-256: 2f8fb64f68c6bcda94eb2640f80aed94efb91664122e72a6b7587012cc57dedc.
- **MobileNetV1 (width 1.0)** — [shicai/MobileNet-Caffe](https://github.com/shicai/MobileNet-Caffe/blob/a0b0c46152e658559956158d7c2bf42bb029c09e/mobilenet_deploy.prototxt),
  a third-party BSD-3-Clause Caffe port of Google MobileNetV1, not a model
  originally shipped by BVLC and not an official Google Caffe implementation.
  See LICENSE-mobilenetv1.txt and cite Howard et al., *MobileNets: Efficient
  Convolutional Neural Networks for Mobile Vision Applications*.
  SHA-256: 8e6a26b8f2c7cf7a066d571660cfd8a1544a5a25399df33ad499f3d733f16729.
