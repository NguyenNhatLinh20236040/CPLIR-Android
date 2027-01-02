"""CPLIR (chỉ phần suy luận) viết lại bằng TensorFlow thuần NHWC, nạp trọng số trực tiếp từ state_dict PyTorch.

Vì sao cần file này: litert-torch không có bản cho Windows, còn onnx2tf dùng tới ~30 GB bộ nhớ khi chuyển
CPLIR. Viết thẳng NHWC giúp chuyển đổi nhẹ và đồ thị TFLite không phải chuyển trục NCHW<->NHWC liên tục.
Cấu trúc và tên lớp bám sát cplir_standalone.py để dễ đối chiếu.
"""

import numpy as np
import tensorflow as tf


def split_channels(x, parts):
    """Chia đều theo kênh bằng cắt lát: GPU delegate của LiteRT không hỗ trợ SPLIT nhưng hỗ trợ STRIDED_SLICE."""
    size = x.shape[-1] // parts
    return [x[..., i * size:(i + 1) * size] for i in range(parts)]


class CPLIRTensorFlow(tf.Module):
    NUM_BLOCKS = (4, 6, 6, 8)
    NUM_REFINEMENT = 4
    HEADS = (1, 2, 4, 8)

    def __init__(self, state_dict, size=256):
        super().__init__()
        self.weights = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in state_dict.items()}
        self.size = size
        self.used = set()

    def _w(self, name):
        self.used.add(name)
        return self.weights[name]

    # --- lớp cơ bản ---------------------------------------------------------------------------------
    def conv(self, x, name):
        # Không lớp conv nào của CPLIR có bias; mọi conv 3x3 đều stride 1, padding 1 = SAME.
        kernel = self._w(f"{name}.weight").transpose(2, 3, 1, 0)  # OIHW -> HWIO
        return tf.nn.conv2d(x, kernel, strides=1, padding="SAME")

    def depthwise(self, x, name):
        kernel = self._w(f"{name}.weight").transpose(2, 3, 0, 1)  # (C,1,H,W) -> (H,W,C,1)
        return tf.nn.depthwise_conv2d(x, kernel, strides=[1, 1, 1, 1], padding="SAME")

    def layer_norm(self, x, name):
        centered = x - tf.reduce_mean(x, axis=-1, keepdims=True)
        variance = tf.reduce_mean(tf.square(centered), axis=-1, keepdims=True)
        normalized = centered / tf.sqrt(variance + 1e-5)
        return normalized * self._w(f"{name}.body.weight") + self._w(f"{name}.body.bias")

    @staticmethod
    def gelu(x):
        return tf.nn.gelu(x, approximate=False)

    # --- khối transformer ---------------------------------------------------------------------------
    def attention(self, x, name, heads):
        _, h, w, c = x.shape
        qkv = self.depthwise(self.conv(x, f"{name}.qkv"), f"{name}.qkv_dwconv")
        q, k, v = split_channels(qkv, 3)

        def normalize(t):  # F.normalize trên trục không gian, eps = 1e-12
            return t / tf.maximum(tf.sqrt(tf.reduce_sum(tf.square(t), axis=(1, 2), keepdims=True)), 1e-12)

        # GPU delegate chỉ nhận tensor batch = 1 nên không tách head thành batch. Tính ma trận giữa mọi cặp kênh rồi
        # che các cặp khác head trước softmax: kết quả giống hệt tính riêng từng head.
        q, k = (tf.reshape(normalize(t), (1, 1, h * w, c)) for t in (q, k))
        per_head = c // heads
        head_of = np.arange(c) // per_head
        mask = np.where(head_of[:, None] == head_of[None], 0.0, -1e9).astype(np.float32)[None, None]
        temperature = np.repeat(self._w(f"{name}.temperature").reshape(heads), per_head).reshape(1, 1, c, 1)
        attention = tf.matmul(q, k, transpose_a=True) * temperature
        if heads > 1:
            attention += mask
        attention = tf.nn.softmax(attention, axis=-1)  # (1, 1, c, c)
        out = tf.matmul(tf.reshape(v, (1, 1, h * w, c)), attention, transpose_b=True)
        return self.conv(tf.reshape(out, (1, h, w, c)), f"{name}.project_out")

    def feed_forward(self, x, name):
        x = self.depthwise(self.conv(x, f"{name}.project_in"), f"{name}.dwconv")
        gate, value = split_channels(x, 2)
        return self.conv(self.gelu(gate) * value, f"{name}.project_out")

    def block(self, x, name, heads):
        x = x + self.attention(self.layer_norm(x, f"{name}.norm1"), f"{name}.attn", heads)
        return x + self.feed_forward(self.layer_norm(x, f"{name}.norm2"), f"{name}.ffn")

    def blocks(self, x, name, count, heads):
        for i in range(count):
            x = self.block(x, f"{name}.{i}", heads)
        return x

    # --- đổi độ phân giải ---------------------------------------------------------------------------
    def downsample(self, x, name):
        # Conv 3x3 + PixelUnshuffle(2) = một conv 4x4 stride 2: kênh ra (i, ry, rx) dùng kernel 3x3
        # thứ i dịch đi (ry, rx). Nhờ vậy không cần SPACE_TO_DEPTH và GATHER.
        kernel = self._w(f"{name}.body.0.weight").transpose(2, 3, 1, 0)
        _, _, c_in, c_out = kernel.shape
        merged = np.zeros((4, 4, c_in, c_out * 4), np.float32)
        for ry in range(2):
            for rx in range(2):
                merged[ry:ry + 3, rx:rx + 3, :, ry * 2 + rx::4] = kernel
        return tf.nn.conv2d(x, merged, strides=2, padding="SAME")

    def upsample(self, x, name):
        # PixelShuffle: ngược lại với downsample. Hoán vị luôn trong kernel nên không tốn op nào.
        kernel = self._w(f"{name}.body.0.weight").transpose(2, 3, 1, 0)
        c = kernel.shape[-1] // 4
        kernel = kernel[..., [i * 4 + r for r in range(4) for i in range(c)]]
        return tf.nn.depth_to_space(tf.nn.conv2d(x, kernel, strides=1, padding="SAME"), 2)

    # --- prompt -------------------------------------------------------------------------------------
    def prompt(self, x, name):
        _, h, w, _ = x.shape
        embedding = tf.reduce_mean(x, axis=(1, 2))
        logits = tf.matmul(embedding, self._w(f"{name}.linear_layer.weight"), transpose_b=True)
        weights = tf.nn.softmax(logits + self._w(f"{name}.linear_layer.bias"), axis=-1)
        # num_expert = 1 nên top-k chính là argmax: giữ trọng số lớn nhất, các prompt khác về 0.
        weights = weights * tf.cast(tf.equal(weights, tf.reduce_max(weights, axis=-1, keepdims=True)), tf.float32)

        parameters = self._w(f"{name}.prompt_param")[0].transpose(0, 2, 3, 1)  # (L, C, H, W) -> (L, H, W, C)
        count, ph, pw, channels = parameters.shape
        # Tổng các prompt theo trọng số, viết thành conv chuyển vị từ ảnh 1x1 để không tạo tensor hàng trăm nghìn kênh.
        prompt = tf.nn.conv2d_transpose(tf.reshape(weights, (1, 1, 1, count)), parameters.transpose(1, 2, 3, 0),
                                        (1, ph, pw, channels), (ph, pw), "VALID")
        if (ph, pw) != (h, w):
            prompt = tf.compat.v1.image.resize_bilinear(prompt, (h, w), half_pixel_centers=True)
        return self.conv(prompt, f"{name}.conv3x3")

    def inject_prompt(self, x, level, heads):
        x = tf.concat([x, self.prompt(x, f"prompt{level}")], axis=-1)
        return self.conv(self.block(x, f"noise_level{level}", heads), f"reduce_noise_level{level}")

    # --- toàn mạng ----------------------------------------------------------------------------------
    def forward(self, image):
        n, heads = self.NUM_BLOCKS, self.HEADS
        enc1 = self.blocks(self.conv(image, "patch_embed.proj"), "encoder_level1", n[0], heads[0])
        enc2 = self.blocks(self.downsample(enc1, "down1_2"), "encoder_level2", n[1], heads[1])
        enc3 = self.blocks(self.downsample(enc2, "down2_3"), "encoder_level3", n[2], heads[2])
        latent = self.blocks(self.downsample(enc3, "down3_4"), "latent", n[3], heads[3])

        x = self.upsample(self.inject_prompt(latent, 3, heads[2]), "up4_3")
        x = self.conv(tf.concat([x, enc3], axis=-1), "reduce_chan_level3")
        x = self.blocks(x, "decoder_level3", n[2], heads[2])

        x = self.upsample(self.inject_prompt(x, 2, heads[2]), "up3_2")
        x = self.conv(tf.concat([x, enc2], axis=-1), "reduce_chan_level2")
        x = self.blocks(x, "decoder_level2", n[1], heads[1])

        x = self.upsample(self.inject_prompt(x, 1, heads[2]), "up2_1")
        x = self.blocks(tf.concat([x, enc1], axis=-1), "decoder_level1", n[0], heads[0])
        x = self.blocks(x, "refinement", self.NUM_REFINEMENT, heads[0])
        return tf.clip_by_value(self.conv(x, "output") + image, 0.0, 1.0)

    def concrete_function(self):
        spec = tf.TensorSpec((1, self.size, self.size, 3), tf.float32, name="input_image")
        return tf.function(self.forward).get_concrete_function(spec)


def convert(state_dict, tflite_path, size=256):
    module = CPLIRTensorFlow(state_dict, size)
    function = module.concrete_function()
    unused = set(module.weights) - module.used
    if unused:
        raise RuntimeError(f"Trọng số chưa được dùng: {sorted(unused)[:10]}")
    converter = tf.lite.TFLiteConverter.from_concrete_functions([function], module)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    with open(tflite_path, "wb") as f:
        f.write(converter.convert())
