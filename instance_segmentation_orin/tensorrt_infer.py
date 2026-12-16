import cv2
import tensorrt as trt
import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit
from onnx_infer import postprocess, draw  # 후처리(NMS, 마스크)는 ONNX 추론과 같은 numpy 코드 사용


class TRTSegmenter:
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.in_name = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
        self.out_names = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]  # output, proto

        # 입력은 (H, W, 3) uint8 BGR, 크기가 바뀌므로 프로파일 max 기준으로 한 번만 할당
        # Orin은 CPU/GPU 메모리가 같음 -> DEVICEMAP으로 복사 없이 GPU가 바로 읽음
        _, _, self.max_shape = self.engine.get_tensor_profile_shape(self.in_name, 0)
        max_bytes = int(np.prod(self.max_shape))
        self.host_in = cuda.pagelocked_empty(max_bytes, np.uint8, mem_flags=cuda.host_alloc_flags.DEVICEMAP)
        self.context.set_tensor_address(self.in_name, int(self.host_in.base.get_device_pointer()))

        # 출력은 크기가 고정: output (1, 4+nc+32, 2100), proto (1, 32, 80, 80) -> 미리 할당
        self.host_out = {}
        for n in self.out_names:
            shape = tuple(self.engine.get_tensor_shape(n))
            dtype = trt.nptype(self.engine.get_tensor_dtype(n))
            self.host_out[n] = cuda.pagelocked_empty(shape, dtype, mem_flags=cuda.host_alloc_flags.DEVICEMAP)
            self.context.set_tensor_address(n, int(self.host_out[n].base.get_device_pointer()))
        print("input:", self.in_name, "max", tuple(self.max_shape),
              " outputs:", [(n, self.host_out[n].shape) for n in self.out_names])

        self.stream = cuda.Stream()

    def __call__(self, img):
        h, w = img.shape[0], img.shape[1]
        if h > self.max_shape[0] or w > self.max_shape[1]:
            raise ValueError(f"입력 {h}x{w}가 엔진 max {self.max_shape[0]}x{self.max_shape[1]}보다 큼")

        self.context.set_input_shape(self.in_name, img.shape)
        host_in = self.host_in[: img.size].reshape(img.shape)
        np.copyto(host_in, img)
        self.context.execute_async_v3(self.stream.handle)
        self.stream.synchronize()

        return [self.host_out[n].copy() for n in self.out_names]  # output, proto


if __name__ == "__main__":
    engine_path = r"./onnx/instance_segmentation_fp16.engine"
    image_path = r"./0061.jpg"
    nc = 2

    segmenter = TRTSegmenter(engine_path)

    img = cv2.imread(image_path)  # (H, W, 3) uint8 BGR -> 전처리는 엔진 안에서
    if img is None:
        raise FileNotFoundError(image_path)
    orig_h, orig_w = img.shape[:2]

    output, proto = segmenter(img)  # (1, 4+nc+32, 2100), (1, 32, 80, 80)

    boxes, conf, cls, masks = postprocess(output, proto, orig_h, orig_w, nc=nc)

    print(f"검출 {len(boxes)}개")
    for box, c, k, m in zip(boxes.tolist(), conf.tolist(), cls.tolist(), masks):
        print(
            f"  cls{k} conf {c:.3f} box {[round(v, 1) for v in box]} mask {int(m.sum())}px"
        )

    draw(img, boxes, conf, cls, masks, save_path="result_seg_trt.jpg")
    del segmenter
