import tensorrt as trt

logger=trt.Logger(trt.Logger.WARNING)
builder=trt.Builder(logger)
network=builder.create_network()

parser=trt.OnnxParser(network, logger)
with open("./onnx/instance_segmentation.onnx", "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX 파싱 실패")

config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)

profile = builder.create_optimization_profile()
profile.set_shape("image", (32, 32, 3), (480, 848, 3), (720, 1280, 3))   # min, opt, max
config.add_optimization_profile(profile)

engine = builder.build_serialized_network(network, config)
if engine is None:
    raise SystemExit("엔진 생성 실패")

with open("./onnx/instance_segmentation_fp16.engine", "wb") as f:
    f.write(engine)