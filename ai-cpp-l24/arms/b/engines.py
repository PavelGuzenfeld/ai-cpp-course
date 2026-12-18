"""Arm B's P1 and P2: the same stock pipelines as arm A with the model swapped for a FP16 TensorRT engine."""

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Callable

import pipelines as stock

RESNET_DLA_CORE = 0


@dataclass(frozen=True)
class Seams:
    load_engine: Callable
    prepare_yolo: Callable
    prepare_resnet: Callable
    suppress: Callable
    inference_mode: Callable


def load_engine(path, dla_core=None):
    """trtexec builds FP32 inputs and outputs. An engine built for the DLA is deserialised with that core selected."""
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    if dla_core is not None:
        runtime.DLA_core = dla_core
    engine = runtime.deserialize_cuda_engine(Path(path).read_bytes())
    context = engine.create_execution_context()
    names = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
    input_name = next(name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT)
    output_names = [name for name in names if name != input_name]
    torch_dtypes = {trt.float32: torch.float32, trt.float16: torch.float16}

    def run(tensor):
        tensor = tensor.to(torch_dtypes[engine.get_tensor_dtype(input_name)]).contiguous()
        context.set_input_shape(input_name, tuple(tensor.shape))
        context.set_tensor_address(input_name, tensor.data_ptr())
        outputs = [
            torch.empty(tuple(context.get_tensor_shape(name)), dtype=torch_dtypes[engine.get_tensor_dtype(name)], device=stock.DEVICE)
            for name in output_names
        ]
        for name, output in zip(output_names, outputs):
            context.set_tensor_address(name, output.data_ptr())
        stream = torch.cuda.current_stream()
        context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return outputs[0]

    run.runtime = runtime
    return run


def prepare_yolo(frame, counter):
    return stock.rgb_tensor(frame, stock.YOLO_INPUT, counter)


@cache
def imagenet_statistics():
    import torch

    mean = torch.tensor(stock.IMAGENET_MEAN, device=stock.DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(stock.IMAGENET_STD, device=stock.DEVICE).view(1, 3, 1, 1)
    return mean, std


def prepare_resnet(frame, counter):
    mean, std = imagenet_statistics()
    return (stock.rgb_tensor(frame, stock.RESNET_INPUT, counter) - mean) / std


def suppress(predictions):
    from ultralytics.utils.nms import non_max_suppression

    return non_max_suppression(predictions.float(), stock.YOLO_CONFIDENCE, stock.YOLO_IOU)[0]


def inference_mode():
    import torch

    return torch.inference_mode()


TENSORRT = Seams(load_engine, prepare_yolo, prepare_resnet, suppress, inference_mode)


def build_p1(counter, seams):
    engine = seams.load_engine(os.environ["YOLO_ENGINE"])

    def run(frame):
        with seams.inference_mode():
            detections = seams.suppress(engine(seams.prepare_yolo(frame, counter)))
            counter.to_host(detections)

    return run


def build_p2(counter, seams):
    engine = seams.load_engine(os.environ["RESNET_ENGINE"], RESNET_DLA_CORE)

    def run(frame):
        with seams.inference_mode():
            scores = engine(seams.prepare_resnet(frame, counter)).softmax(1)
            counter.to_host(scores).argmax()

    return run


ENGINE_BUILDERS = {"P1": build_p1, "P2": build_p2}


def make_build_pipeline(seams):
    def build_pipeline(name, counter):
        if name in ENGINE_BUILDERS:
            return ENGINE_BUILDERS[name](counter, seams)
        return stock.build_p3(counter)

    return build_pipeline
