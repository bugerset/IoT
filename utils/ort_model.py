# ONNX 파일을 "torch 모델처럼" 호출할 수 있게 감싸는 클래스.
# 이렇게 하면 PyTorch 모델용으로 만든 평가 함수(utils/eval.py)를 ONNX / INT8 모델에도 그대로 쓴다.
import onnxruntime as ort
import torch


class OrtModel:
    # providers: 어떤 장치에서 돌릴지. 정확도 비교용이라 기본은 CPU.
    def __init__(self, path, providers = None):
        if providers is None:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(path, providers = providers)
        self.input_name = self.session.get_inputs()[0].name

    # torch 모델의 model.eval() 과 호출 모양을 맞추기 위한 빈 메서드
    def eval(self):
        return self

    # model(x) 처럼 부르면 ONNX Runtime 으로 추론하고 결과를 torch 텐서로 돌려준다
    def __call__(self, x):
        outputs = self.session.run(None, {self.input_name: x.cpu().numpy()})

        return torch.from_numpy(outputs[0])
