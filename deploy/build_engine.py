# TensorRT 엔진 빌드 실행 파일.  python -m deploy.build_engine --onnx model.onnx [옵션]
#
# TensorRT 엔진이란: ONNX 모델을 Jetson GPU 에 맞게 최적화해서 만든 "실행 파일 같은 것".
# 엔진은 만든 기기 + TensorRT 버전에 묶여 있어서, 반드시 "대회에 쓸 그 Jetson 에서" 빌드해야 한다.
#
# 이 스크립트는 TensorRT 에 들어 있는 trtexec 명령을 대신 조립해서 실행해 주는 얇은 래퍼다.
# trtexec 는 빌드가 끝나면 지연시간(latency)과 처리량(throughput)도 같이 출력해 준다.
#
# 주의: 이 저장소를 개발한 컴퓨터에는 trtexec 가 없어서 --dry-run (명령만 출력) 으로만 확인했다.
#       Jetson 에서 처음 돌릴 때는 출력되는 명령을 먼저 눈으로 확인하자.
#
# 예
#   python -m deploy.build_engine --onnx model.onnx --precision fp16
#   python -m deploy.build_engine --onnx model_int8.onnx --precision int8 --engine model_int8.engine
#   python -m deploy.build_engine --onnx model.onnx --dry-run          # 명령만 출력
import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser()

    ### < 입출력 > ###
    parser.add_argument("--onnx", type = str, required = True)
    parser.add_argument("--engine", type = str, default = "model.engine")
    parser.add_argument("--precision", type = str, default = "fp16", choices = ["fp32", "fp16", "int8"],
        help = "int8 은 quantize.py 가 만든 QDQ ONNX 를 넣어야 한다")
    parser.add_argument("--input-name", type = str, default = "images", help = "ONNX 입력 이름 (export_onnx.py 는 images)")

    ### < 입력 크기 > ###
    parser.add_argument("--static", action = "store_true", default = False, help = "배치를 --batch-size 로 고정")
    parser.add_argument("--batch-size", type = int, default = 64, help = "동적: 가장 자주 쓸 배치, 고정: 배치 크기")
    parser.add_argument("--max-batch", type = int, default = 256, help = "동적일 때 허용할 최대 배치")
    parser.add_argument("--workspace-mb", type = int, default = 2048, help = "빌드할 때 쓸 수 있는 임시 GPU 메모리 (MiB, TensorRT 8.4+)")

    ### < 명령만 확인 > ###
    parser.add_argument("--dry-run", action = "store_true", default = False)

    args = parser.parse_args()

    # workspace: 엔진을 만드는 동안 TensorRT 가 여러 커널 후보를 시험해 볼 때 쓰는 임시 GPU 메모리 (단위 MiB).
    #            모자라면 느린 커널이 선택될 수 있다.
    # --memPoolSize 는 TensorRT 8.4 이상의 trtexec 에만 있다. 더 오래된 JetPack 은 --workspace=<MiB> 를 써야 한다.
    cmd = ["trtexec", f"--onnx={args.onnx}", f"--saveEngine={args.engine}",
        f"--memPoolSize=workspace:{args.workspace_mb}"]

    ### < 정밀도 > ###
    if args.precision == "fp16":
        cmd.append("--fp16")
    elif args.precision == "int8":
        # int8 커널이 없는 레이어는 fp16 으로 대신 돌 수 있게 --fp16 도 같이 준다
        cmd += ["--int8", "--fp16"]

    ### < 입력 크기 > ###
    name = args.input_name

    if args.static:
        cmd.append(f"--shapes={name}:{args.batch_size}x3x32x32")
    else:
        # 동적 배치: 최소 1 ~ 자주 쓰는 값 ~ 최대 범위를 알려줘야 엔진을 만들 수 있다
        cmd += [f"--minShapes={name}:1x3x32x32",
            f"--optShapes={name}:{args.batch_size}x3x32x32",
            f"--maxShapes={name}:{args.max_batch}x3x32x32"]

    print(" ".join(cmd))

    if not args.dry_run:
        subprocess.run(cmd, check = True)


if __name__ == "__main__":
    main()
