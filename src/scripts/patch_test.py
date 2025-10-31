from src.ref.tester import MyTester
from src.scripts import input_size


def main():
    tester = MyTester(
        onnx_file_path="../../resource/onnx/unet_n_3_512_512.onnx",
        tif_path="D:/data/train/pond/original/images/2.tif",
        input_size=input_size,
        wait_key=1,
        overlap=64,
        conf_thresh=0.4,
        division=1,
        # divisions:
        #   1.tif = 16
        #   2.tif = 1
        #   3.tif = 4
    )
    tester.test()


if __name__ == "__main__":
    main()
