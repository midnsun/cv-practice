"""Загрузка конфигураций и обученных сетей, используемых OpenCV DNN."""
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

MODELS = Path(__file__).resolve().parents[1] / "models"
TF_MODELS = {
    "ssd300": "ssd_mobilenet_v1_coco_2017_11_17",
    "faster-rcnn": "faster_rcnn_inception_v2_coco_2018_01_28",
}


def fetch(url, destination, member=None):
    if destination.is_file():
        return
    with TemporaryDirectory(dir=MODELS) as tmp:
        archive = Path(tmp) / "download"
        print(f"Downloading {destination.name}", flush=True)
        with urlopen(url, timeout=90) as response, archive.open("wb") as file:
            shutil.copyfileobj(response, file)
        if member:
            extracted = Path(tmp) / "graph.pb"
            with tarfile.open(archive) as tar, tar.extractfile(member) as src:
                with extracted.open("wb") as file:
                    shutil.copyfileobj(src, file)
            archive = extracted
        archive.replace(destination)


def model_files(name):
    MODELS.mkdir(exist_ok=True)
    if name == "yolov3":
        weights, config = MODELS / "yolov3.weights", MODELS / "yolov3.cfg"
        fetch("https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg", config)
        fetch("https://data.pjreddie.com/files/yolov3.weights", weights)
    else:
        stem = TF_MODELS[name]
        weights, config = MODELS / f"{stem}.pb", MODELS / f"{stem}.pbtxt"
        fetch(f"https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/dnn/{stem}.pbtxt", config)
        fetch(f"https://storage.googleapis.com/download.tensorflow.org/models/object_detection/{stem}.tar.gz",
              weights, f"{stem}/frozen_inference_graph.pb")
    return weights, config
