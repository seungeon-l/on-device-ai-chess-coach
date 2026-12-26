"""Run python cnn_client.py for live capture or pass photo filenames for replay."""
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from chess_vision import BoardReader, CORNER_NPU_MODEL


CAMERA_PIPELINE = (
    "v4l2src device=/dev/video2 ! video/x-raw,width=640,height=480 ! "
    "videorate drop-only=true ! video/x-raw,framerate=1/1 ! "
    "videoconvert ! jpegenc ! "
    "appsink name=frames max-buffers=1 drop=true sync=false"
)


def send_observation(frame: bytes, port: int = 8765) -> dict:
    if not isinstance(frame, bytes) or len(frame) != 16:
        raise ValueError("CNN output must be exactly 16 bytes (128 bits).")
    request = Request(f"http://127.0.0.1:{port}/api/observation", data=frame,
                      headers={"Content-Type": "application/octet-stream"}, method="POST")
    try:
        with urlopen(request, timeout=25) as response:
            return json.load(response)
    except HTTPError as error:
        detail = json.load(error).get("error", error.reason)
        raise RuntimeError(f"Failed to send observation ({error.code}): {detail}") from error


def observe_photo(reader, photo):
    started = time.perf_counter()
    data = reader.read(str(photo))
    elapsed_ms = (time.perf_counter() - started) * 1000
    state = send_observation(data)
    print(f"{time.strftime('%H:%M:%S')}  {photo.name}  {data.hex()}  "
          f"inference={elapsed_ms:.0f} ms  status={state.get('status', 'ok')}", flush=True)


def observe_camera(reader):
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    pipeline = Gst.parse_launch(CAMERA_PIPELINE)
    sink = pipeline.get_by_name("frames")
    try:
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            message = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
            detail = message.parse_error()[0].message if message else "startup failed"
            raise RuntimeError(f"Could not open webcam /dev/video2: {detail}")

        with TemporaryDirectory(dir="/dev/shm") as directory:
            photo = Path(directory) / "camera.jpg"
            while True:
                sample = sink.emit("try-pull-sample", 5 * Gst.SECOND)
                if sample is None:
                    message = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
                    if message is not None:
                        error, _ = message.parse_error()
                        raise RuntimeError(f"Camera pipeline failed: {error.message}")
                    raise RuntimeError("Webcam /dev/video2 delivered no JPEG for 5 seconds.")
                buffer = sample.get_buffer()
                photo.write_bytes(buffer.extract_dup(0, buffer.get_size()))
                try:
                    observe_photo(reader, photo)
                except (ValueError, RuntimeError, URLError, TimeoutError, ConnectionError) as error:
                    print(f"Skipped observation: {error}", file=sys.stderr, flush=True)
    finally:
        pipeline.set_state(Gst.State.NULL)


def main():
    reader = BoardReader(corner_model=CORNER_NPU_MODEL)
    print("Inference device:", reader.device, flush=True)
    if len(sys.argv) > 1:
        for filename in sys.argv[1:]:
            observe_photo(reader, Path(filename))
    else:
        observe_camera(reader)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
