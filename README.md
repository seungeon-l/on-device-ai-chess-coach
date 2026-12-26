# On-Device AI Chess Coach

Real-time chess coaching for an ordinary board. A camera watches the game, and a web page shows win probabilities and the top three moves. Vision, move tracking and engine search all run on a Rubik Pi 3 (Qualcomm QCS6490), with no cloud.

## Demo

<!-- DEMO VIDEO: on GitHub, edit this README, delete this line and drag demo_video.mp4 here -->

*Playing on a real board while the coach page follows each move, 2× speed.*

![Coach page with win probabilities, their history and the top three suggested moves](docs/coach-page.png)

*The coach page with both panels switched on: win probabilities with their history, and the top three moves with an arrow for the selected one. The panels are off in the video.*

## Highlights

- **3.3 ms of CNN inference per frame** on the Hexagon NPU, 13× faster than INT8 on the CPU
- **198 of 200 synthetic frames read with all 64 squares correct**, on unseen backgrounds and rotated up to ±40° (classical brightness-based baseline: 19 / 200)
- **No wrong move accepted** in a 33-ply test game, even with 2 of 64 squares corrupted in every reading

## How it works

```mermaid
flowchart LR
    A[Camera<br>1 frame/s] --> B[CNN1<br>board corners]
    B --> C[Rectify and<br>crop 64 squares]
    C --> D[CNN2<br>empty / white / black]
    D -->|16 bytes| E[Match<br>legal move]
    E --> F[Stockfish 16<br>500 ms]
    F --> G[Web page]
    classDef npu fill:#6D5140,color:#fff,stroke:#6D5140
    class B,D npu
```

Dark boxes run on the NPU, the rest on the CPU.

- **Occupancy instead of piece recognition.** The vision only labels each square empty, white or black. Legal-move tracking from the starting position recovers which piece is where, so a 13-class problem becomes a 3-class one.
- **Error-tolerant move matching.** Each reading is compared with the position after every legal move. The closest is accepted only if it is at most 2 squares off with no tie. Otherwise the next frame tries again.

## Technical details

### The two CNNs

Both were designed for this task and trained from scratch in PyTorch on a laptop CPU, with AdamW and a one-cycle learning rate schedule.

| | CNN1: board corners | CNN2: square occupancy |
| --- | --- | --- |
| Input | 1 × 3 × 256 × 256, letterboxed frame | 64 × 3 × 64 × 64, all squares in one batch |
| Network | U-Net: 5 stride-2 stages (12, 24, 48, 96, 128 channels), 4 nearest-neighbour upsampling stages with skip connections | 4 blocks of 3×3 conv, BatchNorm, ReLU and max pooling (16, 32, 64, 64 channels), global average pooling, linear layer |
| Output | 2 × 128 × 128: corner heatmap and board mask | 64 × 3: empty / white / black |
| Loss | Binary cross-entropy on both maps | Class-weighted cross-entropy |
| Training data | Synthetic: 94 board photos × 5,076 texture backgrounds | 6,016 square crops from the same 94 photos |
| Labels | Exact corners, from the paste transform | Placement rules and legal-move replay |

**From heatmap to corners (CNN1).** Each heatmap peak is refined to sub-pixel precision with a weighted centroid over a 5×5 window. Among the 6 strongest peaks, the decoder picks the 4 that form a convex, near-square shape and best overlap the predicted mask. The board is then rectified and passed through CNN1 again, which removes the rotation and sharpens the corners.

**From corners to crops (CNN2).** The inner 8×8 grid is found by fitting its seven internal lines to the edge profile. Each crop is 1.5× the square's size, so tall pieces that lean into the next square stay visible.

### Quantization and NPU deployment

1. **Export:** PyTorch to ONNX with fixed input shapes, because the model is compiled ahead of time for the NPU.
2. **Quantize:** post-training static INT8 (w8a8), calibrated on training data only: 200 synthetic frames for CNN1 and 1,536 crops (24 boards) for CNN2.
   - Weights: symmetric, one scale per output channel
   - Activations: asymmetric, one scale and zero point per tensor
   - Biases: INT32
3. **Compile:** Qualcomm AI Hub produces a TFLite model for the QCS6490.
4. **Run:** LiteRT hands the whole graph to the Hexagon NPU through the QNN delegate (31 of 31 operators for CNN1, 13 of 13 for CNN2), so no layer falls back to the CPU.

The architectures use only standard operators (convolution, ReLU, max pooling, nearest-neighbour resize, concatenation), which helps keep the full graph on the NPU. INT8 makes the files about 3.5 to 3.8× smaller than FP32, with no accuracy loss on the CNN2 test set.

## Results

### Model latency

Median on the Rubik Pi 3, without pre-processing:

| Model | Params | MACs | INT8 size | FP32, CPU | INT8, CPU | INT8, NPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN1 (one pass) | 0.70 M | 0.38 G | 731 KB | 19 ms | 10 ms | **0.62 ms** |
| CNN2 (64 squares) | 0.06 M | 0.87 G | 70 KB | 43 ms | 22 ms | **2.1 ms** |
| Per frame (2 × CNN1 + CNN2) | | | | 81 ms | 42 ms | **3.3 ms** |

### Vision accuracy

| Test | Result |
| --- | --- |
| Full pipeline, 200 synthetic frames | **198 with all 64 squares correct** |
| Same frames, brightness-based board detector | 19 |
| CNN2, 8 held-out photos of one game | 512 of 512 squares, in both FP32 and INT8 |

The synthetic frames paste the held-out boards onto texture backgrounds, rotated up to ±40° and filling 40–90% of the frame. There are two typical errors. CNN2 can read an empty dark square as a black piece, mostly when the board is small in the frame, and CNN1 can miss the board on a busy or dark background. Move matching tolerates up to 2 wrong squares, and a frame with no board found is skipped.

### End to end

The Stockfish step takes 528 ms on the Pi (median of 100 positions), and new advice appears 1 to 2 seconds after a move.

## Getting started

No hardware is needed: the sample photos replay a Scholar's Mate, with the INT8 models running on the CPU.

```sh
# Install Stockfish first: "sudo apt install stockfish" or "brew install stockfish"
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 server.py      # terminal 1, then open http://127.0.0.1:8765
python3 example.py     # terminal 2, same venv
```

Tests: `pip install pytest && python3 -m pytest`

<details>
<summary>Running live on a Rubik Pi 3</summary>

Mount a USB camera looking straight down at the board, with White at the bottom of the frame. On Ubuntu 24.04:

```sh
sudo apt install -y python3-venv python3-gi gir1.2-gstreamer-1.0 \
    gstreamer1.0-plugins-base gstreamer1.0-plugins-good stockfish
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 server.py        # terminal 1
python3 cnn_client.py    # terminal 2: should print "Inference device: NPU"
```

To view the page from another device, run `ssh -L 8765:127.0.0.1:8765 USER@PI_ADDRESS` there and open http://127.0.0.1:8765. The camera device is set in `CAMERA_PIPELINE` in `cnn_client.py`.

</details>

## Code structure

| Path | Role |
| --- | --- |
| `chess_vision/` | Both CNNs, board rectification, NPU inference with CPU fallback |
| `cnn_client.py` | GStreamer camera capture; sends 16 bytes per frame to the server |
| `coach.py` | Move matching, Stockfish analysis, game state |
| `server.py`, `index.html` | Local web server and page |
| `tools/benchmark_cnn.py` | Latency benchmark |

Training code and data are not included.

## Limitations

- Games start from the standard position, and promotions are assumed to be to a queen.
- The CNNs were trained on a single chess set, so other sets would need retraining.

## Credits

Built as a course project for *Introduction to On-device AI* at KAIST, Autumn 2026.

- **Libraries and data:** [python-chess](https://github.com/niklasf/python-chess), [Stockfish](https://stockfishchess.org), [Describable Textures Dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/)
- **Papers:** CNN1 follows U-Net (Ronneberger et al., 2015), and CNN2 the occupancy approach of Wölflein and Arandjelović (2021)
