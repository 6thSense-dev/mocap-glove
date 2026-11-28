# Glove pose accuracy with iPhone TrueDepth

Record a series of held glove poses and compare the camera and magnetic transmitter-to-receiver distances. The Mac saves the video frames, depth and magnetic captures for review after each take.

## What you need

- An Apple silicon Mac with Python 3.10–3.13 and [Xcode](https://developer.apple.com/xcode/) with iOS device support.
- An iPhone with a front TrueDepth camera running iOS 17 or later. The volume-button shortcut requires iOS 17.2 or later. Use a USB data cable and hold or mount the phone with its screen facing the glove and the front camera clear.
- A 6thSense V6 hub on diagnostics firmware `0.2.6-diagnostics` or `0.2.7-diagnostics`, a compatible transmitter, and one to five supported magnetic receivers. Each selected receiver needs a motion calibration and a metric scale for comparisons in millimetres. Follow the [hub setup](../START-HERE.txt) before powering the hardware.

## Install Glove Depth on the iPhone

Glove Depth is included as an Xcode project. Install it from this repository on your own iPhone with Xcode and a free Apple Account. [Apple Personal Team signing](https://developer.apple.com/help/account/basics/about-your-developer-account)

1. On the Mac, open `control-panel/iphone-true-depth/GloveDepth.xcodeproj` from this checkout. Sign in with your Apple Account in Xcode **Settings → Accounts**.
2. Select the **GloveDepth** target, open **Signing & Capabilities**, enable **Automatically manage signing**, and choose your team. If Xcode says the bundle identifier is unavailable, use a unique one such as `com.yourname.mocapglove.depth`.
3. Connect and unlock your iPhone over USB and accept any trust prompts. Select the iPhone as the run destination and click **Run**. If Xcode asks for Developer Mode, on the iPhone open **Settings → Privacy & Security → Developer Mode**, turn it on, restart, and confirm. Then select the iPhone and run again. [Apple’s device setup guide](https://developer.apple.com/documentation/xcode/running-your-app-on-simulated-or-physical-devices) · [Developer Mode](https://developer.apple.com/documentation/xcode/enabling-developer-mode-on-a-device)
4. Open **Glove Depth** on the iPhone, tap **Start stream**, and allow camera access. Keep it open and connected. **Waiting for the Mac preview** is expected until you open the test page below.

Free Personal Team provisioning expires after seven days. If the installed app stops opening, reconnect the iPhone and run it from Xcode again. [Apple’s provisioning limits](https://developer.apple.com/help/account/basics/about-your-developer-account)

## Set up the offline tracker on the Mac

In a terminal at the repository root, create the Python environment. This is a one-time setup per checkout.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt opencv-python torch==2.14.1 torchvision==0.29.2 einops==0.8.2
```

Install the pinned TAPNet source and the official TAPNext++ checkpoint once on the Mac. The checkpoint download is about 2.53 GB. Analysis runs locally after download. [Source and checkpoint license](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapnextpp/README.md)

```sh
tracker_dir="$HOME/Library/Application Support/Mocap Glove/tapnext-replay"
mkdir -p "$tracker_dir"
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/tapnet.git "$tracker_dir/source"
git -C "$tracker_dir/source" checkout --detach ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b
curl --fail --location --retry 3 --continue-at - -o "$tracker_dir/tapnextpp_ckpt.pt.part" \
  https://storage.googleapis.com/dm-tapnet/tapnextpp/tapnextpp_ckpt.pt \
  && mv "$tracker_dir/tapnextpp_ckpt.pt.part" "$tracker_dir/tapnextpp_ckpt.pt"
```

## Start the Mac test page

Start the glove control panel in the first terminal.

```sh
source .venv/bin/activate
python control-panel/server.py
```

Leave that running on port `8775`. In a second terminal at the repository root, start the camera service.

```sh
source .venv/bin/activate
python control-panel/iphone_coil_check.py
```

Open [Pose Accuracy](http://127.0.0.1:8777/pose-accuracy). The camera status should report that colour and TrueDepth are live. The page also shows whether it sees the glove hub over USB. Stop active glove tracking or coil tests before recording poses so Pose Accuracy can use the hub.

For new receiver hardware, use [Full fingertip recalibration](http://127.0.0.1:8775/motion) to record motion and two measured, nonparallel coil-centre offsets per receiver. Save a validated profile before making a test recording. Use independent reference measurements for the scale if the goal is to evaluate agreement with the camera. Finish with **Stop coils & recording** so the pose test can take over.

## Set up and record

1. On Pose Accuracy, choose **New setup** if a setup already exists. Choose the glove hand and check only the connected receivers you want to measure. J1 through J5 are thumb, index, middle, ring and pinky. Give the setup a name if you want to distinguish it from another build.
2. Open the glove with the selected receiver faces and the wrist transmitter facing the front camera. Keep every part inside the dashed guide, with space around the edges. Click **Capture setup photo**.
3. Click the centre of each selected receiver package and the transmitter centre in the frozen image. Use the zoomed views when offered and confirm the actual hardware centres. The setup saves after the last mark. Create a new setup when you move the mounted parts or change the receivers or transmitter.
4. Return to the open pose shown in the setup photo. Click **Record on Mac**, or press and release a volume button on the iPhone once the Mac says **iPhone ready** and the phone shows the shortcut is active. You can also tap **Capture on Mac** in Glove Depth. Follow the pose prompts and hold still during the countdowns. You can change the sequence under **Choose poses**.
5. If the preview asks you to **Lower the glove**, move it slightly away from the phone until the cue clears. If it asks you to center a part, move that part toward the middle of the image. Begin with poses that keep the selected receiver faces and the transmitter visible. Increase the range of motion as you establish measurement coverage.

## Review the results

- Select a saved **Recording** to reopen an earlier take. Filter by pose or scrub the timeline in **Review a frame**. The view shows camera points, magnetic estimates when they can be projected, and a grid if selected.
- Change **Agreement tolerance** to your target in millimetres. A pair is within tolerance if the absolute difference between its two distances is within that threshold. The table shows the signed difference as **inductor minus iPhone**. **Coverage** shows the share of possible comparisons with both measurements. Pose scores use the held portions of the recording.
- Treat the iPhone measurement as a camera reference. The app uses per-frame camera calibration to reconstruct 3D points from synchronized colour and depth, then measures their separation. The camera sees visible surfaces, so placement of the marks, surface-to-coil offsets, occlusion, depth holes and camera-to-glove timing all affect agreement. A small difference or a narrow tolerance is insufficient to establish absolute accuracy. [Apple’s TrueDepth documentation](https://developer.apple.com/documentation/avfoundation/capturing-photos-with-depth)

The app stores setup photos and recordings on the Mac under `~/Library/Application Support/Mocap Glove/`. Available recordings stay in the history across new takes and server restarts.

If a recording is saved but analysis reports missing tracker files, finish the offline tracker setup and click **Analyze again**. If the opening hold fails, check that every marked part stayed inside the guide during the hold and that the glove started in the same pose as the setup photo.
