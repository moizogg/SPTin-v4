# Running SPTinVisualizer V4 on your own PC

Everything installs into **one folder** (`SPTIN_HOME`). Nothing is installed system-wide except the
basics below, and deleting that folder removes it all.

## What you need

| | Engine only | Engine + SPT (full quality) |
|---|---|---|
| OS | Linux, or Windows 10/11 with **WSL2** (Ubuntu) | same |
| GPU | not needed | **NVIDIA**, 8 GB+ VRAM comfortable (GTX 10xx to RTX 40xx; RTX 50xx not supported by this PyTorch) |
| RAM | ~0.4 GB per million points (22 M -> 8 GB, 56 M -> ~20 GB) | same |
| Disk (software) | ~1.5 GB | + ~6-10 GB (~3-4 GB less with `SPTIN_SLIM=1`) |
| Disk (per file) | output LAZ (15-30 % of the LAS) + height cache (4 bytes/point) | + SPT results (16 bytes/point, deletable after the run) |
| Internet | for the one-time install | same |

## 1. Windows only: WSL2 + GPU driver

1. In PowerShell (as administrator): `wsl --install -d Ubuntu`, reboot, create the Ubuntu user.
2. Install the normal **Windows** NVIDIA driver (recent Game Ready / Studio driver). Do **not** install a
   driver inside Ubuntu: WSL2 uses the Windows one. Check in Ubuntu: `nvidia-smi` must show the GPU.
3. Everything below runs in the Ubuntu terminal.

Windows drives appear in Ubuntu as `/mnt/c/...`, `/mnt/d/...`. Reading big files from there is slow:
copy them into the Ubuntu home (e.g. `~/data`) first.

## 2. Install (once)

```bash
sudo apt update && sudo apt install -y git curl bzip2
git clone https://github.com/moizogg/SPTin-v4.git ~/SPTin-v4
cd ~/SPTin-v4
echo 'export SPTIN_HOME=$HOME/sptin' >> ~/.bashrc && source ~/.bashrc

bash tools/setup_local.sh                      # engine (CPU), a few minutes
bash tools/setup_local.sh --spt                # + SPT on the GPU, 20-40 min the first time
# or, to drop the CUDA compiler after the one-time build (saves a few GB):
# SPTIN_SLIM=1 bash tools/setup_local.sh --spt
```

The script prints what it installed and how big each environment is.

## 3. Classify a file

```bash
cd ~/SPTin-v4
bash tools/sptin.sh ~/data/myfile.las
```

1. ground + height above ground (PDAL SMRF; cached for reruns)
2. SPT / DALES model on the GPU (skipped automatically without GPU or SPT environment)
3. classification with a progress bar, time left and the current stage

At the end it reports sensor type, density, whether SPT voted, class shares, wires/towers/poles, time per
stage and the bit-exact check, and puts **`$SPTIN_HOME/results/myfile_v4.laz`** plus a preview picture there.

## Check the doubtful buildings

Drone clouds with colour also get `results/myfile_v4_check.html` (and `myfile_v4_check.npz`, keep it beside the LAZ). Open
the page in any browser, no internet needed. It shows each doubtful building from above and in 3D: answer with Y, N or the
space bar, stop whenever you like, then copy the code. Put it into the result:

```bash
$SPTIN_HOME/envs/engine/bin/python -m tools.check_buildings apply $SPTIN_HOME/results/myfile_v4.laz CODE
```

This writes `myfile_v4_checked.laz`; the first result stays as it is.

## Folder layout

```
$SPTIN_HOME/
  bin/micromamba        package manager
  envs/engine/          engine environment (Python 3.11 + PDAL)
  spt_env/              SPT environment (only with --spt)
  superpoint_transformer/  SPT code (only with --spt)
  cache/                ground, height and SPT results per file (safe to delete)
  out/<file>/           full run outputs, previews, run_summary.json, log
  results/              the classified LAZ files + previews
```

## Troubleshooting

- `nvidia-smi` not found / no GPU in WSL2: update the Windows NVIDIA driver, then `wsl --shutdown` and reopen.
- Run stopped with `Killed`: not enough RAM for that file (see the table above).
- SPT build failed: the script prints the compiler error; send it over.
- Anything else: the full log of the last run is `$SPTIN_HOME/out/<file>_run.log`.
