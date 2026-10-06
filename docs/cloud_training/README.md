# Training on a Linux CUDA GPU machine

This workflow trains Qwen2.5-7B-Instruct with QLoRA on a Linux CUDA virtual machine. Training and evaluation run in a terminal session independent of the laptop connection. Checkpoints, process logs, and results are saved to the VM's persistent disk. The package includes the frozen evaluation dataset, synthetic training/validation splits, and stored GPT-4o responses. It makes no OpenAI API requests and does not provision any cloud resources.

## Runpod

The completed `qwen1000` experiment used an on-demand RTX 4090 Pod, the PyTorch 2.8.0/CUDA 12.8 template, and persistent `/workspace` storage. Run training inside `tmux` so it continues after the browser disconnects. Keep the Pod running until completion, download `/workspace/runs/<run-name>` rather than only the source directory, and verify the downloaded adapter before terminating compute.

Build the upload package locally with `python3 scripts/build_cloud_bundle.py`; the ZIP is at `generated/insurance_claims_cloud.zip`. Extract it in `/workspace`, install the requirements, and use the commands below from the extracted `insurance_claims` directory. The bundled source uses a flat layout; in a repository checkout the equivalent commands start with `python scripts/`.

If the image enables a missing optional `hf_transfer` downloader, run `export HF_HUB_ENABLE_HF_TRANSFER=0` before training to use the regular downloader.

## AWS and Azure: select compute and confirm credit eligibility

Use a single NVIDIA GPU. AWS `g6e.2xlarge` provides an L40S with 48 GB GPU memory and 64 GiB system memory. Azure `Standard_NC24ads_A100_v4` provides an A100 with 80 GB GPU memory. These configurations provide more memory than a 16 GB T4. Actual speed is measured by the timing pilot.

- [AWS G6e specifications](https://aws.amazon.com/ec2/instance-types/g6e/)
- [Azure NC A100 v4 specifications](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nca100v4-series)

In AWS Billing, inspect the credit's eligible services and expiration. EC2 and the associated storage charges must be eligible for the credit to cover them. AWS applies promotional credits only to designated eligible services. In the selected region's Service Quotas, check **Running On-Demand G and VT instances**. A `g6e.2xlarge` requires eight vCPUs in that quota; request an increase if the current quota is insufficient. Use On-Demand compute for this experiment to avoid Spot interruptions. Confirm the displayed regional hourly rate before launch.

- [AWS credit terms](https://aws.amazon.com/awscredits/)
- [AWS instance quotas](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html)

In Azure, check GPU-family and total regional vCPU quota for the credit-bearing subscription, available VM sizes in the region, and the subscription's eligibility to deploy the selected GPU size. Credit balance alone does not establish GPU availability or quota. Confirm the displayed VM hourly rate and disk charges before deployment.

- [Azure quota guidance](https://learn.microsoft.com/en-us/azure/quotas/regional-quota-requests)
- [Azure sponsorship offer](https://azure.microsoft.com/en-us/pricing/offers/ms-azr-0143p/)

## Prepare the VM

Select an Ubuntu GPU image with NVIDIA drivers and CUDA-enabled PyTorch installed. AWS offers Deep Learning AMIs with preinstalled frameworks. Allocate sufficient persistent disk for model downloads, Python packages, checkpoints, and outputs; 100 GiB is a practical starting allocation for this workflow. Use a Python 3.10+ environment. Install the pinned project packages in that environment:

```bash
unzip insurance_claims_cloud.zip
cd insurance_claims
python -m pip install -r requirements-training.txt
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

The PyTorch check must report CUDA availability. `requirements-training.txt` does not install or replace PyTorch; the GPU image supplies it. Record and retain the environment in which a run begins, because resume checks require matching training package versions and GPU type.

[AWS Deep Learning AMI documentation](https://docs.aws.amazon.com/dlami/latest/devguide/what-is-dlami.html)

Verify the uploaded package before execution:

```bash
python - <<'PY'
import hashlib, json
from pathlib import Path
manifest = json.loads(Path('cloud_bundle_manifest.json').read_text())
for name, checksum in manifest['files'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == checksum, name
print('Package checksums verified.')
PY
```

## Measure duration

Use `tmux` to keep the process attached to a server-side terminal session. If it is not installed, install it through the VM's operating-system package manager. Start a session:

```bash
tmux new -s claims
python -u run_cloud_training.py --run-dir cloud_runs/experiment_001 --pilot-only
```

The pilot runs five optimizer steps on 40 training claims and eight validation claims. It writes a training summary with elapsed time and seconds per optimizer step. A full two-epoch run has approximately 250 optimizer steps plus periodic validation. Validation on 200 claims takes longer than pilot validation on eight claims, so multiplying the pilot time by 50 gives only a rough projection.

Detach from tmux with **Ctrl+B**, then **D**. Reconnect to the session with:

```bash
tmux attach -t claims
```

The VM must remain running. A persistent terminal session protects against a dropped client connection; it does not keep training alive if the VM is stopped or fails.

## Train and evaluate

Within the tmux session, run:

```bash
python -u run_cloud_training.py --run-dir cloud_runs/experiment_001
```

The runner trains the adapter, reruns base Qwen on the same GPU, evaluates adapted Qwen, and creates a three-model report using the saved GPT-4o responses. The original baseline files remain in `artifacts/`; cloud outputs are separate:

```text
cloud_runs/experiment_001/
  pilot/
  training/
    checkpoints/
    adapter/
    training_summary.json
  evaluation/
    gpt4o_results.json
    qwen_results.json
    qwen_finetuned_results.json
    results.json
  logs/
```

Run the same command with the same directory to reuse completed stages or resume a compatible training checkpoint. Training saves every 25 optimizer steps. Benchmark inference saves every claim. A stage interrupted before its first complete checkpoint must be restarted in a new run directory.

A Colab T4 checkpoint cannot be resumed unchanged on L40S/A100 hardware under this project's compatibility rules. Start a new cloud training run, retain the Colab run for provenance, and measure the base and adapted model on the cloud GPU for comparable latency. Inference time excludes model loading; training summaries record preparation and training time separately.

## Preserve outputs and stop compute

Download the complete experiment directory, or copy it to S3/Azure Blob Storage, before deleting the VM or its disks. Keep the adapter and its training summary together. Raw benchmark responses, package manifest, training data manifest, and process logs support reproduction.

Stop the AWS instance or deallocate the Azure VM when computation finishes. Stopped AWS instances retain EBS storage charges; deallocated Azure VMs stop compute billing while associated resources may still incur charges. Do not terminate/delete storage containing the only copy of the results.

- [AWS stop/start billing and storage behavior](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/how-ec2-instance-stop-start-works.html)
- [Azure VM cost management](https://learn.microsoft.com/en-us/azure/virtual-machines/cost-optimization-plan-to-manage-costs)
