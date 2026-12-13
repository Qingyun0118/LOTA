import os
import time
import torch
import numpy
from datetime import datetime
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Import original modules with aliases
import util as toolkit
from loader import get_loader as fetch_train_data, get_val_loader as fetch_val_data
from config import ConfigurationManager as Configurator
from model import model as NeuralNetwork
from util import bceLoss as compute_binary_loss
from src.utils.manifest import (
    atomic_write_json,
    build_run_manifest,
    sync_files_to_drive,
    utc_now_iso,
)

REPO_DIR = os.path.dirname(os.path.abspath(__file__))


def _safe_torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _atomic_torch_save(obj, path):
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def prepare_validation_config():
    """Create validation-specific configuration"""
    val_cfg = Configurator().parse(display_settings=False)
    val_cfg.isTrain = False
    val_cfg.isVal = True
    return val_cfg


def execute_training_iteration(
        data_provider,
        network,
        optimizer,
        epoch_index,
        storage_location,
        use_amp=False,
        amp_dtype=torch.bfloat16,
        scaler=None,
):
    """Perform training iteration"""
    network.train()
    global iteration_counter
    epoch_iterations = 0
    total_loss = 0.0
    loss_function = compute_binary_loss()

    try:
        for batch_idx, (inputs, targets) in enumerate(data_provider, start=1):
            optimizer.zero_grad(set_to_none=True)

            # Move data to GPU
            inputs = inputs.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)

            # Forward pass & loss
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    outputs = network(inputs).ravel()
                    batch_loss = loss_function(outputs, targets)
                if scaler is not None:
                    scaler.scale(batch_loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    batch_loss.backward()
                    optimizer.step()
            else:
                outputs = network(inputs).ravel()
                batch_loss = loss_function(outputs, targets)
                batch_loss.backward()
                optimizer.step()

            # Update counters
            iteration_counter += 1
            epoch_iterations += 1
            total_loss += batch_loss.item()

            # Log progress
            if batch_idx % 500 == 0 or batch_idx == total_batches or batch_idx == 1:
                progress_percent = (batch_idx / total_batches) * 100
                status_report = (
                    f"📊 Epoch: {epoch_index:02d}/{config.epoch:02d} | "
                    f"🔢 Iteration: {batch_idx:04d}/{total_batches:04d} "
                    f"({progress_percent:.1f}%) | "
                    f"📉 Loss Metric: {batch_loss.item():.6f}"
                )
                print(status_report, flush=True)

        # Save periodic checkpoint
        if epoch_index % 50 == 0:
            checkpoint_path = os.path.join(
                storage_location,
                f'Network_epoch_{epoch_index}.pth'
            )
            _atomic_torch_save(network.state_dict(), checkpoint_path)

    except KeyboardInterrupt:
        print("Training interrupted: saving model and exiting", flush=True)
        raise

    avg_loss = total_loss / max(epoch_iterations, 1)
    return avg_loss, epoch_iterations


def perform_validation(
        validation_sets,
        network,
        epoch_index,
        storage_location,
        use_amp=False,
        amp_dtype=torch.bfloat16,
):
    """Evaluate model on validation sets"""
    network.eval()
    global best_performing_epoch, highest_accuracy

    total_correct = total_samples = 0
    subset_metrics = {}

    with torch.no_grad():
        for dataset in validation_sets:
            correct_ai = correct_nature = 0

            name = dataset['name']
            ai_loader = dataset['val_ai_loader']
            ai_count = dataset['ai_size']
            nature_loader = dataset['val_nature_loader']
            nature_count = dataset['nature_size']

            print(f"||Validating {name}||", flush=True)

            # Process AI-generated images
            for inputs, targets in ai_loader:
                inputs = inputs.cuda(non_blocking=True)
                targets = targets.cuda(non_blocking=True)

                if use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        predictions = network(inputs)
                else:
                    predictions = network(inputs)
                probabilities = torch.sigmoid(predictions.float()).ravel()

                # Count correct predictions
                correct = (
                        ((probabilities > 0.5) & (targets == 1)) |
                        ((probabilities < 0.5) & (targets == 0))
                )
                correct_ai += correct.sum().item()

            ai_accuracy = correct_ai / ai_count

            # Process natural images
            for inputs, targets in nature_loader:
                inputs = inputs.cuda(non_blocking=True)
                targets = targets.cuda(non_blocking=True)

                if use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        predictions = network(inputs)
                else:
                    predictions = network(inputs)
                probabilities = torch.sigmoid(predictions.float()).ravel()

                correct = (
                        ((probabilities > 0.5) & (targets == 1)) |
                        ((probabilities < 0.5) & (targets == 0))
                )
                correct_nature += correct.sum().item()

            nature_accuracy = correct_nature / nature_count

            # Calculate dataset accuracy
            dataset_accuracy = (correct_ai + correct_nature) / (ai_count + nature_count)
            total_correct += correct_ai + correct_nature
            total_samples += ai_count + nature_count
            subset_metrics[name] = {
                "ai_accuracy": round(ai_accuracy, 6),
                "nature_accuracy": round(nature_accuracy, 6),
                "accuracy": round(dataset_accuracy, 6),
                "ai_count": ai_count,
                "nature_count": nature_count,
            }

            print(f"Epoch: {epoch_index}, Subset: {name}, Accuracy: {dataset_accuracy:.4f}", flush=True)

    # Calculate overall accuracy
    overall_accuracy = total_correct / total_samples

    # Save best model
    if best_performing_epoch == 0 or overall_accuracy > highest_accuracy:
        best_performing_epoch = epoch_index
        highest_accuracy = overall_accuracy
        best_model_path = os.path.join(storage_location, 'Network_best.pth')
        _atomic_torch_save(network.state_dict(), best_model_path)
        print(f"Saved best model on Epoch: {epoch_index}", flush=True)

    print(
        f"🏆 Performance Report | "
        f"Current Epoch: {epoch_index:03d} | "
        f"Accuracy Score: {overall_accuracy:.2%} | "
        f"Peak Performance: Epoch {best_performing_epoch:03d} | "
        f"Highest Accuracy: {highest_accuracy:.2%}",
        flush=True,
    )
    return {
        "overall_accuracy": round(overall_accuracy, 6),
        "total_correct": total_correct,
        "total_samples": total_samples,
        "subsets": subset_metrics,
    }


def configure_gpu(gpu_id):
    """Set GPU configuration"""
    if gpu_id is not None and str(gpu_id) != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)


def main_execution():
    """Main training procedure"""
    started_at = utc_now_iso()
    t0 = time.time()

    # Load configurations first so GPU selection happens before CUDA init
    global config
    config = Configurator().parse()
    configure_gpu(config.gpu_id)

    # Initialize environment
    torch.set_num_threads(2)
    toolkit.set_random_seed(config.seed)
    if config.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    use_amp = bool(config.amp and torch.cuda.is_available())
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda") if (use_amp and amp_dtype == torch.float16) else None
    if use_amp:
        print(f"[AMP] Enabled mixed precision training with dtype={amp_dtype}", flush=True)
    val_config = prepare_validation_config()

    # Prepare data
    global total_batches
    train_loader = fetch_train_data(config)
    total_batches = len(train_loader)
    val_loader = [] if config.skip_val_in_train else fetch_val_data(val_config)

    # Initialize model
    model = NeuralNetwork().cuda()
    if config.load:
        ckpt = _safe_torch_load(config.load)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
        print(f"Loaded model from {config.load}", flush=True)

    # Prepare optimizer
    optimizer = torch.optim.Adam(model.parameters(), config.lr)

    # Create output directory
    output_dir = config.save_path
    os.makedirs(output_dir, exist_ok=True)

    exp_id = config.exp_id or os.path.basename(os.path.normpath(output_dir))
    manifest_path = os.path.join(output_dir, "run_manifest.json")
    metrics_path = os.path.join(output_dir, "metrics.json")
    last_ckpt_path = os.path.join(output_dir, "last_checkpoint.pth")

    # Initialize training state
    global iteration_counter, best_performing_epoch, highest_accuracy
    iteration_counter = 0
    best_performing_epoch = 0
    highest_accuracy = 0.0
    start_epoch = 1
    history = []

    if config.resume:
        ckpt = _safe_torch_load(config.resume)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_performing_epoch = int(ckpt.get("best_performing_epoch", 0))
        highest_accuracy = float(ckpt.get("highest_accuracy", 0.0))
        iteration_counter = int(ckpt.get("iteration_counter", 0))
        history = list(ckpt.get("history", []))
        print(
            f"[RESUME] Loaded checkpoint from {config.resume}: "
            f"resuming at epoch {start_epoch}/{config.epoch}, "
            f"best_epoch={best_performing_epoch}, best_acc={highest_accuracy:.4f}",
            flush=True,
        )

    dataset_info = {
        "image_root": config.image_root,
        "choices": config.choices,
        "train_samples": len(train_loader.dataset),
        "val_samples": sum(d["ai_size"] + d["nature_size"] for d in val_loader),
        "max_samples_per_class": config.max_samples_per_class,
    }

    if start_epoch > config.epoch:
        print(
            f"[RESUME] Checkpoint already completed {start_epoch - 1}/{config.epoch} epochs; nothing to do.",
            flush=True,
        )
        return

    # Write initial manifest (success=False until completion)
    atomic_write_json(
        manifest_path,
        build_run_manifest(
            exp_id=exp_id,
            stage="train",
            repo_dir=REPO_DIR,
            config_dict=vars(config),
            dataset_info=dataset_info,
            weights_path=config.load,
            seeds=[config.seed],
            started_at=started_at,
            success=False,
        ),
    )

    print("||Training||", flush=True)

    # Training loop
    for epoch in range(start_epoch, config.epoch + 1):
        epoch_t0 = time.time()
        # Adjust learning rate (preserve official poly_lr schedule)
        current_lr = toolkit.poly_lr(optimizer, config.lr, epoch, config.epoch)

        # Training iteration
        avg_loss, epoch_iters = execute_training_iteration(
            train_loader, model, optimizer, epoch, output_dir,
            use_amp=use_amp, amp_dtype=amp_dtype, scaler=scaler,
        )

        # Validation
        val_summary = None
        if not config.skip_val_in_train and val_loader:
            val_summary = perform_validation(
                val_loader, model, epoch, output_dir,
                use_amp=use_amp, amp_dtype=amp_dtype,
            )
        else:
            best_performing_epoch = epoch
            _atomic_torch_save(model.state_dict(), os.path.join(output_dir, "Network_best.pth"))

        epoch_record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_avg_loss": round(avg_loss, 6),
            "train_iterations": epoch_iters,
            "epoch_duration_sec": round(time.time() - epoch_t0, 2),
            "val": val_summary,
            "best_epoch": best_performing_epoch,
            "highest_accuracy": round(highest_accuracy, 6),
        }
        history.append(epoch_record)

        # Save atomic resume checkpoint & structured metrics
        _atomic_torch_save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_performing_epoch": best_performing_epoch,
                "highest_accuracy": highest_accuracy,
                "iteration_counter": iteration_counter,
                "history": history,
                "config": vars(config),
            },
            last_ckpt_path,
        )

        is_final = (epoch == config.epoch)
        atomic_write_json(
            metrics_path,
            {
                "exp_id": exp_id,
                "seed": config.seed,
                "epochs_completed": epoch,
                "total_epochs": config.epoch,
                "best_epoch": best_performing_epoch,
                "highest_accuracy": round(highest_accuracy, 6),
                "history": history,
                "success": is_final,
            },
        )

        atomic_write_json(
            manifest_path,
            build_run_manifest(
                exp_id=exp_id,
                stage="train",
                repo_dir=REPO_DIR,
                config_dict=vars(config),
                dataset_info=dataset_info,
                weights_path=os.path.join(output_dir, "Network_best.pth"),
                seeds=[config.seed],
                started_at=started_at,
                finished_at=utc_now_iso() if is_final else None,
                duration_sec=time.time() - t0,
                success=is_final,
                extra={
                    "epochs_completed": epoch,
                    "best_epoch": best_performing_epoch,
                    "highest_accuracy": round(highest_accuracy, 6),
                },
            ),
        )

        sync_files_to_drive(
            output_dir,
            config.drive_backup_dir,
            ["run_manifest.json", "metrics.json", "Network_best.pth", "last_checkpoint.pth", "run.log"],
        )


if __name__ == '__main__':
    main_execution()
