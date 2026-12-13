import os
import time
import torch
import datetime
import numpy as np

# Import modules with alternative names
from util import set_random_seed as seed_generator
from util import poly_lr as learning_rate_adjuster
from loader import get_val_loader as acquire_validation_dataset
from config import ConfigurationManager as Configurator
from model import model as DeepLearningModel
from src.utils.manifest import (
    atomic_write_json,
    build_run_manifest,
    sync_files_to_drive,
    utc_now_iso,
)

# Configure image loading behavior
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
REPO_DIR = os.path.dirname(os.path.abspath(__file__))


def _safe_torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def generate_validation_settings():
    """Create specialized configuration for model assessment"""
    settings = Configurator().parse(display_settings=False)
    settings.isTrain = False
    settings.isVal = True
    return settings


def assess_model_performance(
        validation_datasets,
        neural_network,
        results_directory
):
    """Evaluate neural network performance across validation datasets"""
    neural_network.eval()
    aggregate_correct = aggregate_samples = 0
    per_subset = {}

    with torch.no_grad():
        for dataset in validation_datasets:
            ai_correct = natural_correct = 0

            dataset_identifier = dataset['name']
            ai_data_loader = dataset['val_ai_loader']
            ai_count = dataset['ai_size']
            natural_data_loader = dataset['val_nature_loader']
            natural_count = dataset['nature_size']

            print(f"[Evaluating dataset: {dataset_identifier}]", flush=True)

            # Analyze AI-generated images
            for image_batch, target_labels in ai_data_loader:
                image_batch = image_batch.cuda()
                target_labels = target_labels.cuda()

                predictions = neural_network(image_batch)
                prediction_scores = torch.sigmoid(predictions).flatten()

                # Determine correct classifications
                correct_predictions = (
                        ((prediction_scores > 0.5) & (target_labels == 1)) |
                        ((prediction_scores < 0.5) & (target_labels == 0))
                )
                ai_correct += correct_predictions.sum().item()

            ai_performance = ai_correct / ai_count
            print(f"(1) AI Classification Accuracy: {ai_performance:.4f}", flush=True)

            # Analyze natural images
            for image_batch, target_labels in natural_data_loader:
                image_batch = image_batch.cuda()
                target_labels = target_labels.cuda()

                predictions = neural_network(image_batch)
                prediction_scores = torch.sigmoid(predictions).flatten()

                correct_predictions = (
                        ((prediction_scores > 0.5) & (target_labels == 1)) |
                        ((prediction_scores < 0.5) & (target_labels == 0))
                )
                natural_correct += correct_predictions.sum().item()

            natural_performance = natural_correct / natural_count
            print(f"(2) Natural Image Accuracy: {natural_performance:.4f}", flush=True)

            # Compute dataset-level performance
            dataset_performance = (ai_correct + natural_correct) / (ai_count + natural_count)
            aggregate_correct += ai_correct + natural_correct
            aggregate_samples += ai_count + natural_count

            per_subset[dataset_identifier] = {
                "ai_accuracy": round(ai_performance, 6),
                "nature_accuracy": round(natural_performance, 6),
                "accuracy": round(dataset_performance, 6),
                "ai_correct": ai_correct,
                "ai_count": ai_count,
                "nature_correct": natural_correct,
                "nature_count": natural_count,
            }

            print(f"Subset Performance: {dataset_performance:.4f}", flush=True)

    # Compute overall performance
    overall_performance = aggregate_correct / aggregate_samples
    avg_subset_accuracy = (
        sum(v["accuracy"] for v in per_subset.values()) / len(per_subset)
        if per_subset
        else 0.0
    )
    print(f"[Global Accuracy: {overall_performance:.4f} | Avg Subset Accuracy: {avg_subset_accuracy:.4f}]", flush=True)
    return {
        "overall_accuracy": round(overall_performance, 6),
        "avg_subset_accuracy": round(avg_subset_accuracy, 6),
        "total_correct": aggregate_correct,
        "total_samples": aggregate_samples,
        "per_subset": per_subset,
    }


def configure_computation_device(device_id):
    """Set computational hardware environment"""
    if device_id is not None and str(device_id) != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    print(f"Selected computation device: GPU {device_id}", flush=True)


def execute_evaluation_procedure():
    """Main evaluation workflow execution"""
    started_at = utc_now_iso()
    t0 = time.time()

    # Load configuration settings first so CUDA_VISIBLE_DEVICES is set before CUDA init
    primary_config = Configurator().parse()
    configure_computation_device(primary_config.gpu_id)

    # Initialize random number generation
    seed_generator(primary_config.seed)
    validation_config = generate_validation_settings()

    # Prepare validation data
    print('Preparing validation datasets...', flush=True)
    validation_datasets = acquire_validation_dataset(validation_config)

    # Initialize neural architecture
    network_instance = DeepLearningModel().cuda()

    # Load pre-trained parameters if specified
    if primary_config.load is not None:
        ckpt = _safe_torch_load(primary_config.load)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        network_instance.load_state_dict(state)
        print(f'Loaded model parameters from {primary_config.load}', flush=True)

    # Create results storage location
    results_path = primary_config.save_path
    os.makedirs(results_path, exist_ok=True)
    exp_id = primary_config.exp_id or os.path.basename(os.path.normpath(results_path))

    print("Commencing model evaluation", flush=True)
    eval_results = assess_model_performance(validation_datasets, network_instance, results_path)
    duration_sec = time.time() - t0

    metrics_payload = {
        "exp_id": exp_id,
        "seed": primary_config.seed,
        "weights": primary_config.load,
        "bit_mode": primary_config.bit_mode,
        "patch_size": primary_config.patch_size,
        "patch_mode": primary_config.patch_mode,
        **eval_results,
        "duration_sec": round(duration_sec, 2),
        "success": True,
    }
    atomic_write_json(os.path.join(results_path, "metrics.json"), metrics_payload)

    dataset_info = {
        "image_root": primary_config.image_root,
        "choices": primary_config.choices,
        "num_samples": eval_results["total_samples"],
        "max_samples_per_class": primary_config.max_samples_per_class,
    }
    atomic_write_json(
        os.path.join(results_path, "run_manifest.json"),
        build_run_manifest(
            exp_id=exp_id,
            stage="repro",
            repo_dir=REPO_DIR,
            config_dict=vars(primary_config),
            dataset_info=dataset_info,
            weights_path=primary_config.load,
            seeds=[primary_config.seed],
            started_at=started_at,
            finished_at=utc_now_iso(),
            duration_sec=duration_sec,
            success=True,
            extra={
                "overall_accuracy": eval_results["overall_accuracy"],
                "avg_subset_accuracy": eval_results["avg_subset_accuracy"],
            },
        ),
    )

    sync_files_to_drive(
        results_path,
        primary_config.drive_backup_dir,
        ["run_manifest.json", "metrics.json", "run.log"],
    )


if __name__ == '__main__':
    execute_evaluation_procedure()
