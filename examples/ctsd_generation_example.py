import argparse
import json
import os

import torch
import torch.distributed
import torch.multiprocessing as mp
import torchvision

import dwm.common
import dwm.utils.preview


def create_parser():
    parser = argparse.ArgumentParser(
        description="The script to finetune a stable diffusion model to the "
        "driving dataset.")
    parser.add_argument(
        "-c", "--config-path", type=str, required=True,
        help="The config to load the train model and dataset.")
    parser.add_argument(
        "-o", "--output-path", type=str, required=True,
        help="The path to save checkpoint files.")
    return parser


def _single_process_main(args, config):
    # Ensure defaults for distributed inference
    if "ddp_backend" not in config:
        config["ddp_backend"] = "nccl"

    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        # Default to FSDP to shard model across GPUs for lower memory
        pipeline_common = config.get("pipeline", {}).get("common_config", {})
        pipeline_common.setdefault("distribution_framework", "fsdp")
        pipeline_common.setdefault("ddp_wrapper_settings", {})
        # Also wrap T5 encoder with FSDP if present
        pipeline_common.setdefault("t5_fsdp_wrapper_settings", {})
        config["pipeline"]["common_config"] = pipeline_common

        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device(config["device"], local_rank)
        if config["device"] == "cuda":
            torch.cuda.set_device(local_rank)

        # Initialize process group if not yet initialized
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend=config["ddp_backend"])
    else:
        device = torch.device(config["device"])

    pipeline = dwm.common.create_instance_from_config(
        config["pipeline"], output_path=None, config=config, device=device)
    print("The pipeline is loaded.")

    os.makedirs(args.output_path, exist_ok=True)
    for i_id, i in enumerate(config["inputs"]):
        i["batch"] = {
            k: torch.tensor(v) if k != "clip_text" else v
            for k, v in i["batch"].items()
        }
        with torch.no_grad():
            if (
                "sequence_length_per_iteration" in
                config["pipeline"]["inference_config"]
            ):
                latent_shape = tuple(
                    i["latent_shape"][:1] + [
                        config["pipeline"]["inference_config"]
                        ["sequence_length_per_iteration"],
                    ] + i["latent_shape"][2:]
                )
                pipeline_output = pipeline.autoregressive_inference_pipeline(
                    **{
                        k: latent_shape if k == "latent_shape" else v
                        for k, v in i.items()
                    })
            else:
                pipeline_output = pipeline.inference_pipeline(**i)

            output_images = pipeline_output["images"]
            collected_images = [
                output_images.cpu().unflatten(0, i["latent_shape"][:3])
            ]

        stacked_images = torch.stack(collected_images)
        resized_images = torch.nn.functional.interpolate(
            stacked_images.flatten(0, 3),
            tuple(pipeline.inference_config["preview_image_size"][::-1])
        )
        resized_images = resized_images.view(
            *stacked_images.shape[:4], -1, *resized_images.shape[-2:])

        if (not ddp) or torch.distributed.get_rank() == 0:
            if i["latent_shape"][1] == 1:
                # [C, B * T * S * H, V * W]
                preview_tensor = resized_images.permute(4, 1, 2, 0, 5, 3, 6)\
                    .flatten(-2).flatten(1, 4)
                image_output_path = os.path.join(
                    args.output_path, "{}.png".format(i_id))
                torchvision.transforms.functional.to_pil_image(preview_tensor)\
                    .save(image_output_path)
            else:
                # [T, C, B * S * H, V * W]
                preview_tensor = resized_images.permute(2, 4, 1, 0, 5, 3, 6)\
                    .flatten(-2).flatten(2, 4)
                video_output_path = os.path.join(
                    args.output_path, "{}.mp4".format(i_id))
                dwm.utils.preview.save_tensor_to_video(
                    video_output_path, "libx264", i["batch"]["fps"][0].item(),
                    preview_tensor)

            print("{} done".format(i_id))


def _dist_worker(local_rank: int, args, config, world_size: int):
    # Set required envs for torch.distributed init via env://
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", os.environ.get("MASTER_PORT", "29500"))
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ.setdefault("RANK", str(local_rank))
    os.environ.setdefault("WORLD_SIZE", str(world_size))
    _single_process_main(args, config)


def _maybe_spawn_and_run(args):
    with open(args.config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # If already launched by torchrun/torch.distributed, just run once
    if "LOCAL_RANK" in os.environ or "WORLD_SIZE" in os.environ:
        _single_process_main(args, config)
        return

    # Auto-enable multi-GPU FSDP inference if multiple GPUs are visible
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    disable_dist = os.environ.get("DWM_DISABLE_DISTRIBUTED", "0") == "1"

    if num_gpus >= 2 and not disable_dist:
        world_size = num_gpus
        # Provide sane defaults for distributed inference
        config.setdefault("ddp_backend", "nccl")
        config.setdefault("pipeline", {})
        config["pipeline"].setdefault("common_config", {})
        config["pipeline"]["common_config"].setdefault(
            "distribution_framework", "fsdp")
        config["pipeline"]["common_config"].setdefault(
            "ddp_wrapper_settings", {})
        config["pipeline"]["common_config"].setdefault(
            "t5_fsdp_wrapper_settings", {})

        # Spawn one process per GPU
        mp.spawn(
            _dist_worker,
            args=(args, config, world_size),
            nprocs=world_size,
            join=True,
        )
    else:
        _single_process_main(args, config)


if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()
    _maybe_spawn_and_run(args)
