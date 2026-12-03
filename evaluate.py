"""Evaluate generated videos with the VC-Bench metrics."""

import argparse
import json
import math
import os
import random
import statistics
import tempfile
from functools import partial
from pathlib import Path


NO_REFERENCE_METRICS = (
    'subject_consistency', 'background_consistency', 'flickering_severity',
    'aesthetic_score', 'imaging_quality', 'local_perceptual_consistency',
)
REFERENCE_METRICS = ('pixel_consistency', 'optical_flow_error', 'connecting_distance')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--videos_path', required=True, type=Path,
                        help='Generated video file or directory (searched recursively).')
    parser.add_argument('--reference_path', type=Path,
                        help='Reference video or a directory with matching relative video paths.')
    parser.add_argument('--dimensions', '--dimension', nargs='+',
                        choices=NO_REFERENCE_METRICS + REFERENCE_METRICS,
                        help='Metrics to run. Defaults to every metric applicable to the input.')
    parser.add_argument('--endpoint_frames', type=int, default=24,
                        help='Frames at each end for pixel consistency and optical flow (default: 24).')
    parser.add_argument('--output_path', type=Path, default=Path('evaluation_results.json'),
                        help='Output JSON file (default: evaluation_results.json).')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, or cuda:N.')
    parser.add_argument('--cache_dir', type=Path,
                        default=Path(os.environ.get('VBENCH_CACHE_DIR') or Path.home() / '.cache' / 'vc-bench'),
                        help='Model cache (default: VBENCH_CACHE_DIR or ~/.cache/vc-bench).')
    args = parser.parse_args()

    if args.dimensions is None:
        args.dimensions = NO_REFERENCE_METRICS
        if args.reference_path:
            args.dimensions += REFERENCE_METRICS
    else:
        args.dimensions = tuple(dict.fromkeys(args.dimensions))
    if any(metric in REFERENCE_METRICS for metric in args.dimensions) and not args.reference_path:
        parser.error('--reference_path is required for the selected reference metrics.')
    if args.endpoint_frames < 1 or ('optical_flow_error' in args.dimensions and args.endpoint_frames < 2):
        parser.error('--endpoint_frames must be positive, and at least 2 for optical_flow_error.')
    return parser, args


def find_videos(source, reference, needs_reference):
    from benchmark.utils import VIDEO_EXTENSIONS

    if source.is_file() and source.suffix.lower() in VIDEO_EXTENSIONS:
        videos = [source]
    elif source.is_dir():
        videos = sorted(path for path in source.rglob('*')
                        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)
    else:
        raise ValueError(f'Expected a supported video file or a directory: {source}')
    if not videos:
        raise ValueError(f'No supported videos found in {source}')

    references = {}
    if needs_reference:
        if source.is_file() and reference.is_file():
            references = {source: reference}
        elif reference.is_dir():
            root = source if source.is_dir() else source.parent
            references = {video: reference / video.relative_to(root) for video in videos}
        else:
            raise ValueError(f'Expected a reference directory for batch input, or a file for a single video: {reference}')
        for path in references.values():
            if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
                raise ValueError(f'Missing or unsupported reference video: {path}')
    return videos, references


def cached_checkpoint(directory, url, hash_prefix=None):
    import torch

    path = directory / url.rsplit('/', 1)[-1]
    if not path.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(path), hash_prefix=hash_prefix)
    return path


def load_clip(name, device, cache):
    import clip

    if not hasattr(clip, 'load'):
        raise ValueError('OpenAI CLIP is required. Install it with python -m pip install openai-clip.')
    return clip.load(name, device=device, download_root=str(cache / 'clip_model'))


def video_scores(score, videos):
    results = {}
    for video in videos:
        try:
            results[video] = score(video)
        except Exception as exc:
            raise RuntimeError(f'{video}: {exc}') from exc
    return results


def batch_scores(score, videos, scale=1):
    _, rows = score([str(video) for video in videos])
    return {Path(row['video_path']): row['video_results'] / scale for row in rows}


def score_endpoints(video, references, endpoint_frames, score):
    from benchmark.utils import load_video

    generated = load_video(video, return_tensor=False)
    reference = load_video(references[video], return_tensor=False)
    if reference.shape[1:] != generated.shape[1:]:
        raise ValueError('Reference and generated frames must have the same size')
    count = min(endpoint_frames, len(reference), len(generated))
    # The endpoint metrics use the OpenCV BGR channel convention.
    return score(reference[:count, :, :, ::-1], reference[-count:, :, :, ::-1], generated[:, :, :, ::-1])


def score_connecting(video, references, clip_components, device):
    from benchmark.connecting_distance import score_connecting_distance
    from benchmark.utils import load_video

    reference = load_video(references[video], return_tensor=False)
    generated = load_video(video, return_tensor=False)
    return score_connecting_distance(reference, generated, clip_components, device, random.Random(0))


def build_metric(dimension, args, device, references):
    import torch

    cache = args.cache_dir
    if dimension == 'subject_consistency':
        from benchmark.subject_consistency import subject_consistency

        model = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16', trust_repo=True)
        model = model.to(device).eval()
        return partial(batch_scores, lambda videos: subject_consistency('', model, videos, device))

    if dimension == 'background_consistency':
        from benchmark.background_consistency import background_consistency

        model, preprocess = load_clip('ViT-B/32', device, cache)
        return partial(batch_scores, lambda videos: background_consistency('', model, preprocess, videos, device))

    if dimension == 'flickering_severity':
        from benchmark.flickering_severity import detect_flicker

        return partial(video_scores, detect_flicker)

    if dimension == 'aesthetic_score':
        from benchmark.aesthetic_score import get_aesthetic_model, laion_aesthetic

        aesthetic_model = get_aesthetic_model(cache / 'aesthetic_model').to(device)
        clip_model, _ = load_clip('ViT-L/14', device, cache)
        return partial(batch_scores, lambda videos: laion_aesthetic('', aesthetic_model, clip_model, videos, device))

    if dimension == 'imaging_quality':
        from benchmark.imaging_quality import MUSIQ, technical_quality

        url = ('https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/'
               'musiq_spaq_ckpt-358bb6af.pth')
        checkpoint = cached_checkpoint(cache / 'pyiqa_model', url, hash_prefix='358bb6af')
        model = MUSIQ(pretrained_model_path=str(checkpoint)).to(device).eval()
        return partial(batch_scores, lambda videos: technical_quality('', model, videos, device), scale=100)

    if dimension == 'local_perceptual_consistency':
        from torchvision.models import VGG16_Weights

        from benchmark.local_perceptual_consistency import compute_tLP, load_vgg16
        from benchmark.utils import load_video

        checkpoint = Path(__file__).resolve().parent / 'models' / 'vgg16-397923af.pth'
        if not checkpoint.is_file():
            checkpoint = cached_checkpoint(cache / 'vgg16', VGG16_Weights.IMAGENET1K_V1.url, hash_prefix='397923af')
        model = load_vgg16(device, checkpoint)
        return partial(video_scores, lambda video: compute_tLP(load_video(video, return_tensor=False), model))

    if dimension == 'connecting_distance':
        clip_components = load_clip('ViT-B/32', device, cache)
        return partial(video_scores, partial(score_connecting, references=references,
                                             clip_components=clip_components, device=device))

    if dimension == 'pixel_consistency':
        from benchmark.pixel_consistency import score_head_tail_ssim as score
    else:
        from benchmark.optical_flow_error import score_head_tail_tOF as score
    return partial(video_scores, partial(score_endpoints, references=references,
                                         endpoint_frames=args.endpoint_frames, score=score))


def select_device(request, distributed):
    import torch

    if request == 'auto':
        request = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(request)
    if device.type == 'cuda':
        if distributed and device.index is not None:
            raise ValueError('Use --device cuda under torchrun to select a GPU per worker.')
        index = device.index if device.index is not None else int(os.environ.get('LOCAL_RANK', '0'))
        if index >= torch.cuda.device_count():
            raise ValueError(f'CUDA device {index} is unavailable.')
        torch.cuda.set_device(index)
        return torch.device('cuda', index)
    if device.type != 'cpu':
        raise ValueError(f'Unsupported device: {device}. Use cpu or cuda.')
    return device


def evaluate_metric(dimension, args, videos, references, device, rank, world_size):
    import torch
    from torch import distributed as dist

    local_videos = videos[rank::world_size]
    score = None
    setup = [None]
    if rank == 0:
        try:
            score = build_metric(dimension, args, device, references)
        except Exception as exc:
            setup[0] = str(exc)
    # Rank zero populates the shared model cache before the other workers load it.
    if world_size > 1:
        dist.broadcast_object_list(setup, src=0)
    if setup[0] is not None:
        raise RuntimeError(f'{dimension}: {setup[0]}')

    local_scores = {}
    error = None
    try:
        if local_videos:
            if score is None:
                score = build_metric(dimension, args, device, references)
            with torch.inference_mode():
                local_scores = score(local_videos)
            for video in local_videos:
                value = local_scores.get(video)
                if value is None or not math.isfinite(value):
                    raise ValueError(f'No finite score for {video}. Check the video and required frame counts.')
                local_scores[video] = float(value)
    except Exception as exc:
        error = str(exc)

    gathered = [(local_scores, error)]
    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, (local_scores, error))
    results = {}
    for scores, error in gathered:
        if error is not None:
            raise RuntimeError(f'{dimension}: {error}')
        results.update(scores)
    return results


def write_results(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(results, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser, args = parse_args()
    try:
        import torch
        from torch import distributed as dist

        source = args.videos_path.expanduser().resolve()
        reference = args.reference_path.expanduser().resolve() if args.reference_path else None
        output = args.output_path.expanduser().resolve()
        args.cache_dir = args.cache_dir.expanduser().resolve()
        videos, references = find_videos(source, reference,
                                         any(metric in REFERENCE_METRICS for metric in args.dimensions))
        if output in videos or output in references.values():
            raise ValueError(f'The output path points to an input video: {output}')

        world_size = int(os.environ.get('WORLD_SIZE', '1'))
        rank = int(os.environ.get('RANK', '0')) if world_size > 1 else 0
        device = select_device(args.device, world_size > 1)
        torch.hub.set_dir(str(args.cache_dir / 'hub'))
        if world_size > 1:
            backend = 'nccl' if device.type == 'cuda' and dist.is_nccl_available() else 'gloo'
            dist.init_process_group(backend)
        try:
            summary = {}
            per_video = {video: {} for video in videos}
            for dimension in args.dimensions:
                if rank == 0:
                    print(f'Evaluating {dimension} on {len(videos)} video(s)', flush=True)
                scores = evaluate_metric(dimension, args, videos, references, device, rank, world_size)
                if rank == 0:
                    summary[dimension] = statistics.fmean(scores.values())
                    for video in videos:
                        per_video[video][dimension] = scores[video]
            if rank == 0:
                results = {'summary': summary, 'videos': [
                    {'video_path': str(video), 'scores': scores} for video, scores in per_video.items()
                ]}
                write_results(output, results)
                print(f'Results saved to {output}')
        finally:
            if world_size > 1:
                dist.destroy_process_group()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f'VC-Bench: {exc}\n')


if __name__ == '__main__':
    main()
