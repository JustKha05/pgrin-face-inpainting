"""Render selected V2 E2 validation or test examples from the published checkpoint."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from model.DFace_network import Encoder, Generator


ROOT = Path(__file__).resolve().parent
LABELS = {'eyeglasses': 'Eyeglasses', 'hats': 'Hats',
          'respirators': 'Respirators', 'irregular': 'Irregular'}


def load_weights(model, path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict({key.removeprefix('module.'): value for key, value in state.items()})
    return model.eval()


def tensor_image(tensor):
    pixels = ((tensor[0].permute(1, 2, 0) + 1) * 127.5).clamp(0, 255)
    return Image.fromarray(pixels.round().byte().numpy())


def shortlist(rows, kind):
    candidates = sorted((row for row in rows if row['mask_type'] == kind and row['stage'] == 'coarse'),
                        key=lambda row: float(row['hole_psnr']), reverse=True)
    by_image = {}
    for row in candidates:
        by_image.setdefault(Path(row['image']).name, row)
    return list(by_image.items())[:3]


@torch.inference_mode()
def render(dataset, output, threads, batch2=False, test=False):
    torch.set_num_threads(threads)
    torch.manual_seed(42)
    variant = Path('batch2') if batch2 else Path('.')
    split = 'test' if test else 'val'
    results = ROOT / 'results/V2' / variant / ('test' if test else '.')
    checkpoint = ROOT / 'checkpoints/V2' / variant / 'E2/baseline'
    encoder = load_weights(Encoder(ngf=48, L=6), checkpoint / 'latest_net_E.pth')
    generator = load_weights(Generator(ngf=48), checkpoint / 'latest_net_G.pth')
    with (results / 'E2/evaluation/metrics.csv').open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    split_ids = set(np.load(ROOT / f'results/V2/audit/{split}_names.npy', allow_pickle=False).tolist())
    selected = []
    for kind in LABELS:
        best_score = -math.inf
        for name, logged in shortlist(rows, kind):
            assert name in split_ids
            with Image.open(dataset / 'images' / name) as source:
                reference = source.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR)
            with Image.open(dataset / f'mask_{kind}' / name) as source:
                values = np.asarray(source.convert('L').resize((256, 256), Image.Resampling.NEAREST))
            missing = values >= (1 if values.max() <= 1 else 128)
            hole = torch.from_numpy(missing).float()[None, None].expand(-1, 3, -1, -1)
            truth = torch.from_numpy(np.array(reference)).permute(2, 0, 1)[None].float() / 127.5 - 1
            masked = truth * (1 - hole)
            distributions, features = encoder(masked, 1 - hole)
            mu, sigma = distributions[-1]
            for sample in range(5):
                generated = generator(mu + sigma * torch.randn_like(mu), features)
                restored = generated * hole + masked
                mse = float((((restored - truth) / 2).square() * hole).sum() / hole.sum())
                score = -10 * math.log10(max(mse, 1e-12))
                if score > best_score:
                    best_score = score
                    metadata = {'mask_type': kind, 'image': name, 'cpu_sample': sample,
                                'hole_psnr_db': f'{score:.4f}', 'coverage': f'{missing.mean():.6f}',
                                'kaggle_shortlist_hole_psnr_db': f"{float(logged['hole_psnr']):.4f}"}
                    images = (reference, tensor_image(masked), tensor_image(restored))
            print(kind, name, f'current best {best_score:.4f} dB', flush=True)
        selected.append((metadata, images))

    output.mkdir(parents=True, exist_ok=True)
    canvas = Image.new('RGB', (850, 1274), '#f5f7fa')
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=24)
    label_font = ImageFont.load_default(size=16)
    draw.text((22, 12), 'V2 E2 | Selected test restorations' if test else 'V2 E2 | Selected validation restorations', font=title_font, fill='#132436')
    for x, label in zip((22, 297, 572), ('Reference', 'Masked input', 'Restored')):
        draw.text((x, 51), label, font=label_font, fill='#132436')
    for index, (row, images) in enumerate(selected):
        y = 78 + index * 296
        for x, image in zip((22, 297, 572), images):
            canvas.paste(image, (x, y))
        caption = f"{LABELS[row['mask_type']]} | {row['image']} | Hole PSNR {row['hole_psnr_db']} dB"
        draw.text((22, y + 263), caption, font=label_font, fill='#132436')
    canvas.save(output / 'best_examples.png')
    with (output / 'selected_examples.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(selected[0][0]))
        writer.writeheader()
        writer.writerows(row for row, _ in selected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--batch2', action='store_true')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    default_output = ROOT / 'results/V2' / ('batch2' if args.batch2 else '.') / ('test' if args.test else '.') / 'qualitative'
    render(args.dataset, args.output or default_output, args.threads, args.batch2, args.test)
