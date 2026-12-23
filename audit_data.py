import argparse
import json
from pathlib import Path
import random
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict, Counter
import hashlib
import io
import numpy as np
from PIL import Image


def inspect_pairs(images, masks, output, seed=42):
    extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    def index(directory):
        files = {}
        for path in sorted(Path(directory).iterdir()):
            if path.suffix.lower() in extensions:
                if path.name in files:
                    raise ValueError(f'Duplicate filename: {path.name}')
                files[path.name] = path
        return files
    images, masks = index(images), index(masks)
    names = sorted(images.keys() & masks.keys())
    if not names:
        raise ValueError('No matching image/mask filenames')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    def inspect(name):
        try:
            raw = images[name].read_bytes()
            with Image.open(io.BytesIO(raw)) as image, Image.open(masks[name]) as mask:
                image.load()
                mask.load()
                if image.width * mask.height != image.height * mask.width:
                    raise ValueError(f'Aspect ratio mismatch {image.size} / {mask.size}')
                values = np.asarray(mask.convert('L'))
                threshold = 1 if values.max() <= 1 else 128
                area = float((values >= threshold).mean())
                if not 0 < area < 1:
                    raise ValueError(f'Empty or full mask: {area}')
                dimensions = str((image.size, image.mode, mask.size, mask.mode))
                return name, area, hashlib.sha256(raw).hexdigest(), dimensions, None
        except (OSError, ValueError) as exc:
            return name, None, None, None, str(exc)

    valid, coverage, invalid = [], [], []
    hashes, dimensions = defaultdict(list), Counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (name, area, digest, shape, error) in enumerate(pool.map(inspect, names), 1):
            if error:
                invalid.append({'name': name, 'error': error})
            else:
                valid.append(name)
                coverage.append(area)
                hashes[digest].append(name)
                dimensions[shape] += 1
            if i % 5000 == 0:
                print(f'Inspected {i}/{len(names)} pairs', flush=True)
    report = {'images': len(images), 'masks': len(masks), 'paired': len(names),
              'missing_masks': sorted(images.keys() - masks.keys()),
              'extra_masks': sorted(masks.keys() - images.keys()), 'invalid': invalid,
              'valid': len(valid), 'dimensions_modes': dict(dimensions),
              'duplicate_content_groups': [group for group in hashes.values() if len(group) > 1],
              'coverage_quantiles': np.quantile(coverage, [0,.25,.5,.75,1]).tolist() if coverage else []}
    (output / 'data_audit.json').write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k not in ['invalid', 'missing_masks', 'extra_masks', 'duplicate_content_groups']}, flush=True)
    if len(valid) < 10:
        raise ValueError('Dataset check failed; see data_audit.json')
    # Keep byte-identical images in the same partition.
    groups = list(hashes.values())
    random.Random(seed).shuffle(groups)
    holdout = max(1, len(valid)//10)
    splits = {'val': [], 'test': [], 'train': []}
    for group in groups:
        split = 'val' if len(splits['val']) < holdout else 'test' if len(splits['test']) < holdout else 'train'
        splits[split].extend(group)
    for split, rows in splits.items():
        np.save(output / (split + '_names.npy'), np.array(rows))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('images')
    parser.add_argument('masks')
    parser.add_argument('output')
    args = parser.parse_args()
    inspect_pairs(args.images, args.masks, args.output)
