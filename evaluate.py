import csv
import math
import torch
import lpips
from skimage.metrics import structural_similarity
from options.test_options import TestOptions
from model import create_model, create_model_fine
from dataloader.data_loader import dataloader
from pathlib import Path


def metrics(pred, truth, visible, perceptual):
    lpips_value = float(perceptual(pred, truth).mean())
    pred, truth = (pred + 1) / 2, (truth + 1) / 2
    error = (pred - truth).square()
    hole = 1 - visible
    psnr = lambda mse: -10 * math.log10(max(float(mse), 1e-12))
    return {'psnr': psnr(error.mean()), 'hole_psnr': psnr((error * hole).sum() / hole.sum()),
            'hole_mae': float(((pred-truth).abs()*hole).sum()/hole.sum()),
            'ssim': structural_similarity(truth[0].permute(1,2,0).cpu().numpy(), pred[0].permute(1,2,0).cpu().numpy(), channel_axis=-1, data_range=1),
            'coverage': float(hole.mean()), 'lpips': lpips_value}


if __name__ == '__main__':
    opt = TestOptions().parse()
    opt.batchSize = 1
    opt.no_shuffle = True
    model = create_model_fine(opt) if opt.phase == 'fine' else create_model(opt)
    model.eval()
    perceptual = lpips.LPIPS(net='alex').to(next(model.net_G.parameters()).device).eval()
    output = Path(opt.results_dir)
    output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), (output / 'metrics.csv').open('w', newline='') as f, (output / 'diversity.csv').open('w', newline='') as d:
        writer = csv.DictWriter(f, fieldnames=['image','sample','stage','psnr','hole_psnr','hole_mae','ssim','coverage','lpips'])
        writer.writeheader()
        diversity = csv.DictWriter(d, fieldnames=['image', 'stage', 'pairwise_lpips'])
        diversity.writeheader()
        for i, data in enumerate(dataloader(opt)):
            if i >= opt.how_many:
                break
            model.set_input(data)
            samples = {}
            for sample in range(opt.nsampling):
                model.forward()
                if opt.phase == 'fine':
                    samples.setdefault('coarse', []).append(model.coarse_result.detach())
                    writer.writerow(dict(image=data['img_path'][0], sample=sample, stage='coarse', **metrics(model.coarse_result, model.img_truth, model.mask, perceptual)))
                samples.setdefault(opt.phase, []).append(model.img_out.detach())
                writer.writerow(dict(image=data['img_path'][0], sample=sample, stage=opt.phase, **metrics(model.img_out, model.img_truth, model.mask, perceptual)))
            for stage, predictions in samples.items():
                distances = [float(perceptual(a,b).mean()) for j,a in enumerate(predictions) for b in predictions[j+1:]]
                if distances:
                    diversity.writerow(dict(image=data['img_path'][0], stage=stage, pairwise_lpips=sum(distances)/len(distances)))
            f.flush()
            d.flush()
